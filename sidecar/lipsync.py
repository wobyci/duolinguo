"""MuseTalk 1.5 on 256x256 face crops: the lower half is repainted to match speech.

Per video frame:
  VAE encodes the crop twice (lower half blanked, and whole as the reference),
  a UNet predicts new latents in one step from them and the audio around that
  frame, and the VAE decodes them. Audio features come from the Whisper-tiny
  encoder. All of it runs on the GPU in fp16.

    model = MuseTalk()
    audio = model.audio_features(samples_16k, fps=25)    # one row per video frame
    out = model.generate(crops_bgr, audio[:len(crops_bgr)])   # uint8 BGR, on the GPU

The steps follow MuseTalk's scripts/inference.py (MIT, Tencent Music), with one
change: the VAE uses the mean of the latent distribution instead of a random
sample from it, so the same input always gives the same output.

MuseTalk(size=384) runs on larger crops (any multiple of 64; T30 tried it to get more detail). The
model was trained at 256, so this is an experiment, not the published setting: at 384 it draws a
doubled, ghosted mouth and the SyncNet confidence drops from 2.7 to about 1 (T30, NIGHT_REPORT.md).

MuseTalk(vae="tiny") swaps the VAE for TAESD. It is several times faster but
softer, with a warmer skin tone, and the UNet was not trained with it; compare
with tools/compare_musetalk_vae.py. The default is the published model.

optimise(batch_size) records the three GPU steps as CUDA graphs. On Windows
laptops launching the many small GPU kernels costs a large part of the time.

Weights come from: python tools/setup_musetalk.py
"""

import json
import math
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "third_party" / "MuseTalk"
MUSETALK_DIR = ROOT / "models" / "MuseTalk"
VAE_DIR = ROOT / "models" / "sd-vae-ft-mse"
WHISPER_DIR = ROOT / "models" / "whisper-tiny"
TINY_VAE_DIR = ROOT / "models" / "taesd"

# (Hugging Face repo, commit, local folder, files)
WEIGHTS = [
    ("TMElyralab/MuseTalk", "b32b9e5e6dcb70f4c9206ca35d094a6e9eec5975", MUSETALK_DIR,
     ["musetalkV15/unet.pth", "musetalkV15/musetalk.json", "LICENSE.txt", "NOTICE", "README.md"]),
    ("stabilityai/sd-vae-ft-mse", "31f26fdeee1355a5c34592e401dd41e45d25a493", VAE_DIR,
     ["config.json", "diffusion_pytorch_model.safetensors", "README.md"]),
    ("openai/whisper-tiny", "169d4a4341b33bc18d8881c4b69c2e104e1cc0af", WHISPER_DIR,
     ["config.json", "preprocessor_config.json", "model.safetensors", "README.md"]),
    ("madebyollin/taesd", "614f76814bbe30edbe2e627ace1c2234c81a2c0e", TINY_VAE_DIR,
     ["config.json", "diffusion_pytorch_model.safetensors", "README.md"]),
]

SIZE = 256              # crop width and height
SAMPLE_RATE = 16000     # audio the features are made from
AUDIO_FPS = 50          # Whisper encoder frames per second
AUDIO_PAD = 2           # video frames of audio context on each side

# Peak VRAM torch reserves with CUDA graphs at a batch size: about base + per_frame * batch MiB.
# Measured on laptop-5090 (T18): full 2214/3312/4740/7538/10334/13116/18720 MiB at batch 1/4/8/16/24/32/48,
# tiny 1880/2376/3034/4316/6910 MiB at batch 1/8/16/32/64. laptop-3060 gave 4782 MiB at full batch 8 (T11).
VRAM_MIB = {"full": (1850, 350), "tiny": (1800, 82)}
# Batch sizes worth trying. fps stops growing early (laptop-5090: full 26.3-26.7 fps from batch 4 to 48,
# tiny 124-136 fps from 8 to 64), so the tiny VAE stops at 16, as it did on laptop-3060.
BATCH_CHOICES = {"full": (1, 4, 8, 16, 24, 32, 48), "tiny": (1, 4, 8, 16)}
# What the rest of the lip-sync render (face tracker, occlusion detector, blend) needs beside MuseTalk.
RENDER_RESERVE_MIB = 1024
# The render's batch is capped here: a live stream waits batch / fps seconds for a batch to fill
# (16 frames = 640 ms at 25 fps), and a larger batch is not faster.
RENDER_MAX_BATCH = 16


def vram_estimate_mib(batch_size: int, vae: str = "full", size: int = SIZE) -> int:
    """Measured at 256; a larger crop (T30's size experiment) scales the per-frame part by its area."""
    base, per_frame = VRAM_MIB[vae]
    return base + math.ceil(per_frame * (size / SIZE) ** 2) * batch_size


def batch_sizes(vram_budget_mib: int, vae: str = "full", size: int = SIZE) -> tuple:
    """The batch sizes to try whose estimated peak VRAM fits the budget (at least batch 1)."""
    fits = tuple(b for b in BATCH_CHOICES[vae] if vram_estimate_mib(b, vae, size) <= vram_budget_mib)
    return fits or (1,)


def render_batch_size(vram_budget_mib: int, vae: str = "full", size: int = SIZE) -> int:
    """The batch for the lip-sync render: the largest that fits beside the other stages, up to RENDER_MAX_BATCH.
    8 on laptop-3060 (6144 MiB), 16 on laptop-5090 (20480 MiB)."""
    fits = [b for b in batch_sizes(vram_budget_mib - RENDER_RESERVE_MIB, vae, size) if b <= RENDER_MAX_BATCH]
    return max(fits)


def positional_encoding(length: int, width: int) -> torch.Tensor:
    position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    scale = torch.exp(torch.arange(0, width, 2).float() * (-math.log(10000.0) / width))
    table = torch.zeros(length, width)
    table[:, 0::2] = torch.sin(position * scale)
    table[:, 1::2] = torch.cos(position * scale)
    return table


def load_tiny_vae(device, dtype):
    from diffusers import AutoencoderTiny

    vae = AutoencoderTiny.from_pretrained(TINY_VAE_DIR, torch_dtype=dtype, low_cpu_mem_usage=False)
    return vae.to(device).eval().requires_grad_(False)


class _Graph:
    """One function recorded as a CUDA graph for a fixed input shape."""

    def __init__(self, function, examples: tuple, pool):
        """The function must have been run on this shape already (one-off allocations)."""
        self.inputs = tuple(example.clone() for example in examples)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool):
            self.output = function(*self.inputs)

    def __call__(self, *values):
        for buffer, value in zip(self.inputs, values):
            buffer.copy_(value)
        self.graph.replay()
        return self.output.clone()  # the graphs share memory, so copy the result out


class MuseTalk:
    def __init__(self, device: str = "cuda", dtype: torch.dtype = torch.float16, vae: str = "full",
                 size: int = SIZE):
        from diffusers import AutoencoderKL, UNet2DConditionModel
        from transformers import AutoFeatureExtractor, WhisperModel

        unet_dir = MUSETALK_DIR / "musetalkV15"
        if not (unet_dir / "unet.pth").exists():
            raise FileNotFoundError("MuseTalk weights missing: run python tools/setup_musetalk.py")
        self.device = torch.device(device)
        self.dtype = dtype
        if size % 64:
            raise ValueError(f"size must be a multiple of 64 (the UNet halves the latents 3 times), got {size}")
        self.size = size    # crop side; the model was trained at SIZE (256)

        config = json.loads((unet_dir / "musetalk.json").read_text())
        with torch.device("meta"):
            unet = UNet2DConditionModel.from_config(config)
        state = torch.load(unet_dir / "unet.pth", map_location="cpu", weights_only=True, mmap=True)
        unet.load_state_dict({k: v.to(dtype) for k, v in state.items()}, assign=True)
        self.unet = unet.to(self.device).eval().requires_grad_(False)

        if vae == "tiny":
            self.vae = load_tiny_vae(self.device, dtype)
        elif vae == "full":
            full = AutoencoderKL.from_pretrained(VAE_DIR, torch_dtype=dtype, low_cpu_mem_usage=False)
            self.vae = full.to(self.device).eval().requires_grad_(False)
        else:
            raise ValueError(f"vae must be 'full' or 'tiny', got {vae!r}")

        self.features = AutoFeatureExtractor.from_pretrained(WHISPER_DIR)
        whisper = WhisperModel.from_pretrained(WHISPER_DIR, torch_dtype=dtype)
        self.whisper = whisper.encoder.to(self.device).eval().requires_grad_(False)

        self.position = positional_encoding(50, 384).to(self.device, dtype)
        self.timestep = torch.zeros(1, dtype=torch.long, device=self.device)
        self.batch_size = None      # set by optimise()
        self._graphs = None

    # -- audio -----------------------------------------------------------------

    @torch.no_grad()
    def audio_features(self, samples: np.ndarray, fps: int = 25) -> torch.Tensor:
        """(frames, 50, 384): for each video frame, 10 encoder steps x 5 layers around it."""
        window = 30 * SAMPLE_RATE
        layers = []
        for start in range(0, len(samples), window):
            mel = self.features(samples[start:start + window], return_tensors="pt",
                                sampling_rate=SAMPLE_RATE).input_features
            hidden = self.whisper(mel.to(self.device, self.dtype),
                                  output_hidden_states=True).hidden_states
            layers.append(torch.stack(hidden, dim=2)[0])
        feats = torch.cat(layers)[:math.floor(len(samples) / SAMPLE_RATE * AUDIO_FPS)]

        per_frame = AUDIO_FPS / fps
        pad = math.ceil(per_frame) * AUDIO_PAD
        feats = torch.cat([feats.new_zeros(pad, *feats.shape[1:]), feats,
                           feats.new_zeros(3 * pad, *feats.shape[1:])])
        length = 2 * (2 * AUDIO_PAD + 1)
        frames = math.floor(len(samples) / SAMPLE_RATE * fps)
        starts = torch.tensor([math.floor(i * per_frame) for i in range(frames)], device=self.device)
        index = starts[:, None] + torch.arange(length, device=self.device)
        return feats[index].flatten(1, 2)

    # -- the three GPU steps ---------------------------------------------------

    def _encode(self, images: torch.Tensor) -> torch.Tensor:
        """uint8 BGR (B, size, size, 3) -> UNet input (B, 8, size / 8, size / 8)."""
        whole = images.flip(-1).permute(0, 3, 1, 2).to(self.dtype) / 255.0
        masked = whole.clone()
        masked[:, :, self.size // 2:] = 0
        pixels = torch.cat([masked, whole]) * 2 - 1
        pixels = pixels.contiguous(memory_format=torch.channels_last)
        if hasattr(self.vae, "quant_conv"):
            moments = self.vae.quant_conv(self.vae.encoder(pixels))
            mean = moments.chunk(2, dim=1)[0] * self.vae.config.scaling_factor
        else:   # the tiny VAE gives scaled latents directly
            mean = self.vae.encode(pixels, return_dict=False)[0]
        masked_latents, whole_latents = mean.chunk(2)
        return torch.cat([masked_latents, whole_latents], dim=1)

    def _predict(self, latents: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
        return self.unet(latents, self.timestep,
                         encoder_hidden_states=audio + self.position,
                         return_dict=False)[0]

    def _decode(self, latents: torch.Tensor) -> torch.Tensor:
        """(B, 4, size / 8, size / 8) -> uint8 BGR (B, size, size, 3)."""
        if hasattr(self.vae, "post_quant_conv"):
            latents = self.vae.post_quant_conv(latents / self.vae.config.scaling_factor)
            image = self.vae.decoder(latents)
        else:
            image = self.vae.decode(latents, return_dict=False)[0]
        image = (image / 2 + 0.5).clamp(0, 1)
        return (image * 255).round().to(torch.uint8).permute(0, 2, 3, 1).flip(-1)

    # -- running ---------------------------------------------------------------

    @torch.no_grad()
    def optimise(self, batch_size: int) -> None:
        """Record the steps as CUDA graphs for this batch size. Smaller batches are padded."""
        self.release()
        images = torch.zeros(batch_size, self.size, self.size, 3, dtype=torch.uint8, device=self.device)
        latents = torch.zeros(batch_size, 8, self.size // 8, self.size // 8, dtype=self.dtype, device=self.device)
        audio = torch.zeros(batch_size, 50, 384, dtype=self.dtype, device=self.device)
        steps = [(self._decode, (latents[:, :4],)),     # largest first
                 (self._encode, (images,)),
                 (self._predict, (latents, audio))]
        # All warm-ups come before the first capture: a warm-up run while a graph
        # already holds its memory took the peak past what a 6 GB card has.
        for function, examples in steps:
            for _ in range(3):
                function(*examples)
        pool = torch.cuda.graph_pool_handle()
        decode, encode, predict = (_Graph(function, examples, pool) for function, examples in steps)
        self._graphs = (encode, predict, decode)
        self.batch_size = batch_size

    def release(self) -> None:
        """Drop the recorded graphs and the memory they hold."""
        self._graphs = None
        self.batch_size = None
        torch.cuda.empty_cache()

    @property
    def steps(self) -> tuple:
        """(encode, predict, decode), as graphs after optimise()."""
        return self._graphs or (self._encode, self._predict, self._decode)

    @torch.no_grad()
    def generate(self, crops: np.ndarray, audio: torch.Tensor) -> torch.Tensor:
        """New crops for a batch: crops uint8 BGR (B, size, size, 3), audio (B, 50, 384)."""
        if crops.shape[1:] != (self.size, self.size, 3) or crops.dtype != np.uint8:
            raise ValueError(f"crops must be uint8 (B, {self.size}, {self.size}, 3), got {crops.dtype} {crops.shape}")
        count = len(crops)
        if count != len(audio):
            raise ValueError(f"{count} crops but {len(audio)} audio rows")
        images = torch.from_numpy(np.ascontiguousarray(crops)).to(self.device)
        if self.batch_size is not None:
            if count > self.batch_size:
                raise ValueError(f"batch of {count} is larger than the optimised {self.batch_size}")
            extra = self.batch_size - count
            if extra:
                images = torch.cat([images, images[-1:].expand(extra, -1, -1, -1)])
                audio = torch.cat([audio, audio[-1:].expand(extra, -1, -1)])
        encode, predict, decode = self.steps
        return decode(predict(encode(images), audio))[:count]
