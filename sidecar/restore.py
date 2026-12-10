"""More detail for the generated mouth (T30): super-resolution of MuseTalk's 256x256 crop.

MuseTalk makes 256x256 crops and the lip-sync render enlarges them to the face box (up to 2.65x on
the sample), so the pasted mouth has no detail finer than the crop's pixels. MouthSR runs
Real-ESRGAN's compact network (realesr-general-x4v3, SRVGGNetCompact: 32 3x3 convolutions at the
input resolution, then a 4x pixel shuffle) on the lower band of each generated crop, where the
mouth mask can reach (crop rows SR_TOP..256), and returns a 1024x1024 "detail" crop: that band
super-resolved, the rest bicubic. sidecar.blend.Blender pastes from the detail crop instead of the
256 crop when it is given one; the mask, the colour match and the mouth shape still come from
the 256 crop.

    sr = MouthSR()                       # weights: python tools/setup_restore.py
    sr.optimise(batch_size)              # optional: CUDA graph for this batch size
    detail = sr(generated)               # uint8 BGR (B, 256, 256, 3) on the GPU -> (B, 1024, 1024, 3)

T30 result (bench/mouth_restore.py, NIGHT_REPORT.md): crisper lip edges, +6 % sharpness_near, but no
skin texture comes back, and the 2.8 ms per frame it adds pushes the full-VAE render under 25 fps on
laptop-5090. Not adopted; the render's default stays --restore none.

The network is rebuilt here from Real-ESRGAN's srvgg_arch.py (BSD-3-Clause, Xintao Wang); the
realesrgan / basicsr packages are not installed. Licence: see NIGHT_REPORT.md, "Licences".
"""

import hashlib
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = ROOT / "models" / "realesrgan"
WEIGHTS = WEIGHTS_DIR / "realesr-general-x4v3.pth"
WEIGHTS_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth"
WEIGHTS_SHA256 = "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292"

SIZE = 256              # MuseTalk's crop
SCALE = 4
SR_TOP = 112            # crop rows SR_TOP..SIZE are super-resolved (on the sample the mouth mask starts at row 140 or lower)
# Peak VRAM per frame of the batch (outputs, activations, graph): 652 MiB at batch 16 on laptop-5090 (T30).
VRAM_PER_FRAME_MIB = 41


class SRVGGNetCompact(nn.Module):
    """Real-ESRGAN's compact VGG-style SR network: conv + PReLU x (num_conv + 1), conv to
    3 * scale^2 channels, pixel shuffle, plus the nearest-upsampled input. RGB in 0..1."""

    def __init__(self, num_feat: int = 64, num_conv: int = 32, upscale: int = SCALE):
        super().__init__()
        body = [nn.Conv2d(3, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        for _ in range(num_conv):
            body += [nn.Conv2d(num_feat, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        body.append(nn.Conv2d(num_feat, 3 * upscale * upscale, 3, 1, 1))
        self.body = nn.ModuleList(body)
        self.upsampler = nn.PixelShuffle(upscale)
        self.upscale = upscale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        return out + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class MouthSR:
    """Real-ESRGAN compact x4 on the mouth band of generated crops (see the module docstring)."""

    name = "realesr-general-x4v3"
    out_size = SIZE * SCALE

    def __init__(self, device: str = "cuda", dtype: torch.dtype = torch.float16):
        if not WEIGHTS.exists():
            raise FileNotFoundError("Real-ESRGAN weights missing: run python tools/setup_restore.py")
        self.device, self.dtype = torch.device(device), dtype
        net = SRVGGNetCompact()
        state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        net.load_state_dict(state.get("params", state))
        self.net = net.to(self.device, dtype).eval().requires_grad_(False).to(memory_format=torch.channels_last)
        self.batch_size = None
        self._graph = None

    def _run(self, crops: torch.Tensor) -> torch.Tensor:
        """uint8 BGR (B, 256, 256, 3) -> uint8 BGR (B, 1024, 1024, 3)."""
        rgb = crops.flip(-1).permute(0, 3, 1, 2).to(self.dtype) / 255.0
        whole = F.interpolate(rgb, scale_factor=SCALE, mode="bicubic", align_corners=False)
        band = self.net(rgb[:, :, SR_TOP:].contiguous(memory_format=torch.channels_last))
        whole = torch.cat([whole[:, :, :SR_TOP * SCALE], band], dim=2)
        return (whole.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).flip(-1).contiguous()

    @torch.no_grad()
    def optimise(self, batch_size: int) -> None:
        """Record the network as a CUDA graph for this batch size; smaller batches are padded."""
        from sidecar.lipsync import _Graph

        example = torch.zeros(batch_size, SIZE, SIZE, 3, dtype=torch.uint8, device=self.device)
        for _ in range(3):
            self._run(example)
        self._graph = _Graph(self._run, (example,), torch.cuda.graph_pool_handle())
        self.batch_size = batch_size

    @torch.no_grad()
    def __call__(self, crops: torch.Tensor) -> torch.Tensor:
        if tuple(crops.shape[1:]) != (SIZE, SIZE, 3) or crops.dtype != torch.uint8:
            raise ValueError(f"crops must be uint8 (B, {SIZE}, {SIZE}, 3), got {crops.dtype} {tuple(crops.shape)}")
        if self._graph is None:
            return self._run(crops.to(self.device))
        count = len(crops)
        if count > self.batch_size:
            raise ValueError(f"batch of {count} is larger than the optimised {self.batch_size}")
        if count < self.batch_size:
            crops = torch.cat([crops, crops[-1:].expand(self.batch_size - count, -1, -1, -1)])
        return self._graph(crops)[:count]
