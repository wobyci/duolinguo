"""Benchmark MuseTalk 1.5 on face crops from the sample clip, driven by one Korean line.

Run:  python bench/musetalk_fps.py              (MuseTalk as published; this is the T11 check)
      python bench/musetalk_fps.py --vae tiny   (variant with the small TAESD VAE; never passes the check)

fps is what a live stream would pay per frame, where every frame is new: crop
upload, VAE encode (twice), UNet, VAE decode and the copy back to the CPU, plus
the line's audio features. Face tracking and cropping (see face_track_bench.py),
blending, model load and graph recording are not included.

MuseTalk's own "real-time" figures prepare the VAE encodings of a looped avatar
video beforehand. That number is printed too, as fps_precomputed_latents, and
is not the one checked.

Every fp16 batch size is tried with plain calls and with CUDA graphs. The fastest
is then run again for at least SUSTAIN_FRAMES frames, and that run gives fps.

Also writes out/musetalk_sample.mp4 (generated crops only, with the Korean audio),
or out/musetalk_sample_tiny.mp4 for the variant.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import librosa  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from sidecar import face_track, lipsync, machine  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "samples" / "host_10min.mp4"
PLACEMENTS = ROOT / "out" / "dub_placements.json"
TTS_DIR = ROOT / "out" / "tts_ko"
SAMPLE = ROOT / "out" / "musetalk_sample.mp4"

LINE_ID = 1
FPS = 25
# The batch sizes tried come from the machine's VRAM budget (lipsync.batch_sizes):
# full VAE (1, 4, 8) and tiny (1, 4, 8, 16) on a 6 GB laptop-3060, larger ones where there is room.
SWEEP_FRAMES = 96
SUSTAIN_FRAMES = 750    # 30 s of video, long enough for a laptop GPU to warm up
MIN_FPS = 25.0


def smi(field: str) -> str:
    out = subprocess.run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"],
                         check=True, capture_output=True, text=True).stdout
    return out.splitlines()[0].strip()


def line_start() -> float:
    """When the line is spoken in the clip, from the T9 dub preview."""
    for placement in json.loads(PLACEMENTS.read_text(encoding="utf-8")):
        if placement["line_id"] == LINE_ID:
            return placement["korean_start"]
    raise SystemExit(f"line {LINE_ID} is not in {PLACEMENTS}")


def read_crops(start: float, count: int) -> np.ndarray:
    """Track from the beginning of the clip and keep `count` crops from `start` on."""
    capture = cv2.VideoCapture(str(VIDEO))
    if not capture.isOpened():
        raise SystemExit(f"cannot open {VIDEO}")
    video_fps = capture.get(cv2.CAP_PROP_FPS)
    if round(video_fps) != FPS:
        raise SystemExit(f"expected a {FPS} fps clip, got {video_fps}")
    tracker = face_track.FaceTracker()
    first = round(start * video_fps)
    crops = []
    for index in range(first + count):
        ok, frame = capture.read()
        if not ok:
            raise SystemExit("the clip ended early")
        box = tracker.update(frame, index / video_fps).box
        if index >= first:
            if box is None:
                raise SystemExit(f"no face yet at frame {index}")
            crops.append(face_track.crop_face(frame, box))
    capture.release()
    return np.stack(crops)


def run(model, crops: np.ndarray, samples: np.ndarray, batch: int, frames: int) -> tuple[float, np.ndarray]:
    """Generate `frames` frames, repeating the line. Returns (seconds, first pass of output)."""
    per_line = len(crops)
    output = []
    torch.cuda.synchronize()
    started = time.perf_counter()
    done = 0
    while done < frames:
        audio = model.audio_features(samples, fps=FPS)
        for start in range(0, per_line, batch):
            piece = slice(start, min(start + batch, per_line))
            result = model.generate(crops[piece], audio[piece]).cpu().numpy()
            if done < per_line:
                output.append(result)
            done += len(result)
            if done >= frames and frames < per_line:
                break
    seconds = time.perf_counter() - started
    return seconds * 1.0 / done, np.concatenate(output)


def stage_times(model, crops: np.ndarray, samples: np.ndarray, batch: int) -> dict:
    """Milliseconds per frame of each GPU step, waiting for the GPU after each."""
    encode, predict, decode = model.steps
    audio = model.audio_features(samples, fps=FPS)[:batch]
    images = torch.from_numpy(crops[:batch]).to(model.device)
    totals = {"encode": 0.0, "unet": 0.0, "decode": 0.0}
    repeats = 8

    def timed(name, function, *values):
        torch.cuda.synchronize()
        started = time.perf_counter()
        result = function(*values)
        torch.cuda.synchronize()
        totals[name] += time.perf_counter() - started
        return result

    with torch.no_grad():
        for _ in range(repeats):
            latents = timed("encode", encode, images)
            predicted = timed("unet", predict, latents, audio)
            timed("decode", decode, predicted)
    return {name: 1000 * total / (repeats * batch) for name, total in totals.items()}


def write_sample(frames: np.ndarray, audio: Path, target: Path) -> None:
    size = f"{lipsync.SIZE}x{lipsync.SIZE}"
    command = ["ffmpeg", "-y", "-v", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", size, "-r", str(FPS), "-i", "-",
               "-i", str(audio),
               "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "aac", str(target)]
    subprocess.run(command, input=frames.tobytes(), check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sustain", type=int, default=SUSTAIN_FRAMES)
    parser.add_argument("--vae", choices=sorted(lipsync.BATCH_CHOICES), default="full")
    args = parser.parse_args()
    sample = SAMPLE if args.vae == "full" else SAMPLE.with_name(f"{SAMPLE.stem}_{args.vae}.mp4")

    print(f"GPU={smi('name')}")
    host = machine.detect()
    batch_sizes = lipsync.batch_sizes(host.vram_budget_mib, args.vae)
    print(f"machine={host.id} vram_budget_mib={host.vram_budget_mib} batch_sizes={','.join(map(str, batch_sizes))}")
    wav = TTS_DIR / f"{LINE_ID}.wav"
    samples = librosa.load(wav, sr=lipsync.SAMPLE_RATE)[0]
    count = len(samples) * FPS // lipsync.SAMPLE_RATE
    start = line_start()
    crops = read_crops(start, count)
    print(f"line={LINE_ID} audio={len(samples) / lipsync.SAMPLE_RATE:.2f}s frames={count} "
          f"video_from={start:.2f}s crop={lipsync.SIZE}x{lipsync.SIZE} precision=fp16 vae={args.vae}")

    before = int(smi("memory.used"))
    torch.cuda.reset_peak_memory_stats()
    model = lipsync.MuseTalk(vae=args.vae)

    results = []
    for graphs in (False, True):
        for batch in batch_sizes:
            model.release()
            if graphs:
                model.optimise(batch)
            torch.cuda.reset_peak_memory_stats()
            run(model, crops, samples, batch, 2 * batch)  # warm-up
            per_frame, _ = run(model, crops, samples, batch, min(SWEEP_FRAMES, count))
            peak = torch.cuda.max_memory_reserved() / 2**20
            results.append((1 / per_frame, batch, graphs, peak))
            print(f"sweep batch={batch:2d} graphs={'yes' if graphs else 'no ':3} "
                  f"fps={1 / per_frame:5.1f} vram_reserved={peak:.0f}MiB")

    _, batch, graphs, _ = max(results)
    model.release()
    if graphs:
        model.optimise(batch)
    torch.cuda.reset_peak_memory_stats()
    run(model, crops, samples, batch, 2 * batch)
    per_frame, output = run(model, crops, samples, batch, args.sustain)
    peak_reserved = torch.cuda.max_memory_reserved() / 2**20
    whole_gpu = int(smi("memory.used"))
    stages = stage_times(model, crops, samples, batch)

    write_sample(output, wav, sample)

    print(f"best batch_size={batch} cuda_graphs={'yes' if graphs else 'no'} "
          f"sustained_frames={max(args.sustain, count)}")
    print("ms_per_frame " + " ".join(f"{k}={v:.1f}" for k, v in stages.items()))
    print(f"fps_precomputed_latents={1000 / (stages['unet'] + stages['decode']):.1f} "
          "(UNet + decode only; not checked)")
    print(f"batch_wait={1000 * batch / FPS:.0f}ms of video must arrive before a batch can start")
    print(f"ms_per_frame_sustained={1000 * per_frame:.1f} headroom_under_40ms={40 - 1000 * per_frame:.1f}ms")
    print(f"vram_peak_torch={peak_reserved:.0f}MiB whole_gpu_before={before}MiB whole_gpu_after={whole_gpu}MiB "
          f"budget={host.vram_budget_mib}MiB")
    print(f"wrote {sample} ({len(output)} frames)")
    print(f"crop={lipsync.SIZE}x{lipsync.SIZE} batch_size={batch}")
    print(f"fps={1 / per_frame:.1f}")

    if args.vae != "full":
        print("VARIANT (not MuseTalk as published): no PASS/FAIL")
        return 2
    passed = 1 / per_frame >= MIN_FPS
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
