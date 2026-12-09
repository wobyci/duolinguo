"""Benchmark the feathered blend on full portrait frames (720x1280, the sample's own size).

Run:  python bench/blend_bench.py

fps is for one frame at a time from a numpy frame to a numpy frame: copy the
frame, upload the part under the face box, colour match, blend, and copy the
result back. The generated crop is already on the GPU, as MuseTalk leaves it.
Video decode, face tracking and MuseTalk are not included.

The check uses the median box size seen on the sample clip. The largest size is
timed too, and so is a frame that is already on the GPU. The pictures are random
noise: the work does not depend on what is in them.
"""

import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from sidecar.blend import Blender  # noqa: E402
from sidecar.face_track import CROP_SIZE, CropBox  # noqa: E402

WIDTH, HEIGHT = 720, 1280
MEDIAN_SIDE = 410       # from face_track_bench.py on the sample
LARGEST_SIDE = 664
FRAMES = 600
WARMUP = 20
MIN_FPS = 150.0


def gpu_name() -> str:
    out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                         check=True, capture_output=True, text=True).stdout
    return out.splitlines()[0].strip()


def measure(blender: Blender, side: int, on_gpu: bool) -> np.ndarray:
    """Seconds taken by each of FRAMES blends, with the box moving a little every frame."""
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, (HEIGHT, WIDTH, 3), np.uint8)
    if on_gpu:
        frame = torch.from_numpy(frame).to(blender.device)
    generated = torch.from_numpy(
        rng.integers(0, 256, (CROP_SIZE, CROP_SIZE, 3), np.uint8)).to(blender.device)
    boxes = [CropBox(360 + dx, 420 + dy, side + ds)
             for dx, dy, ds in rng.uniform(-6, 6, (WARMUP + FRAMES, 3))]

    seconds = []
    for box in boxes:
        torch.cuda.synchronize()
        started = time.perf_counter()
        blender.blend(frame, generated, box)
        torch.cuda.synchronize()
        seconds.append(time.perf_counter() - started)
    return np.array(seconds[WARMUP:])


def main() -> int:
    print(f"GPU={gpu_name()}")
    blender = Blender()
    torch.cuda.reset_peak_memory_stats()
    results = {}
    for name, side, on_gpu in (("median_box", MEDIAN_SIDE, False),
                               ("largest_box", LARGEST_SIDE, False),
                               ("median_box_gpu_frame", MEDIAN_SIDE, True)):
        seconds = measure(blender, side, on_gpu)
        results[name] = 1 / seconds.mean()
        print(f"{name}: side={side} fps={1 / seconds.mean():.0f} "
              f"ms_mean={1000 * seconds.mean():.2f} ms_p95={1000 * np.percentile(seconds, 95):.2f}")
    print(f"vram_peak_torch={torch.cuda.max_memory_reserved() / 2**20:.0f}MiB")

    fps = results["median_box"]
    print(f"frame={WIDTH}x{HEIGHT} frames={FRAMES}")
    print(f"fps={fps:.1f}")
    print("PASS" if fps >= MIN_FPS else "FAIL")
    return 0 if fps >= MIN_FPS else 1


if __name__ == "__main__":
    sys.exit(main())
