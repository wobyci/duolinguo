"""Why face tracking was slower inside the old lip-sync loop than on its own (T13, T20).

Run:  python bench/face_track_pauses.py

The old tools/render_lipsync_preview.py did one thing at a time: track 16 frames,
look for hands on each, then wait about 0.6 s (laptop-5090) for MuseTalk with the
CPU idle. This bench tracks the same 400 frames (already decoded, so decoding is
not timed) in the ways that differ:

  back_to_back      as bench/face_track_bench.py: frame after frame
  pauses            a 0.6 s sleep before every 16 frames, like the wait for MuseTalk
  with_occlusion    the occlusion model (sidecar/occlusion.py) between frames
  with_occlusion_nospin  the same with onnxruntime's spinning worker threads off

each with OpenCV at 8 threads (what the render uses) and at 1 thread. For the
single thread it also records which kind of core Windows ran it on.

Then a fixed single-thread busy loop shows how fast a core runs during the first
0.15 s after a pause of 0.05, 0.2 and 0.6 s, against its speed back to back.
"""

import ctypes
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from sidecar import face_track, occlusion  # noqa: E402

VIDEO = ROOT / "samples" / "host_10min.mp4"
WIDTH, HEIGHT = 720, 1280
FRAMES = 400
GROUP = 16          # frames per MuseTalk batch on laptop-5090
PAUSE_S = 0.6       # one batch of MuseTalk on laptop-5090


def gpu_name() -> str:
    out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                         check=True, capture_output=True, text=True).stdout
    return out.splitlines()[0].strip()


def load_frames() -> list[np.ndarray]:
    out = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(VIDEO), "-map", "0:v:0", "-frames:v", str(FRAMES),
         "-vf", "scale=in_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=bgr24",
         "-f", "rawvideo", "-"], check=True, capture_output=True).stdout
    size = WIDTH * HEIGHT * 3
    return [np.frombuffer(out, np.uint8, size, i * size).reshape(HEIGHT, WIDTH, 3)
            for i in range(len(out) // size)]


def core_classes() -> dict[int, int] | None:
    """Windows: efficiency class of each logical processor (higher is a faster core)."""
    if sys.platform != "win32":
        return None
    kernel = ctypes.WinDLL("kernel32")
    size = ctypes.c_ulong(0)
    kernel.GetLogicalProcessorInformationEx(0, None, ctypes.byref(size))   # 0: RelationProcessorCore
    buffer = ctypes.create_string_buffer(size.value)
    if not kernel.GetLogicalProcessorInformationEx(0, buffer, ctypes.byref(size)):
        return None
    classes, offset, raw = {}, 0, buffer.raw
    while offset < size.value:
        length = int.from_bytes(raw[offset + 4:offset + 8], "little")
        efficiency = raw[offset + 9]
        mask = int.from_bytes(raw[offset + 32:offset + 40], "little")    # first GROUP_AFFINITY
        for cpu in range(64):
            if mask >> cpu & 1:
                classes[cpu] = efficiency
        offset += length
    return classes


def track(frames, threads: int, pauses: bool = False, detector=None, classes=None) -> tuple:
    """ms per frame of tracking + crop, and the core classes the thread ran on."""
    cv2.setNumThreads(threads)
    tracker = face_track.FaceTracker()
    tracker.detect(frames[0])
    where = Counter()
    current = ctypes.WinDLL("kernel32").GetCurrentProcessorNumber if classes else None
    seconds = 0.0
    for index, frame in enumerate(frames):
        if pauses and index % GROUP == 0:
            time.sleep(PAUSE_S)
        before = current() if current else None
        started = time.perf_counter()
        result = tracker.update(frame, index / 25)
        face_track.crop_face(frame, result.box)
        seconds += time.perf_counter() - started
        if current:
            after = current()
            where["moved" if after != before else f"class {classes[before]}"] += 1
        if detector is not None:
            detector.covered(frame, result.box)
    return 1000 * seconds / len(frames), where


def busy_unit() -> float:
    started = time.perf_counter()
    total = 0
    for _ in range(20000):
        total += 1
    return time.perf_counter() - started


def main() -> int:
    print(f"GPU={gpu_name()}")
    frames = load_frames()
    classes = core_classes()
    if classes:
        print("efficiency class per logical CPU: " + "".join(str(classes[c]) for c in sorted(classes))
              + " (1 = performance core, 0 = efficiency core)")
    spinning, quiet = occlusion.OcclusionDetector(), occlusion.OcclusionDetector(spinning=False)
    for detector in (spinning, quiet):
        detector.covered(frames[0], face_track.FaceTracker().update(frames[0], 0).box)

    print(f"face tracking + crop, ms per frame ({len(frames)} frames of {WIDTH}x{HEIGHT}):")
    for name, options in (("back_to_back", {}), ("pauses", {"pauses": True}),
                          ("with_occlusion", {"detector": spinning}),
                          ("with_occlusion_nospin", {"detector": quiet})):
        line = f"  {name:22s}"
        for threads in (8, 1):
            ms, where = track(frames, threads, classes=classes if threads == 1 else None, **options)
            line += f"  threads={threads} {ms:6.2f}"
            if where:
                line += " (" + ", ".join(f"{key}: {count}" for key, count in sorted(where.items())) + ")"
        print(line, flush=True)

    for _ in range(300):
        busy_unit()
    base = float(np.median([busy_unit() for _ in range(300)]))
    print(f"busy loop, single thread: {1000 * base:.3f} ms per unit back to back; after a pause, "
          "time per unit / that (median of 8 pauses):")
    for pause in (0.05, 0.2, 0.6):
        rows = []
        for _ in range(8):
            time.sleep(pause)
            rows.append([busy_unit() for _ in range(300)])
        ratio = np.median(np.array(rows), axis=0) / base
        print(f"  after {pause:.2f}s idle: units 1-5 {ratio[:5].mean():.2f}x, 6-50 {ratio[5:50].mean():.2f}x, "
              f"51-150 {ratio[50:150].mean():.2f}x, 151-300 {ratio[150:].mean():.2f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
