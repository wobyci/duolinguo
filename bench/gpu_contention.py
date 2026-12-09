"""How much do the other stages of the lip-sync render slow MuseTalk down?

Run:  python bench/gpu_contention.py [--seconds 25]

MuseTalk (published model, full VAE, fp16, batch from the VRAM budget, CUDA
graphs) runs back to back on its own CUDA stream, on a thread that sleeps while
the GPU works, as in tools/render_lipsync_preview.py. Each phase adds one kind of
load beside it:

  alone         nothing else
  blend         a second thread blends a generated mouth into a 720x1280 frame
                25 times a second on another CUDA stream (sidecar/blend.py)
  blend_low     the same, with MuseTalk's stream at high priority, so the
                blend's kernels wait for MuseTalk's
  cpu           three threads run face tracking (YuNet) and the occlusion model
                (onnxruntime) back to back on CPU, with no blend
  alone_again   nothing else, to see drift (heat) over the run

Prints ms per generated frame for each phase, and the GPU's mean SM clock and
power draw from nvidia-smi while the phase ran.
"""

import argparse
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from sidecar import face_track, lipsync, machine, occlusion  # noqa: E402
from sidecar.blend import Blender  # noqa: E402

VIDEO = ROOT / "samples" / "host_10min.mp4"
WIDTH, HEIGHT = 720, 1280
FPS = 25


def gpu_name() -> str:
    out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                         check=True, capture_output=True, text=True).stdout
    return out.splitlines()[0].strip()


def sample_frames(count: int) -> list[np.ndarray]:
    out = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(VIDEO), "-map", "0:v:0", "-frames:v", str(count),
         "-vf", "format=bgr24", "-f", "rawvideo", "-"], check=True, capture_output=True).stdout
    size = WIDTH * HEIGHT * 3
    return [np.frombuffer(out, np.uint8, size, i * size).reshape(HEIGHT, WIDTH, 3) for i in range(count)]


class GpuLog:
    """nvidia-smi samples (time, SM clock MHz, power W) every 200 ms."""

    def __init__(self):
        self.samples = []
        self._process = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=clocks.sm,power.draw", "--format=csv,noheader,nounits",
             "-lms", "200"], stdout=subprocess.PIPE, text=True)
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self):
        for line in self._process.stdout:
            try:
                clock, power = (float(part) for part in line.split(","))
            except ValueError:
                continue
            self.samples.append((time.perf_counter(), clock, power))

    def mean(self, start: float, end: float) -> tuple[float, float]:
        rows = [(c, p) for t, c, p in self.samples if start <= t <= end]
        if not rows:
            return float("nan"), float("nan")
        clocks, powers = zip(*rows)
        return float(np.mean(clocks)), float(np.mean(powers))

    def close(self):
        self._process.kill()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seconds", type=float, default=25.0, help="length of each phase")
    args = parser.parse_args()

    print(f"GPU={gpu_name()}")
    host = machine.detect()
    batch = lipsync.render_batch_size(host.vram_budget_mib)
    print(f"machine={host.id} batch={batch}")
    cv2.setNumThreads(8)

    frames = sample_frames(64)
    tracker = face_track.FaceTracker()
    boxes = [tracker.update(frame, i / FPS).box for i, frame in enumerate(frames)]
    crops = np.stack([face_track.crop_face(f, b) for f, b in zip(frames[:batch], boxes[:batch])])

    model = lipsync.MuseTalk()
    model.optimise(batch)
    audio = torch.zeros(batch, 50, 384, dtype=torch.float16, device="cuda")
    mouth = model.generate(crops[:1].repeat(batch, 0), audio)[0].cpu().numpy()
    blender = Blender()
    torch.cuda.synchronize()

    stop = threading.Event()
    log = GpuLog()

    def musetalk(stream, result):
        done = torch.cuda.Event(blocking=True)
        count, started = 0, time.perf_counter()
        with torch.cuda.stream(stream):
            while not stop.is_set():
                out = model.generate(crops, audio)
                done.record(stream)
                done.synchronize()
                out.cpu()
                count += batch
        result.append((time.perf_counter() - started) / count)

    def blend(stream):
        with torch.cuda.stream(stream):
            index, next_at = 0, time.perf_counter()
            while not stop.is_set():
                blender.blend(frames[index % len(frames)], mouth, boxes[index % len(frames)])
                index += 1
                next_at += 1 / FPS
                time.sleep(max(0.0, next_at - time.perf_counter()))

    def cpu_load(seed):
        own_tracker = face_track.FaceTracker()
        detector = occlusion.OcclusionDetector()
        index = seed
        while not stop.is_set():
            frame = frames[index % len(frames)]
            result = own_tracker.update(frame, index / FPS)
            detector.covered(frame, result.box)
            index += 1

    phases = [("alone", None), ("blend", "normal"), ("blend_low", "low"), ("cpu", "cpu"),
              ("alone_again", None)]
    for name, extra in phases:
        stop.clear()
        result = []
        threads = [threading.Thread(target=musetalk, args=(torch.cuda.Stream(priority=-1 if extra == "low"
                                                                                  else 0), result))]
        if extra in ("normal", "low"):
            threads.append(threading.Thread(target=blend, args=(torch.cuda.Stream(),)))
        if extra == "cpu":
            threads += [threading.Thread(target=cpu_load, args=(i * 20,)) for i in range(3)]
        start = time.perf_counter()
        for thread in threads:
            thread.start()
        time.sleep(args.seconds)
        stop.set()
        for thread in threads:
            thread.join()
        end = time.perf_counter()
        clock, power = log.mean(start + 3, end)
        print(f"{name:12s} musetalk={1000 * result[0]:6.2f} ms/frame  sm_clock={clock:6.0f} MHz  "
              f"power={power:5.1f} W", flush=True)
    log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
