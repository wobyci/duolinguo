"""Benchmark face tracking on the first 2 minutes of the sample clip.

Run:  python bench/face_track_bench.py

fps covers the whole per-frame path: video decode, detection, smoothing and the
256x256 crop. Model load and one warm-up detection are not timed.

jitter is the mean distance the smoothed crop centre moves from one frame to the
next. It includes real head movement, so it is an upper bound on wobble. lag is
how far the smoothed centre sits from the same frame's unsmoothed centre.

Also writes out/face_track.json (one box per frame) and out/face_track_sheet.jpg
(frames with their boxes, to check the framing by eye).
"""

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from sidecar import face_track  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "samples" / "host_10min.mp4"
BOXES_JSON = ROOT / "out" / "face_track.json"
SHEET = ROOT / "out" / "face_track_sheet.jpg"
SECONDS = 120

MIN_DETECTION_RATE = 0.95
MAX_JITTER_PX = 3.0
MIN_FPS = 60.0


def gpu_name() -> str:
    out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                         check=True, capture_output=True, text=True).stdout
    return out.splitlines()[0].strip()


def open_video() -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(VIDEO))
    if not capture.isOpened():
        raise SystemExit(f"cannot open {VIDEO}")
    return capture


def track() -> dict:
    """Run the tracker over the clip, timing each stage."""
    capture = open_video()
    video_fps = capture.get(cv2.CAP_PROP_FPS)
    wanted = round(SECONDS * video_fps)
    tracker = face_track.FaceTracker()

    ok, first = capture.read()
    if not ok:
        raise SystemExit("no frames in the video")
    tracker.detect(first)  # warm-up
    capture.release()
    capture = open_video()

    results = []
    decode_s = track_s = crop_s = 0.0
    started = time.perf_counter()
    for index in range(wanted):
        t0 = time.perf_counter()
        ok, frame = capture.read()
        t1 = time.perf_counter()
        if not ok:
            break
        result = tracker.update(frame, index / video_fps)
        t2 = time.perf_counter()
        if result.box is not None:
            face_track.crop_face(frame, result.box)
        t3 = time.perf_counter()
        results.append(result)
        decode_s += t1 - t0
        track_s += t2 - t1
        crop_s += t3 - t2
    total_s = time.perf_counter() - started
    capture.release()

    return {"results": results, "wanted": wanted, "video_fps": video_fps,
            "height": first.shape[0], "width": first.shape[1], "total_s": total_s,
            "decode_s": decode_s, "track_s": track_s, "crop_s": crop_s}


def centre_steps(boxes: list) -> np.ndarray:
    """Centre movement between consecutive frames that both have a box."""
    return np.array([np.hypot(b.cx - a.cx, b.cy - a.cy)
                     for a, b in zip(boxes, boxes[1:]) if a is not None and b is not None])


def write_boxes(run: dict) -> None:
    BOXES_JSON.parent.mkdir(exist_ok=True)
    frames = [{"detected": r.detected,
               "box": None if r.box is None else
               [round(r.box.cx, 2), round(r.box.cy, 2), round(r.box.side, 2)]}
              for r in run["results"]]
    BOXES_JSON.write_text(json.dumps({"video": VIDEO.name, "fps": run["video_fps"],
                                      "box": "[cx, cy, side] in frame pixels", "frames": frames}))


def write_sheet(run: dict, lags: dict[int, float]) -> None:
    """12 evenly spaced frames, then the 6 with the most lag; box drawn, crop inset."""
    results = run["results"]
    even = [int(i) for i in np.linspace(0, len(results) - 1, 12)]
    worst = sorted(lags, key=lags.get, reverse=True)
    picked = []
    for index in worst:
        if len(picked) == 6:
            break
        if all(abs(index - other) > run["video_fps"] for other in picked):
            picked.append(index)

    capture = open_video()
    tiles = {}
    last = max(even + picked)
    for index in range(last + 1):
        ok, frame = capture.read()
        if not ok:
            break
        if index not in even and index not in picked:
            continue
        result = results[index]
        if result.box is not None:
            crop = face_track.crop_face(frame, result.box)
            box = result.box
            cv2.rectangle(frame, (round(box.x0), round(box.y0)),
                          (round(box.x0 + box.side), round(box.y0 + box.side)), (0, 255, 0), 3)
            cv2.line(frame, (round(box.x0), round(box.cy)),
                     (round(box.x0 + box.side), round(box.cy)), (0, 255, 0), 1)
            frame[-crop.shape[0]:, -crop.shape[1]:] = crop
        tile = cv2.resize(frame, None, fx=0.4, fy=0.4)
        label = f"{index} lag={lags.get(index, 0):.0f}" + ("" if result.detected else " MISS")
        cv2.putText(tile, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles[index] = tile
    capture.release()

    ordered = [tiles[i] for i in even + picked if i in tiles]
    blank = np.zeros_like(ordered[0])
    ordered += [blank] * (-len(ordered) % 6)
    rows = [np.hstack(ordered[i:i + 6]) for i in range(0, len(ordered), 6)]
    cv2.imwrite(str(SHEET), np.vstack(rows))


def main() -> int:
    print(f"GPU={gpu_name()}")
    print("detector=YuNet (OpenCV DNN) device=CPU (no CUDA backend in the pip OpenCV build)")

    run = track()
    results = run["results"]
    frames = len(results)
    detected = sum(r.detected for r in results)
    detection_rate = detected / frames if frames else 0.0
    steps = centre_steps([r.box for r in results])
    raw_steps = centre_steps([r.raw for r in results])
    lags = {i: float(np.hypot(r.box.cx - r.raw.cx, r.box.cy - r.raw.cy))
            for i, r in enumerate(results) if r.detected}
    if not lags or not len(steps):
        print(f"detection_rate={detection_rate:.1%}: too few detections to measure")
        return 1

    fps = frames / run["total_s"]
    jitter = float(steps.mean())
    sides = np.array([r.box.side for r in results if r.box is not None])
    lag = np.array(list(lags.values()))
    misses = frames - detected

    print(f"frame={run['width']}x{run['height']} frames={frames}/{run['wanted']} "
          f"({frames / run['video_fps']:.1f}s at {run['video_fps']:.0f}fps) crop={face_track.CROP_SIZE}")
    print(f"ms_per_frame decode={1000 * run['decode_s'] / frames:.2f} "
          f"detect+smooth={1000 * run['track_s'] / frames:.2f} crop={1000 * run['crop_s'] / frames:.2f}")
    print(f"missed_frames={misses}")
    print(f"jitter_p95={np.percentile(steps, 95):.2f}px jitter_max={steps.max():.2f}px "
          f"unsmoothed_jitter={raw_steps.mean() if len(raw_steps) else 0:.2f}px")
    print(f"lag_mean={lag.mean():.2f}px lag_p95={np.percentile(lag, 95):.2f}px lag_max={lag.max():.2f}px")
    print(f"crop_side min={sides.min():.0f}px median={np.median(sides):.0f}px max={sides.max():.0f}px")

    write_boxes(run)
    write_sheet(run, lags)
    print(f"wrote {BOXES_JSON} and {SHEET}")

    print(f"detection_rate={detection_rate:.1%}")
    print(f"jitter={jitter:.2f}px")
    print(f"fps={fps:.1f}")

    passed = (frames == run["wanted"] and detection_rate >= MIN_DETECTION_RATE
              and jitter <= MAX_JITTER_PX and fps >= MIN_FPS)
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
