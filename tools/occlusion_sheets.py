"""Contact sheets of face crops, for labelling covered mouths by eye.

Run:  python tools/occlusion_sheets.py --step 10
      python tools/occlusion_sheets.py --first 480 --last 640 --step 2 --name zoom

Each cell is the tracked face crop (the framing the blend repaints) of one frame,
with its frame number and time. --outline draws the edge of the area the blend
repaints (sidecar/blend.py), to judge whether a hand is inside it. Needs out/face_track.json
(python bench/face_track_bench.py). Writes out/occlusion/<name>_NN.jpg.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from sidecar import blend  # noqa: E402
from sidecar.face_track import CropBox, crop_face  # noqa: E402

VIDEO = ROOT / "samples" / "host_10min.mp4"
TRACK = ROOT / "out" / "face_track.json"
OUT = ROOT / "out" / "occlusion"
WIDTH, HEIGHT, FPS = 720, 1280, 25


def outline(cell: int) -> np.ndarray:
    """The blend mask's outer edge (alpha 0) as points in a cell of that size."""
    angle = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    x, y = (np.sign(f(angle)) * np.abs(f(angle)) ** (2 / blend.POWER) for f in (np.cos, np.sin))
    points = np.stack([blend.CENTRE_X + blend.RADIUS_X * x, blend.CENTRE_Y + blend.RADIUS_Y * y], 1)
    return np.round(points * cell / 256).astype(np.int32)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--last", type=int, default=2999)
    parser.add_argument("--step", type=int, default=10)
    parser.add_argument("--cell", type=int, default=200)
    parser.add_argument("--columns", type=int, default=8)
    parser.add_argument("--rows", type=int, default=5)
    parser.add_argument("--name", default="sheet")
    parser.add_argument("--outline", action="store_true")
    args = parser.parse_args()

    boxes = [f["box"] for f in json.loads(TRACK.read_text(encoding="utf-8"))["frames"]]
    OUT.mkdir(parents=True, exist_ok=True)
    wanted = range(args.first, min(args.last, len(boxes) - 1) + 1, args.step)
    decoder = subprocess.Popen(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(VIDEO), "-map", "0:v:0",
         "-frames:v", str(wanted[-1] + 1), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        stdout=subprocess.PIPE)

    cells, sheets = [], 0

    def flush():
        nonlocal sheets
        blank = np.zeros((args.cell, args.cell, 3), np.uint8)
        padded = cells + [blank] * (args.columns * args.rows - len(cells))
        rows = [np.hstack(padded[i:i + args.columns]) for i in range(0, len(padded), args.columns)]
        path = OUT / f"{args.name}_{sheets:02d}.jpg"
        cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(path)
        sheets += 1
        cells.clear()

    for index in range(wanted[-1] + 1):
        data = decoder.stdout.read(WIDTH * HEIGHT * 3)
        if index not in wanted:
            continue
        frame = np.frombuffer(data, np.uint8).reshape(HEIGHT, WIDTH, 3)
        cell = crop_face(frame, CropBox(*boxes[index]), args.cell)
        if args.outline:
            cv2.polylines(cell, [outline(args.cell)], True, (0, 255, 0), 1, cv2.LINE_AA)
        text = f"{index} {index / FPS:.1f}s"
        for colour, thickness in (((0, 0, 0), 3), ((0, 255, 255), 1)):
            cv2.putText(cell, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, thickness,
                        cv2.LINE_AA)
        cells.append(cell)
        if len(cells) == args.columns * args.rows:
            flush()
    if cells:
        flush()
    decoder.wait()
    return 0


if __name__ == "__main__":
    sys.exit(main())
