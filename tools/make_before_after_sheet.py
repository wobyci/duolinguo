"""Before/after sheet of the mouth on leaning-in frames: camera, preview before, preview after.

    python tools/make_before_after_sheet.py                -> out/lipsync_leanin_ko_t29.jpg
    python tools/make_before_after_sheet.py --lang zh      -> out/lipsync_leanin_zh_t29.jpg

Before: out/lipsync_preview_before_t29.mp4 (zh: out/lipsync_preview_zh_before_t29.mp4), the preview as T28 measured
it. After: the language's lip-sync preview. The frames are the largest faces among the frames bench/lipsync_quality.py
scored on the after preview (out/lipsync_quality_<lang>.json, so the generated mouth is shown), at least MIN_GAP
frames apart. Each column is the mouth, moustache and chin (around YuNet's mouth corners in the camera frame) at 1:1
frame pixels, so it looks as it does on screen; the label gives the frame, the face box side, the enlargement
(side / 256) and the bench's mouth sharpness for that frame before and after. Run the bench on both previews first.
Reads only; writes the one jpg.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sidecar import languages  # noqa: E402
from sidecar.face_track import CROP_SIZE, FaceTracker  # noqa: E402

OUT = ROOT / "out"
SOURCE = ROOT / "samples" / "host_10min.mp4"
COUNT = 6
MIN_GAP = 50            # frames (2 s), so the columns are not the same moment
TILE = 300              # the tile is TILE x TILE_HEIGHT frame pixels around the mouth
TILE_HEIGHT = 240


def read_frames(path: Path, wanted: set[int]) -> dict[int, np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames, index = {}, 0
    last = max(wanted)
    while index <= last:
        ok, frame = cap.read()
        if not ok:
            break
        if index in wanted:
            frames[index] = frame
        index += 1
    cap.release()
    return frames


def tile(frame: np.ndarray, cx: float, cy: float, label: str) -> np.ndarray:
    """TILE x TILE_HEIGHT frame pixels centred on (cx, cy), edges repeated past the frame."""
    matrix = np.array([[1.0, 0.0, TILE / 2 - cx], [0.0, 1.0, TILE_HEIGHT / 2 - cy]])
    out = cv2.warpAffine(frame, matrix, (TILE, TILE_HEIGHT), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    cv2.rectangle(out, (0, 0), (TILE, 18), (0, 0, 0), -1)
    cv2.putText(out, label, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    languages.add_argument(parser)
    parser.add_argument("--tag", default="t29", help="the task that made the after preview (output name and default "
                                                     "before preview)")
    args = parser.parse_args()
    lang = languages.get(args.lang)
    after = lang.paths.lipsync_preview
    before = after.with_name(f"{after.stem}_before_{args.tag}.mp4")
    after_json = OUT / f"lipsync_quality_{lang.code}.json"
    before_json = OUT / f"lipsync_quality_{lang.code}_{before.stem}.json"
    for path in (before, after, after_json, before_json):
        if not path.exists():
            print(f"missing {path.relative_to(ROOT)} (run bench/lipsync_quality.py on both previews first)")
            return 1
    rows = json.loads(after_json.read_text(encoding="utf-8"))["frames"]
    before_rows = {r["frame"]: r for r in json.loads(before_json.read_text(encoding="utf-8"))["frames"]}

    picks = []
    for row in sorted(rows, key=lambda r: r["side"], reverse=True):
        if row["frame"] in before_rows and all(abs(row["frame"] - p["frame"]) >= MIN_GAP for p in picks):
            picks.append(row)
        if len(picks) == COUNT:
            break
    picks.sort(key=lambda r: r["frame"])
    wanted = {p["frame"] for p in picks}
    camera, old, new = read_frames(SOURCE, wanted), read_frames(before, wanted), read_frames(after, wanted)

    # Each tile is centred a little below the mouth (YuNet's mouth corners in the camera frame), so the
    # chin and the moustache are in view.
    detector = FaceTracker()
    columns = []
    for row in picks:
        index, side = row["frame"], row["side"]
        faces = detector.detect(camera[index])
        if not faces:
            print(f"no face in camera frame {index}")
            return 1
        marks = max(faces, key=lambda f: f.w * f.h).landmarks
        cx, cy = (marks[3] + marks[4]) / 2
        cy += 0.15 * TILE_HEIGHT
        enlarge = side / CROP_SIZE
        before_sharp = before_rows[index]["sharpness"]
        print(f"frame={index} t={index / 25:.2f}s side={side:.0f} enlargement={enlarge:.2f} "
              f"sharpness_before={before_sharp:.3f} sharpness_after={row['sharpness']:.3f}")
        columns.append(np.vstack([
            tile(camera[index], cx, cy, f"camera {index / 25:.1f}s box {side:.0f}px x{enlarge:.2f}"),
            tile(old[index], cx, cy, f"before ({lang.name}) sharpness {before_sharp:.2f}"),
            tile(new[index], cx, cy, f"after {args.tag.upper()} sharpness {row['sharpness']:.2f}")]))
    sheet = np.hstack(columns)
    target = OUT / f"lipsync_leanin_{lang.code}_{args.tag}.jpg"
    cv2.imwrite(str(target), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"wrote {target.relative_to(ROOT)} ({sheet.shape[1]}x{sheet.shape[0]}; rows: camera, before, after; "
          f"1:1 frame pixels)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
