"""Contact sheet of a lip-sync preview: frames where the dub is speaking, camera above, preview below.

    python tools/make_lipsync_sheet.py --lang zh      -> out/lipsync_zh_sheet.jpg

Picks 6 lines of the language's dub placements that lie inside the first 120 s, spread evenly over them. In each
line it takes the frame with the loudest dub audio (a window of one frame) where the preview really differs from the
camera picture (so not a frame that kept the camera). Prints the chosen frames and, per frame, the mean absolute
difference between camera and preview. Reads only; writes the one jpg.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sidecar import languages  # noqa: E402

OUT = ROOT / "out"
SOURCE = ROOT / "samples" / "host_10min.mp4"
CLIP_SECONDS = 120.0
FPS = 25.0
COUNT = 6
MIN_DIFF = 1.0          # mean abs pixel difference (0-255) in the lower half for "the preview is not the camera"
CELL_WIDTH = 360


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    languages.add_argument(parser)
    lang = languages.get(parser.parse_args().lang)
    preview = OUT / f"lipsync_preview_{lang.code}.mp4"
    placements = json.loads((OUT / f"dub_placements_{lang.code}.json").read_text(encoding="utf-8"))
    voice, rate = sf.read(str(OUT / f"dub_voice_{lang.code}.wav"), dtype="float32")
    if voice.ndim > 1:
        voice = voice.mean(axis=1)

    key = lang.dub_key
    lines = [p for p in placements if p[f"{key}_end"] <= CLIP_SECONDS - 1 and p[f"{key}_end"] - p[f"{key}_start"] >= 2.0]
    picks = [lines[round(i * (len(lines) - 1) / (COUNT - 1))] for i in range(COUNT)]

    # candidate frames per line: the 8 loudest frames of its middle 60 %, loudest first
    window = int(rate / FPS)
    candidates = []
    for p in picks:
        start, end = p[f"{key}_start"], p[f"{key}_end"]
        first, last = int((start + 0.2 * (end - start)) * FPS), int((start + 0.8 * (end - start)) * FPS)
        rms = {f: float(np.sqrt(np.mean(voice[int(f / FPS * rate):int(f / FPS * rate) + window] ** 2) + 1e-12))
               for f in range(first, last + 1)}
        candidates.append((p["line_id"], sorted(rms, key=rms.get, reverse=True)[:8]))

    wanted = {f for _, fs in candidates for f in fs}
    camera = read_frames(SOURCE, wanted)
    shown = read_frames(preview, wanted)

    columns = []
    for line_id, fs in candidates:
        chosen, diff = fs[0], 0.0
        for f in fs:
            half = camera[f].shape[0] // 2
            diff = float(np.abs(camera[f][half:].astype(np.int16) - shown[f][half:].astype(np.int16)).mean())
            if diff >= MIN_DIFF:
                chosen = f
                break
        print(f"line={line_id} frame={chosen} t={chosen / FPS:.2f}s lower_half_diff={diff:.2f}")
        scale = CELL_WIDTH / camera[chosen].shape[1]
        size = (CELL_WIDTH, round(camera[chosen].shape[0] * scale))
        top = cv2.resize(camera[chosen], size, interpolation=cv2.INTER_AREA)
        bottom = cv2.resize(shown[chosen], size, interpolation=cv2.INTER_AREA)
        for image, label in ((top, f"camera {chosen / FPS:.1f}s line {line_id}"), (bottom, lang.name)):
            # bottom edge: the top-left corner of the preview already carries the burned-in "AI-generated" label
            cv2.putText(image, label, (8, image.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
                        cv2.LINE_AA)
        columns.append(np.vstack([top, bottom]))

    sheet = np.hstack(columns)
    target = OUT / f"lipsync_{lang.code}_sheet.jpg"
    cv2.imwrite(str(target), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"wrote {target} ({sheet.shape[1]}x{sheet.shape[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
