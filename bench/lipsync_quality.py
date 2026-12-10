"""Lip-sync picture quality: how sharp the generated mouth is, how visible the pasted patch's edge is,
and how well the lips follow the audio (SyncNet LSE-C / LSE-D), over the first 2 minutes.

Run:  python bench/lipsync_quality.py                      (Korean: out/lipsync_preview.mp4)
      python bench/lipsync_quality.py --lang zh            (Mandarin: out/lipsync_preview_zh.mp4)
      python bench/lipsync_quality.py --video out/x.mp4    (another render of the same language)
      python bench/lipsync_quality.py --audio out/dub_voice_ko.wav   (SyncNet against the dub alone;
                                                           prints only, writes nothing)

Which frames show the generated mouth: the same decision as tools/render_lipsync_preview.py, made
again from the camera picture: face_track's box, the dub weights (ad-libs keep the camera picture)
and the covered-mouth switch (sidecar/occlusion.py). Only frames fully on the generated mouth
count; frames on the camera picture and frames fading between the two are skipped. As a check
that the decision matches the video, it prints the mean difference preview-to-camera in the mouth
area for the frames it scores and for frames it says kept the camera picture (near 0 for those:
only the re-encoding).

Picture measures (sidecar/lipsync_quality.py), on every 5th frame (frame number divisible by 5)
that shows the generated mouth and where YuNet finds the mouth corners in the camera picture:
  sharpness_far / _mid / _near / _all   median of (Laplacian variance of the mouth area, preview /
                                        camera), by face size: crop side < 400, 400-460, > 460 px
  seam                                  median of (change across the blend mask's outline, preview /
                                        camera); 1.0 = no visible edge. The mask is the one the
                                        render blended the frame with: the per-frame mouth masks
                                        in <video stem>_masks.json beside the video (T29 renders
                                        write it), else the fixed outline of sidecar.blend
                                        (Blender.alpha for the frame's box, as before T29)
Lip sync (sidecar/syncnet.py): SyncNet on every frame of each run of at least MIN_RUN consecutive
generated-mouth frames, against the preview's own audio track (the dub over the ducked English, as
viewers hear it). LSE-D and LSE-C are the means over the runs weighted by their frames; offset is
the median of the runs' best offsets in frames. For reference, the same runs of the camera picture
with the original English audio give camera_LSE-C / camera_LSE-D (the real thing).

Writes out/lipsync_quality_<lang>.json (every scored frame) and out/lipsync_quality_<lang>.jpg: the 3
smallest-face and 3 largest-face scored frames, camera above, preview below. For a --video other
than the default, both names get the video's name added (out/lipsync_quality_<lang>_<stem>.*).

Exits 0 when every value could be computed.
"""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from sidecar import face_track, languages, machine, occlusion  # noqa: E402
from sidecar import lipsync_quality as quality  # noqa: E402
from sidecar.blend import Blender, load_masks, masks_path  # noqa: E402
from sidecar.syncnet import SAMPLE_RATE, SAMPLES_PER_FRAME, SyncNet, face_crop, smooth_boxes  # noqa: E402
from tools import render_lipsync_preview as render  # noqa: E402

CAMERA = ROOT / "samples" / "host_10min.mp4"
OUT_DIR = ROOT / "out"
SECONDS = 120
FPS = 25
EVERY = 5               # score every 5th frame
MIN_RUN = 50            # frames (2 s) of generated mouth in a row for a SyncNet run
SHEET_EACH = 3          # smallest and largest faces on the sheet
TILE = 320
CV_THREADS = 8          # as the render: same YuNet results


def gpu_name() -> str:
    out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                         check=True, capture_output=True, text=True).stdout
    return out.splitlines()[0].strip()


def video_size(path: Path) -> tuple[int, int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "json", str(path)], check=True, capture_output=True, text=True).stdout
    stream = json.loads(out)["streams"][0]
    return stream["width"], stream["height"]


def frames_of(path: Path, count: int, width: int, height: int):
    """The first `count` frames as BGR, decoded as the render decodes them."""
    process = subprocess.Popen(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0", "-frames:v", str(count),
         "-vf", render.to_bgr_filter(), "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    try:
        for index in range(count):
            frame = np.empty((height, width, 3), np.uint8)
            if not render.read_frame(process.stdout, frame):
                raise RuntimeError(f"{path.name} ended at frame {index}, expected {count}")
            yield frame
    finally:
        process.stdout.close()
        process.kill()
        process.wait()


def audio_of(path: Path) -> np.ndarray:
    """The first SECONDS (+1) of the audio, 16 kHz mono float32."""
    out = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0", "-t", str(SECONDS + 1),
         "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(out, np.float32).copy()


def track_camera(count: int, width: int, height: int) -> dict:
    """Pass 1 over the camera picture: face box, YuNet face and the hand switch weight per frame."""
    tracker = face_track.FaceTracker()
    detector = occlusion.OcclusionDetector(spinning=False)
    switch = occlusion.CameraSwitch()
    boxes, faces, hand = [], [], []
    for index, frame in enumerate(frames_of(CAMERA, count, width, height)):
        result = tracker.update(frame, index / FPS)
        boxes.append(result.box)
        faces.append(result.face)
        hand.extend(switch.push(result.box is not None and detector.covered(frame, result.box)))
    hand.extend(switch.flush())
    return {"boxes": boxes, "faces": faces, "hand": np.array(hand[:count], np.float32)}


def runs_of(mask: np.ndarray, shortest: int) -> list[tuple[int, int]]:
    """(first, end) of each run of True at least `shortest` long, end excluded."""
    runs, start = [], None
    for index, value in enumerate(list(mask) + [False]):
        if value and start is None:
            start = index
        elif not value and start is not None:
            if index - start >= shortest:
                runs.append((start, index))
            start = None
    return runs


def face_boxes(faces: list, first: int, end: int) -> np.ndarray:
    """(n, 4) YuNet boxes x, y, w, h for frames first..end-1; missed frames take the nearest found."""
    found = [i for i in range(first, end) if faces[i] is not None]
    if not found:
        raise RuntimeError(f"no face detected in frames {first}-{end - 1}")
    rows = []
    for index in range(first, end):
        nearest = min(found, key=lambda f: abs(f - index))
        face = faces[nearest]
        rows.append((face.x, face.y, face.w, face.h))
    return np.array(rows)


def tile(frame: np.ndarray, box: face_track.CropBox, text: str) -> np.ndarray:
    image = cv2.warpAffine(frame, box.matrix(TILE), (TILE, TILE), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(40, 40, 40))
    cv2.putText(image, text, (6, TILE - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, (6, TILE - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def median(values: list[float]) -> float:
    return float(np.median(values)) if values else math.nan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    languages.add_argument(parser)
    parser.add_argument("--video", type=Path, help="preview to score (default: the language's lip-sync preview)")
    parser.add_argument("--audio", type=Path,
                        help="audio for SyncNet instead of the preview's own track (e.g. out/dub_voice_ko.wav, "
                             "the dub alone); the outputs are then not written")
    args = parser.parse_args()
    render.use_language(args.lang)
    lang = render.LANG
    default = lang.paths.lipsync_preview
    if args.video is None:
        video = default
    else:
        video = args.video if args.video.is_absolute() else ROOT / args.video
    if not video.exists():
        print(f"missing {video}")
        return 1
    stem = f"lipsync_quality_{lang.code}" + ("" if video.resolve() == default.resolve() else f"_{video.stem}")
    sheet_path, json_path = OUT_DIR / f"{stem}.jpg", OUT_DIR / f"{stem}.json"

    host = machine.detect()
    print(f"GPU={gpu_name()} machine={host.id} vram_budget_mib={host.vram_budget_mib}")
    print(f"lang={lang.code} ({lang.name}) video={video.relative_to(ROOT) if video.is_relative_to(ROOT) else video}")
    width, height = video_size(CAMERA)
    if video_size(video) != (width, height):
        print(f"{video.name} is {video_size(video)}, the camera clip {width}x{height}")
        return 1
    count = SECONDS * FPS
    cv2.setNumThreads(CV_THREADS)
    started = time.perf_counter()

    # Pass 1: which frames show the generated mouth (as the render decided it).
    camera = track_camera(count, width, height)
    boxes, faces = camera["boxes"], camera["faces"]
    dub = render.dub_weights(count)
    shown = np.array([0.0 if boxes[i] is None else min(float(dub[i]), float(camera["hand"][i]))
                      for i in range(count)], np.float32)
    generated = shown == 1.0
    areas = {}
    for index in range(0, count, EVERY):
        if generated[index] and faces[index] is not None:
            area = quality.mouth_area(faces[index].landmarks, height, width)
            if area is not None:
                areas[index] = area
    kept_sample = {i for i in range(0, count, EVERY) if shown[i] == 0 and faces[i] is not None
                   and quality.mouth_area(faces[i].landmarks, height, width) is not None}
    runs = runs_of(generated, MIN_RUN)
    run_end = {end - 1: (first, end) for first, end in runs}
    in_run = np.zeros(count, bool)
    for first, end in runs:
        in_run[first:end] = True
    by_side = sorted(areas, key=lambda i: boxes[i].side)
    sheet_frames = by_side[:SHEET_EACH] + by_side[-SHEET_EACH:]
    print(f"frames: generated={int(generated.sum())} fading={int(((shown > 0) & (shown < 1)).sum())} "
          f"camera={int((shown == 0).sum())} of {count}; every {EVERY}th generated with mouth corners: "
          f"{len(areas)}; syncnet runs of >= {MIN_RUN}: {len(runs)} covering {int(in_run.sum())} frames")

    # Pass 2: the preview against the camera picture.
    net = SyncNet()
    blender = Blender()
    masks_file = masks_path(video)  # the masks the preview was blended with, if the render saved them
    masks = load_masks(masks_file) if masks_file.exists() else None
    if masks is None:
        print(f"seam mask: the fixed outline (no {masks_file.name})")
    else:
        print(f"seam mask: each frame's mouth mask from {masks_file.name} "
              f"({sum(m is not None for m in masks)} frames)")

    def blend_mask(index: int) -> tuple[np.ndarray, float]:
        """(the mask frame `index` was blended with, its box side)."""
        if masks is not None and index < len(masks) and masks[index] is not None:
            box, shape = masks[index]
            return blender.alpha(box, height, width, shape).cpu().numpy(), box.side
        return blender.alpha(boxes[index], height, width).cpu().numpy(), boxes[index].side

    preview_audio, camera_audio = audio_of(args.audio or video), audio_of(CAMERA)
    if args.audio:
        print(f"syncnet audio={args.audio} (not the preview's own track)")
    rows, kept_diff, tiles = [], [], {}
    sync, sync_camera = [], []
    run_crops = {"preview": [], "camera": []}
    smoothed, run_first = None, 0
    for index, (cam, out) in enumerate(zip(frames_of(CAMERA, count, width, height),
                                            frames_of(video, count, width, height))):
        if index in areas:
            area, box = areas[index], boxes[index]
            left, top, right, bottom = area
            rows.append({
                "frame": index, "side": round(box.side, 1), "bin": quality.size_bin(box.side),
                "sharpness": quality.sharpness(out, cam, area),
                "seam": quality.seam(out, cam, *blend_mask(index)),
                "mouth_diff": float(np.abs(out[top:bottom, left:right].astype(np.int16)
                                           - cam[top:bottom, left:right]).mean())})
            if index in sheet_frames:
                text = f"{index / FPS:.1f}s side {box.side:.0f}"
                tiles[index] = np.vstack([tile(cam, box, f"camera {text}"),
                                          tile(out, box, f"preview sharp {rows[-1]['sharpness']:.2f}")])
        elif index in kept_sample:
            left, top, right, bottom = quality.mouth_area(faces[index].landmarks, height, width)
            kept_diff.append(float(np.abs(out[top:bottom, left:right].astype(np.int16)
                                          - cam[top:bottom, left:right]).mean()))
        if in_run[index]:
            if not run_crops["preview"]:     # the first frame of a run: smooth its boxes
                run_first, run_stop = next((f, e) for f, e in runs if f <= index < e)
                smoothed = smooth_boxes(face_boxes(faces, run_first, run_stop))
            run_crops["preview"].append(face_crop(out, smoothed[index - run_first]))
            run_crops["camera"].append(face_crop(cam, smoothed[index - run_first]))
        if index in run_end:
            first, end = run_end[index]
            span = slice(first * SAMPLES_PER_FRAME, end * SAMPLES_PER_FRAME)
            sync.append(net.score(np.stack(run_crops["preview"]), preview_audio[span]))
            sync_camera.append(net.score(np.stack(run_crops["camera"]), camera_audio[span]))
            run_crops = {"preview": [], "camera": []}
    elapsed = time.perf_counter() - started

    sharp = {name: [r["sharpness"] for r in rows if r["bin"] == name] for name, _, _ in quality.SIZE_BINS}
    seams = [r["seam"] for r in rows if r["seam"] is not None]
    values = {f"sharpness_{name}": median(sharp[name]) for name in sharp}
    values["sharpness_all"] = median([r["sharpness"] for r in rows])
    values["seam"] = median(seams)

    def weighted(scores: list, field: str) -> float:
        frames = sum(s.frames for s in scores)
        return sum(getattr(s, field) * s.frames for s in scores) / frames if frames else math.nan

    values["lse_c"], values["lse_d"] = weighted(sync, "lse_c"), weighted(sync, "lse_d")
    values["camera_lse_c"] = weighted(sync_camera, "lse_c")
    values["camera_lse_d"] = weighted(sync_camera, "lse_d")
    offset = int(np.median([s.offset for s in sync])) if sync else 0
    camera_offset = int(np.median([s.offset for s in sync_camera])) if sync_camera else 0

    sides = np.array([r["side"] for r in rows])
    ratios = np.array([r["sharpness"] for r in rows])
    correlation = float(np.corrcoef(sides, ratios)[0, 1]) if len(rows) > 2 else math.nan
    print(f"frames_scored={len(rows)} (far {len(sharp['far'])}, mid {len(sharp['mid'])}, near {len(sharp['near'])}; "
          f"crop side {sides.min():.0f}-{sides.max():.0f} px)" if rows else "frames_scored=0")
    print(f"sharpness_far={values['sharpness_far']:.3f} sharpness_mid={values['sharpness_mid']:.3f} "
          f"sharpness_near={values['sharpness_near']:.3f} sharpness_all={values['sharpness_all']:.3f} "
          f"(median preview/camera Laplacian variance of the mouth area; bins < 400, 400-460, > 460 px)")
    print(f"sharpness_vs_face_size_correlation={correlation:.2f}")
    print(f"seam={values['seam']:.3f} (median change across the mask outline, preview/camera; 1.0 = no edge)")
    print(f"LSE-C={values['lse_c']:.3f} LSE-D={values['lse_d']:.3f} offset={offset} "
          f"(SyncNet, preview audio; {len(sync)} runs, {sum(s.frames for s in sync)} windows)")
    print(f"camera_LSE-C={values['camera_lse_c']:.3f} camera_LSE-D={values['camera_lse_d']:.3f} "
          f"camera_offset={camera_offset} (the same runs of the camera picture with the English audio)")
    print(f"mouth_diff_generated={median([r['mouth_diff'] for r in rows]):.2f} "
          f"mouth_diff_camera_kept={median(kept_diff):.2f} (median abs difference preview-camera, "
          f"{len(kept_diff)} kept frames sampled; should be near 0 for kept)")

    if args.audio:      # a side measurement: keep the outputs of the standard run
        print(f"elapsed={elapsed:.1f}s")
        return 0 if rows and all(math.isfinite(v) for v in values.values()) else 1
    if tiles:
        columns = [tiles[i] for i in sheet_frames if i in tiles]
        sheet = np.hstack(columns)
        cv2.imwrite(str(sheet_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"wrote {sheet_path.relative_to(ROOT)} (frames {', '.join(map(str, sheet_frames))}: "
              f"{SHEET_EACH} smallest faces, then {SHEET_EACH} largest)")
    json_path.write_text(json.dumps({
        "video": str(video), "lang": lang.code, "machine": host.id, "values": values,
        "seam_mask": str(masks_file) if masks is not None else "fixed outline",
        "offset": offset, "camera_offset": camera_offset, "frames": rows,
        "runs": [{"first": f, "end": e, "lse_c": s.lse_c, "lse_d": s.lse_d, "offset": s.offset,
                  "camera_lse_c": c.lse_c, "camera_lse_d": c.lse_d, "camera_offset": c.offset}
                 for (f, e), s, c in zip(runs, sync, sync_camera)]}, indent=1), encoding="utf-8")
    print(f"wrote {json_path.relative_to(ROOT)}")
    print(f"elapsed={elapsed:.1f}s")

    ok = rows and all(math.isfinite(v) for v in values.values())
    print("OK" if ok else "FAIL: some values could not be computed")
    return 0 if ok else 1


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    sys.exit(main())
