"""Feathered blend, on 10 frames of the sample clip (T12)."""

import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from sidecar.blend import Blender
from sidecar.face_track import CROP_SIZE, CropBox, FaceTracker, box_from_face, crop_face

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "samples" / "host_10min.mp4"

FRAMES = 10
# A hard edge between black and white steps 255 levels in one pixel. The fade here
# is at least 17 crop pixels wide, 20 frame pixels at the smallest face on the
# sample, so a smooth fade steps about 19 levels at most.
MAX_STEP = 24
MIN_FPS = 150.0


@pytest.fixture(scope="module")
def blender() -> Blender:
    return Blender()


@pytest.fixture(scope="module")
def samples() -> list[tuple[np.ndarray, CropBox]]:
    """(frame, face box) for frames spread over the first 2 minutes."""
    capture = cv2.VideoCapture(str(VIDEO))
    assert capture.isOpened(), f"cannot open {VIDEO}"
    tracker = FaceTracker()
    found = []
    for index in np.linspace(100, 2900, FRAMES).astype(int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        assert ok
        faces = tracker.detect(frame)
        assert faces, f"no face in frame {index}"
        found.append((frame, box_from_face(max(faces, key=lambda f: f.w * f.h))))
    capture.release()
    return found


def solid(value: int) -> np.ndarray:
    return np.full((CROP_SIZE, CROP_SIZE, 3), value, np.uint8)


def changed_crop(frame: np.ndarray, box: CropBox) -> np.ndarray:
    """Stands in for MuseTalk: the real crop, mirrored and recoloured, so it differs a lot."""
    crop = crop_face(frame, box)[:, ::-1].astype(np.int16)
    return np.clip(crop + [30, -20, 15], 0, 255).astype(np.uint8)


def test_pixels_outside_the_mask_are_unchanged(blender, samples):
    for frame, box in samples:
        before = frame.copy()
        out = blender.blend(frame, changed_crop(frame, box), box)
        assert np.array_equal(frame, before), "the input frame was modified"

        outside = blender.alpha(box, *frame.shape[:2]).cpu().numpy() == 0
        diff = np.abs(out.astype(np.int16) - frame.astype(np.int16))
        assert diff[outside].max() <= 1
        assert diff[~outside].max() > 20, "nothing was blended"


def test_only_the_lower_face_is_touched(blender, samples):
    for frame, box in samples:
        out = blender.blend(frame, solid(255), box, colour_match=False)
        rows, cols = np.nonzero((out != frame).any(axis=2))
        assert rows.min() > box.cy, "changed above the nose bridge"
        assert rows.max() < box.y0 + box.side
        assert cols.min() > box.x0 + 0.15 * box.side
        assert cols.max() < box.x0 + 0.85 * box.side
        # the mouth itself is fully replaced
        mouth_x, mouth_y = round(box.cx), round(box.y0 + box.side * 190 / CROP_SIZE)
        assert (out[mouth_y - 5:mouth_y + 5, mouth_x - 5:mouth_x + 5] == 255).all()


def test_no_hard_edge_at_the_mask_border(blender, samples):
    for frame, box in samples:
        white = blender.blend(frame, solid(255), box, colour_match=False)
        black = blender.blend(frame, solid(0), box, colour_match=False)
        weight = white.astype(np.int16) - black.astype(np.int16)   # the mask as applied, 0..255
        assert weight.max() == 255
        assert np.abs(np.diff(weight, axis=0)).max() <= MAX_STEP
        assert np.abs(np.diff(weight, axis=1)).max() <= MAX_STEP


def test_colour_match_removes_a_colour_shift(blender, samples):
    for frame, box in samples:
        crop = crop_face(frame, box)
        shifted = np.clip(crop.astype(np.int16) + [-18, 8, 22], 0, 255).astype(np.uint8)
        inside = blender.alpha(box, *frame.shape[:2]).cpu().numpy() > 0.99

        def colour_error(**options) -> float:
            out = blender.blend(frame, shifted, box, **options)
            difference = out[inside].astype(np.float64) - frame[inside]
            return float(np.abs(difference.mean(axis=0)).max())

        assert colour_error(colour_match=False) > 6
        assert colour_error() < 2


def test_gpu_frame_gives_the_same_result(blender, samples):
    frame, box = samples[0]
    crop = changed_crop(frame, box)
    on_gpu = blender.blend(torch.from_numpy(frame).cuda(), torch.from_numpy(crop).cuda(), box)
    assert on_gpu.is_cuda
    assert np.array_equal(on_gpu.cpu().numpy(), blender.blend(frame, crop, box))


@pytest.mark.parametrize("box", [CropBox(0, 100, 300), CropBox(700, 1270, 400),
                                 CropBox(-500, -500, 100)])
def test_box_past_the_frame_edge(blender, box):
    frame = np.full((1280, 720, 3), 90, np.uint8)
    out = blender.blend(frame, solid(90), box)
    assert out.shape == frame.shape
    assert np.array_equal(out, frame)


def test_wrong_input_is_rejected(blender):
    frame = np.zeros((1280, 720, 3), np.uint8)
    box = CropBox(360, 400, 400)
    with pytest.raises(ValueError):
        blender.blend(frame, np.zeros((128, 128, 3), np.uint8), box)
    with pytest.raises(ValueError):
        blender.blend(frame, np.zeros((CROP_SIZE, CROP_SIZE, 3), np.float32), box)


def test_speed():
    run = subprocess.run([sys.executable, str(ROOT / "bench" / "blend_bench.py")],
                         capture_output=True, text=True)
    print(run.stdout + run.stderr)
    found = re.search(r"^fps=([\d.]+)$", run.stdout, re.MULTILINE)
    assert found, run.stdout + run.stderr
    assert float(found.group(1)) >= MIN_FPS
