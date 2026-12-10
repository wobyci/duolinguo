"""T29: the per-frame mouth mask and the sharpening by enlargement in sidecar/blend.py.

On 10 frames of the sample clip (one every 10 s of the first 2 min):
- outside the mouth mask the frame is unchanged; inside it the generated crop is pasted;
- when the generated crop shows the same mouth as the camera, only the lips are taken: the chin,
  the cheeks and the area below the nose stay the camera's, and the mask is much smaller than T12's
  fixed outline;
- a changed area that touches the lips (an open mouth, a lowered jaw) makes the mask grow up to its
  limit; a change that does not touch the lips (elsewhere on the face) does not;
- the mask has no hard edge;
- the sharpening grows with the enlargement factor and leaves flat areas and the mean colour alone;
- MouthShaper grows the mask at once and shrinks it slowly;
- the masks a render saves come back exactly (bench/lipsync_quality.py reads them for the seam).
"""

import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sidecar import blend  # noqa: E402
from sidecar.blend import Blender, MouthShape, MouthShaper, load_masks, save_masks  # noqa: E402
from sidecar.face_track import CROP_SIZE, CropBox, FaceTracker, crop_face  # noqa: E402

VIDEO = ROOT / "samples" / "host_10min.mp4"
FRAMES = np.linspace(100, 2900, 10).astype(int)


def decode(index: int) -> np.ndarray:
    out = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(VIDEO), "-map", "0:v:0",
         "-vf", f"select=eq(n\\,{index}),scale=in_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,"
                "format=bgr24",
         "-fps_mode", "passthrough", "-frames:v", "1", "-f", "rawvideo", "-"],
        check=True, capture_output=True).stdout
    return np.frombuffer(out, np.uint8).reshape(1280, 720, 3).copy()


@pytest.fixture(scope="module")
def samples() -> list[tuple[np.ndarray, CropBox, np.ndarray, np.ndarray]]:
    """(frame, box, YuNet landmarks, camera crop) for frames spread over the first 2 minutes."""
    if not VIDEO.exists():
        pytest.skip(f"missing {VIDEO}")
    tracker = FaceTracker()
    found = []
    for index in FRAMES:
        frame = decode(int(index))
        result = tracker.update(frame, index / 25)     # first detection: the box is the raw box
        assert result.detected, f"no face in frame {index}"
        found.append((frame, result.box, result.face.landmarks, crop_face(frame, result.box)))
        tracker = FaceTracker()                         # frames are 10 s apart: no smoothing across them
    return found


@pytest.fixture(scope="module")
def blender() -> Blender:
    return Blender("cuda" if torch.cuda.is_available() else "cpu")


def solid(value: int) -> np.ndarray:
    return np.full((CROP_SIZE, CROP_SIZE, 3), value, np.uint8)


def mouth_width(landmarks: np.ndarray, box: CropBox) -> float:
    left, right = blend.mouth_corners(landmarks, box)
    return float(np.linalg.norm(right - left))


def changed_pixels(blender: Blender, frame: np.ndarray, box: CropBox, shape: MouthShape | None) -> np.ndarray:
    """Where a white crop pasted with this mask changes the frame (no colour match, no sharpening)."""
    out = blender.blend(frame, solid(255), box, colour_match=False, shape=shape, sharpen=False)
    return (out != frame).any(axis=2)


def to_crop(box: CropBox, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Frame pixel centres to crop pixel coordinates."""
    scale = CROP_SIZE / box.side
    return (cols + 0.5 - box.x0) * scale, (rows + 0.5 - box.y0) * scale


def test_outside_the_mouth_mask_is_unchanged(blender, samples):
    for frame, box, marks, crop in samples:
        generated = np.clip(crop.astype(np.int16) + [30, -20, 15], 0, 255).astype(np.uint8)
        generated[175:215, 100:156] = 40        # a different mouth
        shape = blend.measure_mouth(crop, generated, marks, box)
        before = frame.copy()
        out = blender.blend(frame, generated, box, shape=shape)
        assert np.array_equal(frame, before), "the input frame was modified"
        outside = blender.alpha(box, *frame.shape[:2], shape).cpu().numpy() == 0
        diff = np.abs(out.astype(np.int16) - frame.astype(np.int16)).max(axis=2)
        assert diff[outside].max() <= 1
        assert diff[~outside].max() > 20, "nothing was blended"


def test_same_mouth_takes_only_the_lips(blender, samples):
    """Generated crop = camera crop: the mask is the solid part around the camera's lips (BASE_*)."""
    for frame, box, marks, crop in samples:
        shape = blend.measure_mouth(crop, crop, marks, box)
        width = mouth_width(marks, box)
        assert shape.side == pytest.approx(blend.BASE_SIDE * width)
        assert shape.up == pytest.approx(blend.BASE_UP * width)
        assert shape.down == pytest.approx(blend.BASE_DOWN * width)

        rows, cols = np.nonzero(changed_pixels(blender, frame, box, shape))
        u, v = to_crop(box, rows, cols)
        du, dv = u - shape.cx, v - shape.cy
        along = du * math.cos(shape.angle) + dv * math.sin(shape.angle)     # the mask's own axes
        across = dv * math.cos(shape.angle) - du * math.sin(shape.angle)
        fade = blend.FADE + 2           # + the bicubic resampling of the mask
        assert across.max() < shape.down + fade, "the chin was taken"
        assert -across.min() < shape.up + fade, "the area under the nose was taken"
        assert np.abs(along).max() < shape.side + fade, "the cheeks were taken"
        assert v.max() < 240, "the chin was taken"
        # the mouth between the corners is fully replaced
        centre = np.round((marks[3] + marks[4]) / 2).astype(int)
        out = blender.blend(frame, solid(255), box, colour_match=False, shape=shape, sharpen=False)
        assert (out[centre[1] - 2:centre[1] + 3, centre[0] - 4:centre[0] + 5] == 255).all()
        # far smaller than the fixed lower-face outline of T12
        fixed = changed_pixels(blender, frame, box, None).sum()
        assert len(rows) < 0.5 * fixed, (len(rows), fixed)


def test_a_change_touching_the_lips_grows_the_mask(samples):
    for frame, box, marks, crop in samples:
        width = mouth_width(marks, box)
        left, right = blend.mouth_corners(marks, box)
        cx, cy = (left + right) / 2
        base = blend.measure_mouth(crop, crop, marks, box)

        jaw = crop.copy()               # a dark open mouth reaching 0.7 mouth widths below the centre
        cv2.ellipse(jaw, (round(cx), round(cy + 0.3 * width)), (round(0.4 * width), round(0.4 * width)),
                    0, 0, 360, (20, 20, 40), -1)
        grown = blend.measure_mouth(crop, jaw, marks, box)
        assert grown.down > base.down + 0.2 * width
        assert grown.down <= blend.MAX_DOWN * width + 1e-6

        everything = np.zeros_like(crop)  # changed everywhere: capped at the limits
        capped = blend.measure_mouth(crop, everything, marks, box)
        assert capped.side <= blend.MAX_SIDE * width + 1e-6
        assert capped.up <= blend.MAX_UP * width + 1e-6
        assert capped.down <= blend.MAX_DOWN * width + 1e-6

        elsewhere = crop.copy()         # a change on the cheek, not touching the lips
        cv2.circle(elsewhere, (round(cx - 0.9 * width), round(cy - 0.45 * width)), 6, (255, 255, 255), -1)
        assert blend.measure_mouth(crop, elsewhere, marks, box) == base


def test_no_hard_edge_at_the_mouth_mask(blender, samples):
    """White minus black pasted with the mask is the mask as applied (0..255). The fade is FADE crop
    pixels, so a smoothstep over it rises at most 1.5 * 255 / (FADE * side / 256) levels per frame
    pixel along the axes; the superellipse's corners and the resampling add a little."""
    for frame, box, marks, crop in samples:
        generated = crop.copy()
        cv2.ellipse(generated, (128, 200), (30, 20), 0, 0, 360, (20, 20, 40), -1)
        shape = blend.measure_mouth(crop, generated, marks, box)
        white = blender.blend(frame, solid(255), box, colour_match=False, shape=shape, sharpen=False)
        black = blender.blend(frame, solid(0), box, colour_match=False, shape=shape, sharpen=False)
        weight = white.astype(np.int16) - black.astype(np.int16)
        assert weight.max() == 255
        smooth = 1.5 * 255 / (blend.FADE * box.side / CROP_SIZE)
        limit = 1.3 * smooth + 2
        steps = max(np.abs(np.diff(weight, axis=0)).max(), np.abs(np.diff(weight, axis=1)).max())
        assert steps <= limit, (steps, limit, box.side)
        assert steps < 64, "a hard edge steps 255 levels"


def test_sharpening_grows_with_enlargement():
    assert blend.sharpen_amount(CROP_SIZE) == 0
    assert blend.sharpen_amount(200) == 0            # a box smaller than the crop is not enlarged
    sides = [256, 317, 400, 460, 520, 570]
    amounts = [blend.sharpen_amount(s) for s in sides]
    assert all(a < b for a, b in zip(amounts, amounts[1:]))
    assert blend.sharpen_amount(570) == pytest.approx(blend.SHARPEN_PER_X * (570 / 256 - 1))
    assert blend.sharpen_amount(5000) == blend.SHARPEN_MAX


def test_sharpening_adds_detail_but_keeps_flat_areas(blender, samples):
    frame, box, marks, crop = max(samples, key=lambda s: s[1].side)    # the largest face: most enlarged
    soft = cv2.GaussianBlur(crop, (0, 0), 1.5)
    shape = blend.measure_mouth(crop, soft, marks, box)
    inside = blender.alpha(box, *frame.shape[:2], shape).cpu().numpy() > 0.99

    def detail(sharpen: bool) -> float:
        out = blender.blend(frame, soft, box, shape=shape, sharpen=sharpen, colour_match=False)
        grey = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float64)
        return float(cv2.Laplacian(grey, cv2.CV_64F)[inside].var())

    assert detail(True) > 1.3 * detail(False)
    # flat stays flat (the T12 tests rely on this), and the mean colour is kept
    for side in (300, 500):
        flat = blender.blend(np.full((1280, 720, 3), 90, np.uint8), solid(90), CropBox(360, 640, side))
        assert (flat == 90).all()
    crop_t = torch.from_numpy(crop).permute(2, 0, 1)[None].float().to(blender.device)
    sharpened = blender._sharpen(crop_t, blend.sharpen_amount(box.side))
    assert abs(float(sharpened.mean() - crop_t.mean())) < 0.5


def test_shaper_grows_at_once_and_shrinks_slowly(samples):
    frame, box, marks, crop = samples[0]
    width = mouth_width(marks, box)
    jaw = crop.copy()
    left, right = blend.mouth_corners(marks, box)
    cx, cy = (left + right) / 2
    cv2.ellipse(jaw, (round(cx), round(cy + 0.3 * width)), (round(0.4 * width), round(0.4 * width)),
                0, 0, 360, (20, 20, 40), -1)
    shaper = MouthShaper()
    first = shaper.update(0.0, crop, crop, marks, box)
    opened = shaper.update(0.04, crop, jaw, marks, box)
    assert opened.down == pytest.approx(blend.measure_mouth(crop, jaw, marks, box).down, rel=0.02)
    assert opened.down > first.down + 0.2 * width
    previous = opened
    for frame_index in range(2, 40):
        shape = shaper.update(frame_index * 0.04, crop, crop, marks, box)
        assert shape.down >= previous.down - blend.RELEASE * width * 1.02 - 1e-6
        assert shape.down <= previous.down + 1e-6
        previous = shape
    assert previous.down == pytest.approx(first.down, rel=0.02)


def test_gpu_frame_gives_the_same_result(blender, samples):
    if blender.device.type != "cuda":
        pytest.skip("no GPU")
    frame, box, marks, crop = samples[3]
    generated = cv2.GaussianBlur(crop, (0, 0), 1.0)
    shape = blend.measure_mouth(crop, generated, marks, box)
    on_gpu = blender.blend(torch.from_numpy(frame).cuda(), torch.from_numpy(generated).cuda(), box, shape=shape)
    assert np.array_equal(on_gpu.cpu().numpy(), blender.blend(frame, generated, box, shape=shape))


def test_saved_masks_come_back_exactly(blender, samples, tmp_path):
    boxes, shapes = [], []
    for frame, box, marks, crop in samples:
        boxes.append(box)
        shapes.append(blend.measure_mouth(crop, cv2.GaussianBlur(crop, (0, 0), 1.0), marks, box))
    boxes.append(None)                  # a frame that kept the camera picture
    shapes.append(None)
    path = tmp_path / "x_masks.json"
    save_masks(path, boxes, shapes)
    loaded = load_masks(path)
    assert loaded[-1] is None
    for (frame, *_), box, shape, item in zip(samples, boxes, shapes, loaded):
        assert item == (box, shape)
        assert torch.equal(blender.alpha(box, *frame.shape[:2], shape),
                           blender.alpha(item[0], *frame.shape[:2], item[1]))
    assert blend.masks_path(Path("out/lipsync_preview_zh.mp4")) == Path("out/lipsync_preview_zh_masks.json")


def test_shape_tables_fade_and_ring():
    shape = MouthShape(128.0, 190.0, math.radians(5), 40.0, 13.0, 21.0)
    mask, ring = blend.shape_tables(shape)
    assert mask.dtype == np.float32 and mask.shape == (CROP_SIZE, CROP_SIZE)
    assert mask[190, 128] == 1 and mask[190, 128 + 39] == 1
    assert mask[190, 128 + 40 + int(blend.FADE) + 2] == 0
    assert 0 < mask[190, 128 + 45] < 1
    assert mask.min() == 0 and mask.max() == 1
    # the colour ring lies around the outline, outside the solid part
    assert ring.sum() > 0 and (mask[ring > 0] < 1).all()
