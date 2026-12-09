"""Crop geometry and smoothing. No sample video or model needed."""

import numpy as np
import pytest

from sidecar.face_track import (CROP_SIZE, BoxSmoother, CropBox, Face, OneEuro,
                                box_from_face, crop_face)


def make_face() -> Face:
    landmarks = np.array([[160, 200], [240, 200], [200, 260], [170, 310], [230, 310]], float)
    return Face(x=100, y=100, w=200, h=280, landmarks=landmarks, score=0.9)


def test_box_is_centred_on_nose_bridge_and_reaches_past_chin():
    face = make_face()
    box = box_from_face(face)
    assert box.cx == pytest.approx(200)
    assert 200 < box.cy < 260                   # between the eyes and the nose tip
    assert box.y0 + box.side > face.y + face.h  # chin inside
    assert box.cy < 310                         # mouth in the lower half


def test_crop_maps_box_to_output():
    frame = np.zeros((400, 400, 3), np.uint8)
    frame[100:200, 100:200] = 255
    crop = crop_face(frame, CropBox(cx=200, cy=200, side=200))
    assert crop.shape == (CROP_SIZE, CROP_SIZE, 3)
    half = CROP_SIZE // 2
    # Top-left quarter is the white square; bilinear sampling blends its outermost pixels.
    assert crop[2:half - 2, 2:half - 2].min() == 255
    assert crop[half + 2:, half + 2:].max() == 0


def test_crop_past_the_frame_edge_repeats_edge_pixels():
    frame = np.full((100, 100, 3), 90, np.uint8)
    crop = crop_face(frame, CropBox(cx=0, cy=0, side=80))
    assert (crop == 90).all()


def test_one_euro_reduces_noise_on_a_still_signal():
    noisy = 100 + np.random.default_rng(0).normal(0, 3, 500)
    smooth = OneEuro(min_cutoff=1.0, beta=0.0)
    out = np.array([smooth(x, i / 25) for i, x in enumerate(noisy)])
    assert np.abs(np.diff(out)).mean() < 0.4 * np.abs(np.diff(noisy)).mean()


def test_one_euro_follows_fast_movement_more_closely_with_beta():
    def lag(beta: float) -> float:
        smooth = OneEuro(min_cutoff=1.0, beta=beta)
        out = [smooth(8.0 * i, i / 25) for i in range(100)]  # 200 px/s
        return 8.0 * 99 - out[-1]

    assert lag(0.05) < 0.3 * lag(0.0)


def test_one_euro_rejects_time_going_backwards():
    smooth = OneEuro(min_cutoff=1.0, beta=0.0)
    smooth(1.0, 1.0)
    with pytest.raises(ValueError):
        smooth(2.0, 1.0)


def test_smoother_passes_first_box_through():
    box = CropBox(10.0, 20.0, 30.0)
    assert BoxSmoother()(box, 0.0) == box
