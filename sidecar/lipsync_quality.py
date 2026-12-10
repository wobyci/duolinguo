"""Picture-quality measures of a lip-sync preview against the camera picture (bench/lipsync_quality.py).

Each measure compares one preview frame with the camera frame it was made from, so the
camera scored against itself gives exactly 1.0.

  sharpness   Laplacian variance of the mouth area in the preview divided by the same area in
              the camera picture. Below 1: the preview's mouth is softer than the camera's.
              Mouth area: from YuNet's two mouth corners, MOUTH_WIDTH x the corner distance
              wide and MOUTH_HEIGHT x high, centred on the corners' midpoint.
  seam        How visible the edge of the pasted patch is: the mean intensity change across
              the outline of the blend mask (the derivative along the outline's normal, all
              three colour channels, after a SEAM_BLUR px blur so skin texture counts less than
              a step), in a ring around the outline, in the preview divided by the same ring in
              the camera picture. 1.0 = no visible edge. The mask is the one the preview was
              blended with (Blender.alpha), any shape; its outline is where it crosses 0.5 (the
              middle of the feathered fade, where a colour mismatch shows most), and the ring
              reaches SEAM_WIDTH x the crop side either side of it (4-7 px).
              How much an edge moves it, on 24 camera frames of the sample clip (medians;
              tests/test_lipsync_quality.py checks the first two on its own 10 frames): the
              camera 25 levels brighter inside the outline, hard edge 1.93, fading with the mask
              1.28; 10 levels brighter, hard edge 1.23; a blurred (texture-less) inside 0.91. A
              hard edge more than about 10 px from the outline is not seen (the blender's mask
              fades to 0 smoothly, so its edges sit in the fade), and a softer inside lowers
              the score, so a blurry patch with an edge can still come out near 1.

Face size: the side of face_track's smoothed crop box, binned as far / mid / near (SIZE_BINS).
"""

import math

import cv2
import numpy as np

MOUTH_WIDTH = 1.8           # times the distance between the mouth corners
MOUTH_HEIGHT = 1.3
SIZE_BINS = (("far", 0.0, 400.0), ("mid", 400.0, 460.0), ("near", 460.0, math.inf))  # crop side, px
SEAM_LEVEL = 0.5            # the mask outline: where the mask crosses this weight
SEAM_WIDTH = 0.012          # ring half-width, in crop sides (4-7 px at 317-570 px)
SEAM_BLUR = 3.0             # Gaussian sigma in frame pixels before taking derivatives


def size_bin(side: float) -> str:
    for name, low, high in SIZE_BINS:
        if low <= side < high:
            return name
    raise ValueError(f"no bin for crop side {side}")


def mouth_area(landmarks: np.ndarray, height: int, width: int) -> tuple[int, int, int, int] | None:
    """(left, top, right, bottom) in frame pixels from YuNet's 5 landmarks (rows 3 and 4 are the
    mouth corners); None if it falls outside the frame or is too small to measure."""
    right_corner, left_corner = np.asarray(landmarks[3], float), np.asarray(landmarks[4], float)
    centre = (right_corner + left_corner) / 2
    distance = float(np.linalg.norm(left_corner - right_corner))
    half_w, half_h = MOUTH_WIDTH * distance / 2, MOUTH_HEIGHT * distance / 2
    left, right = round(centre[0] - half_w), round(centre[0] + half_w)
    top, bottom = round(centre[1] - half_h), round(centre[1] + half_h)
    if left < 0 or top < 0 or right > width or bottom > height or right - left < 8 or bottom - top < 8:
        return None
    return left, top, right, bottom


def laplacian_variance(image: np.ndarray, area: tuple[int, int, int, int]) -> float:
    left, top, right, bottom = area
    grey = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(grey, cv2.CV_64F, ksize=3).var())


def sharpness(preview: np.ndarray, camera: np.ndarray, area: tuple[int, int, int, int]) -> float:
    """Laplacian variance of the mouth area, preview over camera (1.0 = as sharp as the camera)."""
    return laplacian_variance(preview, area) / max(laplacian_variance(camera, area), 1e-9)


def _ring(alpha: np.ndarray, side: float):
    """The frame region around the mask, the seam ring inside it and the unit normal of the
    outline there, (region, ring, nx, ny); None when the mask has no outline in the frame."""
    ys, xs = np.nonzero(alpha > 0)
    if not len(ys):
        return None
    half = SEAM_WIDTH * side
    margin = math.ceil(half + 4 * SEAM_BLUR + 4)
    height, width = alpha.shape
    top, bottom = max(0, ys.min() - margin), min(height, ys.max() + margin + 1)
    left, right = max(0, xs.min() - margin), min(width, xs.max() + margin + 1)
    inside = (alpha[top:bottom, left:right] >= SEAM_LEVEL).astype(np.uint8)
    if inside.all() or not inside.any():
        return None
    to_outside = cv2.distanceTransform(inside, cv2.DIST_L2, 5)       # inside pixels: distance out
    to_inside = cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5)    # outside pixels: distance in
    ring = (to_outside <= half) & (to_inside <= half)
    signed = cv2.GaussianBlur(to_inside - to_outside, (0, 0), 2.0)  # grows outwards
    ny, nx = np.gradient(signed)
    norm = np.hypot(nx, ny)
    ring &= norm > 1e-6
    if ring.sum() < 50:
        return None
    norm[norm == 0] = 1.0
    return (left, top, right, bottom), ring, nx / norm, ny / norm


def _across(image: np.ndarray, ring: np.ndarray, nx: np.ndarray, ny: np.ndarray) -> float:
    """Mean |derivative along the normal| over the ring, averaged over the colour channels."""
    smooth = cv2.GaussianBlur(image.astype(np.float32), (0, 0), SEAM_BLUR)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3) / 8
    along = np.abs(gx * nx[..., None] + gy * ny[..., None])
    return float(along[ring].mean())


def seam(preview: np.ndarray, camera: np.ndarray, alpha: np.ndarray, side: float) -> float | None:
    """Change across the outline of `alpha` (the blend mask, (H, W) in 0..1, frame pixels),
    preview over camera: 1.0 = no visible edge. side: the crop box side in frame pixels.
    None when the mask has no outline inside the frame."""
    found = _ring(np.asarray(alpha, np.float32), side)
    if found is None:
        return None
    (left, top, right, bottom), ring, nx, ny = found
    ours = _across(preview[top:bottom, left:right], ring, nx, ny)
    theirs = _across(camera[top:bottom, left:right], ring, nx, ny)
    return ours / max(theirs, 1e-9)
