"""Paste a generated mouth back into the full frame, on the GPU.

Only a soft-edged patch around the mouth is taken from the generated crop. The
mask is defined in crop coordinates (the 256x256 framing of face_track) and
sampled at frame resolution, so it follows the face box at any size. Outside its
outline the pixels keep their camera values.

Two masks:
  - MouthShape (T29, what the lip-sync render uses): fitted to each frame's
    mouth. MouthShaper finds it from the camera's mouth corners (YuNet) and from
    where the generated crop differs from the camera crop (an open mouth, teeth,
    a lip or the jaw in another place), so it takes the lips and inner mouth of
    both pictures and as much of the chin and cheeks as the movement needs. The
    skin, stubble and chin around it stay the camera's.
  - the fixed outline (T12), used when no shape is given: a superellipse over
    the whole lower face.

Colour match: the generated crop is compared with the camera picture in a ring
around the mask, where both show the same thing. The difference, smoothed into a
slowly varying offset, is added to the generated pixels before blending.

Sharpening: MuseTalk always makes 256x256 crops, and the crop is enlarged to the
face box (up to 2.65x on the sample), so the larger the face, the softer the
pasted mouth looks. The generated crop gets an unsharp mask whose amount grows
with the enlargement factor (box side / 256): none at 256 px, SHARPEN_PER_X per
1x of enlargement above that (sharpen_amount).

Detail crop (T30): blend(..., detail=...) pastes from a larger version of the generated crop (any
square size, e.g. sidecar.restore.MouthSR's 1024x1024 super-resolution, or MuseTalk run at 384).
The mask, the colour match and the mouth shape still come from the 256 crop; only the pixels that
are pasted come from the detail crop, and the sharpening amount follows its enlargement
(box side / detail side, so none when the detail crop is larger than the box).

    blender = Blender()
    shaper = MouthShaper()
    shape = shaper.update(seconds, camera_crop, generated_crop, face.landmarks, box)
    out = blender.blend(frame_bgr, generated_crop, box, shape=shape)   # same type as frame_bgr

frame_bgr is uint8 BGR (H, W, 3), a numpy array or a torch tensor, and is not
modified. With a numpy frame only the part under the box goes to the GPU and
back. generated_crop is uint8 BGR (256, 256, 3), as MuseTalk.generate returns it.

The mouth mask and its colour ring are made on the CPU at crop size (shape_tables)
and the mask is resampled to the frame together with the crop, which keeps the
number of small GPU steps low: in the lip-sync render the blend shares the GPU
with MuseTalk and each step waits for room.

There is no occlusion handling here: a hand in front of the mouth is painted over
(sidecar/occlusion.py switches to the camera picture there; it looks for hands
inside the fixed outline, which is larger than any mouth mask).
"""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from sidecar.face_track import CROP_SIZE, CropBox, OneEuro

# The fixed mask (T12), in pixels of the 256x256 crop. The nose tip is near y=145,
# the mouth near y=190 and the chin near y=246.
CENTRE_X = 128.0
CENTRE_Y = 197.0
RADIUS_X = 80.0
RADIUS_Y = 57.0
POWER = 2.5             # superellipse: 2 is an ellipse, higher is boxier
SOLID = 0.7             # fully generated inside this fraction of the radius, then fading to 0

RING = (0.9, 1.35)      # colour is compared between these fractions of the radius
CELL = 16               # colour offsets are averaged over cells of this many crop pixels
SIGMA = 2.0             # and smoothed with this Gaussian, in cells
MAX_OFFSET = 40.0       # levels; limits the damage when something covers the ring

# The mouth mask (T29). Sizes are in crop pixels or in mouth widths (the distance
# between the camera's mouth corners in the crop, about 60-90 crop pixels).
# Tuned on 286 frames of the sample (all face sizes) by looking at 1:1 crops of
# near faces: the camera's lips and teeth must not show at the edge, and as much
# of the moustache and chin stubble as possible should stay.
SHAPE_POWER = 2.5       # superellipse, as the fixed mask
FADE = 10.0             # crop pixels from the solid part to the outline (weight 0)
SHAPE_RING = (0.85, 1.4)    # colour compared between these fractions of the outline's radius
BASE_SIDE = 0.56        # solid part around the camera's lips: centre to each side, in mouth widths
BASE_UP = 0.18          # centre to the top (upper lip)
BASE_DOWN = 0.30        # centre to the bottom (lower lip)
MAX_SIDE = 0.85         # the most the movement may add up to
MAX_UP = 0.45           # (below the nose)
MAX_DOWN = 0.95         # (the chin)
DIFF_BLUR = 2.0         # crop pixels; the crops are compared after this blur, so the missing skin
DIFF_LEVEL = 24.0       # texture does not count, only a change of at least this many levels
DIFF_MARGIN = 5.0       # and the solid part reaches this many crop pixels past such a change
SEARCH = (0.95, 0.6, 1.1)   # where changes are looked for: side, up, down, in mouth widths
RELEASE = 0.04          # the solid part shrinks by at most this many mouth widths per frame
POSITION_CUTOFF = 1.5   # One-Euro filter on the mouth position, width and angle
POSITION_BETA = 0.05

# Sharpening of the generated crop (unsharp mask at crop resolution).
SHARPEN_SIGMA = 1.0     # crop pixels
SHARPEN_PER_X = 1.5     # amount per 1x of enlargement above 1x: 0.36 at a 317 px box, 1.8 at 565 px
SHARPEN_MAX = 2.5

_CENTRES = np.arange(CROP_SIZE, dtype=np.float32) + 0.5


def _gaussian(sigma: float) -> np.ndarray:
    reach = math.ceil(3 * sigma)
    x = np.arange(-reach, reach + 1, dtype=np.float64)
    kernel = np.exp(-x ** 2 / (2 * sigma ** 2))
    return (kernel / kernel.sum()).astype(np.float32)


@dataclass(frozen=True)
class MouthShape:
    """The part of the crop taken from the generated mouth, in 256x256 crop pixels.

    A superellipse around (cx, cy), turned by `angle` (radians, the line through the
    mouth corners), fully generated out to `side` px either side, `up` px above and
    `down` px below the centre, then fading to 0 over FADE px."""

    cx: float
    cy: float
    angle: float
    side: float
    up: float
    down: float

    @classmethod
    def from_list(cls, values) -> "MouthShape":
        return cls(*map(float, values))


def _radius(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """How far crop points are from the fixed mask's centre; 1 is the outline."""
    x = ((u - CENTRE_X) / RADIUS_X).abs()
    y = ((v - CENTRE_Y) / RADIUS_Y).abs()
    return (x ** POWER + y ** POWER) ** (1 / POWER)


def _alpha(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Fixed mask weight at crop points: 1 in the middle, 0 from the outline outwards."""
    t = ((1 - _radius(u, v)) / (1 - SOLID)).clamp(0, 1)
    return t * t * (3 - 2 * t)  # smoothstep: no kink where the fade starts or ends


def shape_tables(shape: MouthShape) -> tuple[np.ndarray, np.ndarray]:
    """(mask, colour ring) of a mouth shape over the 256x256 crop, float32 (256, 256).

    mask: 1 on the solid part, a smoothstep fade to 0 at the outline FADE px further out.
    ring: 1 where the colour is compared (SHAPE_RING of the outline's radius), else 0."""
    mask = np.zeros((CROP_SIZE, CROP_SIZE), np.float32)
    ring = np.zeros((CROP_SIZE, CROP_SIZE), np.float32)
    reach = (max(shape.side, shape.up, shape.down) + FADE) * SHAPE_RING[1] + 2
    x0, x1 = max(0, int(shape.cx - reach)), min(CROP_SIZE, int(shape.cx + reach) + 2)
    y0, y1 = max(0, int(shape.cy - reach)), min(CROP_SIZE, int(shape.cy + reach) + 2)
    if x1 <= x0 or y1 <= y0:
        return mask, ring
    du = _CENTRES[None, x0:x1] - np.float32(shape.cx)
    dv = _CENTRES[y0:y1, None] - np.float32(shape.cy)
    cos, sin = np.float32(math.cos(shape.angle)), np.float32(math.sin(shape.angle))
    x = np.abs(du * cos + dv * sin)
    y = dv * cos - du * sin
    reach_y = np.where(y < 0, np.float32(shape.up), np.float32(shape.down))
    y = np.abs(y)
    p = np.float32(SHAPE_POWER)
    solid = ((x / np.float32(shape.side)) ** p + (y / reach_y) ** p) ** (1 / p)
    outline = ((x / np.float32(shape.side + FADE)) ** p + (y / (reach_y + np.float32(FADE))) ** p) ** (1 / p)
    # Along each ray from the centre both radii grow in proportion, so this is the
    # fraction of the way from the solid part's edge to the outline.
    ratio = solid / np.maximum(outline, 1e-6)
    t = np.clip((solid - 1) / np.maximum(ratio - 1, 1e-6), 0, 1)
    t = 1 - t
    weight = t * t * (3 - 2 * t)
    weight[solid <= 1] = 1
    weight[outline >= 1] = 0
    mask[y0:y1, x0:x1] = weight
    ring[y0:y1, x0:x1] = (outline >= SHAPE_RING[0]) & (outline <= SHAPE_RING[1])
    return mask, ring


def enlargement(side: float, size: int = CROP_SIZE) -> float:
    """How much the generated crop (size x size, 256 unless a detail crop) is enlarged to fit the face box."""
    return side / size


def sharpen_amount(side: float, size: int = CROP_SIZE) -> float:
    """Unsharp-mask amount for a box of this side: grows with the enlargement factor."""
    return min(SHARPEN_MAX, SHARPEN_PER_X * max(0.0, enlargement(side, size) - 1.0))


class Blender:
    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device)
        centres = torch.arange(CROP_SIZE, device=self.device, dtype=torch.float32) + 0.5
        self._centres = centres
        v, u = torch.meshgrid(centres, centres, indexing="ij")
        radius = _radius(u, v)
        self._ring = ((radius >= RING[0]) & (radius <= RING[1])).float()[None, None]
        self._cells = _gaussian(SIGMA)
        self._kernel = torch.from_numpy(self._cells).to(self.device)
        self._ring_weight = self._smooth(F.avg_pool2d(self._ring, CELL))
        # Unsharp mask as one convolution: crop + a (crop - blur) = (delta + a (delta - blur)) * crop.
        blur = _gaussian(SHARPEN_SIGMA)
        blur = np.outer(blur, blur)
        delta = np.zeros_like(blur)
        delta[len(blur) // 2, len(blur) // 2] = 1
        self._delta = torch.from_numpy(delta)[None, None].to(self.device)
        self._detail = torch.from_numpy(delta - blur)[None, None].to(self.device)

    def _smooth(self, cells: torch.Tensor) -> torch.Tensor:
        """Separable Gaussian over (1, C, h, w), treating outside as empty."""
        channels, reach = cells.shape[1], len(self._kernel) // 2
        across = self._kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
        cells = F.conv2d(cells, across, padding=(0, reach), groups=channels)
        return F.conv2d(cells, across.transpose(2, 3), padding=(reach, 0), groups=channels)

    def _sharpen(self, crop: torch.Tensor, amount: float) -> torch.Tensor:
        """Unsharp mask of a (1, 3, S, S) crop (sigma in its own pixels); edges repeated outside."""
        kernel = torch.add(self._delta, self._detail, alpha=amount).expand(3, 1, -1, -1).contiguous()
        reach = kernel.shape[-1] // 2
        return F.conv2d(F.pad(crop, (reach, reach, reach, reach), mode="replicate"), kernel, groups=3)

    @staticmethod
    def region(box: CropBox, height: int, width: int) -> tuple[int, int, int, int] | None:
        """(left, top, right, bottom) of the frame pixels the box touches, or None."""
        left, top = max(0, math.floor(box.x0)), max(0, math.floor(box.y0))
        right = min(width, math.ceil(box.x0 + box.side))
        bottom = min(height, math.ceil(box.y0 + box.side))
        if right <= left or bottom <= top:
            return None
        return left, top, right, bottom

    def _crop_coordinates(self, box: CropBox, region: tuple) -> tuple[torch.Tensor, torch.Tensor]:
        """Where each pixel centre of the region falls in the crop: (u, v), each (h, w)."""
        left, top, right, bottom = region
        scale = CROP_SIZE / box.side
        x = torch.arange(left, right, device=self.device, dtype=torch.float32)
        y = torch.arange(top, bottom, device=self.device, dtype=torch.float32)
        v, u = torch.meshgrid((y + 0.5 - box.y0) * scale, (x + 0.5 - box.x0) * scale, indexing="ij")
        return u, v

    def _region_grid(self, box: CropBox, region: tuple) -> torch.Tensor:
        """(1, h, w, 2) grid_sample coordinates in the crop of the region's pixel centres."""
        left, top, right, bottom = region
        width, height, scale = right - left, bottom - top, CROP_SIZE / box.side
        sx, sy = scale * width / CROP_SIZE, scale * height / CROP_SIZE
        theta = torch.tensor([[[sx, 0.0, sx + 2 * scale * (left - box.x0) / CROP_SIZE - 1],
                               [0.0, sy, sy + 2 * scale * (top - box.y0) / CROP_SIZE - 1]]], dtype=torch.float32)
        return F.affine_grid(theta.to(self.device), [1, 1, height, width], align_corners=False)

    def _crop_grid(self, box: CropBox, region: tuple) -> torch.Tensor:
        """(1, 256, 256, 2) grid_sample coordinates in the region of the crop's pixel centres."""
        left, top, right, bottom = region
        sx, sy = box.side / (right - left), box.side / (bottom - top)
        theta = torch.tensor([[[sx, 0.0, sx + 2 * (box.x0 - left) / (right - left) - 1],
                               [0.0, sy, sy + 2 * (box.y0 - top) / (bottom - top) - 1]]], dtype=torch.float32)
        return F.affine_grid(theta.to(self.device), [1, 1, CROP_SIZE, CROP_SIZE], align_corners=False)

    def _shape_inputs(self, shape: MouthShape) -> tuple[torch.Tensor, torch.Tensor]:
        """((1, 2, 256, 256) mask and ring, (1, 1, 16, 16) the ring's smoothed cell weight), on the GPU."""
        mask, ring = shape_tables(shape)
        cells = ring.reshape(CROP_SIZE // CELL, CELL, CROP_SIZE // CELL, CELL).mean(axis=(1, 3))
        weight = cv2.sepFilter2D(cells, cv2.CV_32F, self._cells, self._cells, borderType=cv2.BORDER_CONSTANT)
        tables = torch.from_numpy(np.stack([mask, ring])[None]).to(self.device)
        return tables, torch.from_numpy(weight[None, None]).to(self.device)

    def _sample_mask(self, mask: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        return F.grid_sample(mask, grid, mode="bicubic", padding_mode="zeros", align_corners=False).clamp(0, 1)

    def alpha(self, box: CropBox, height: int, width: int, shape: MouthShape | None = None) -> torch.Tensor:
        """The mask for a whole frame, (height, width) in 0..1: the fixed outline, or `shape`
        exactly as blend() applies it."""
        mask = torch.zeros(height, width, device=self.device)
        region = self.region(box, height, width)
        if region is not None:
            left, top, right, bottom = region
            if shape is None:
                mask[top:bottom, left:right] = _alpha(*self._crop_coordinates(box, region))
            else:
                tables, _ = self._shape_inputs(shape)
                mask[top:bottom, left:right] = self._sample_mask(tables[:, :1], self._region_grid(box, region))[0, 0]
        return mask

    def _colour_offset(self, camera: torch.Tensor, generated: torch.Tensor,
                       ring: torch.Tensor, ring_weight: torch.Tensor, size: int = CROP_SIZE) -> torch.Tensor:
        """(1, 3, size, size) to add to the generated crop so it matches the camera crop around the mask
        (measured on the 256 crops; size is the side of the crop it is added to)."""
        total = self._smooth(F.avg_pool2d((camera - generated) * ring, CELL))
        offset = total / ring_weight.clamp_min(1e-6)
        offset = F.interpolate(offset, size=(size, size), mode="bilinear",
                               align_corners=False)
        return offset.clamp(-MAX_OFFSET, MAX_OFFSET)

    def _camera_crop(self, patch: torch.Tensor, box: CropBox, region: tuple) -> torch.Tensor:
        """The camera picture under the box at 256x256, as the fixed-mask path has always sampled it."""
        left, top, right, bottom = region
        x = 2 * (box.x0 + self._centres * (box.side / CROP_SIZE) - left) / (right - left) - 1
        y = 2 * (box.y0 + self._centres * (box.side / CROP_SIZE) - top) / (bottom - top) - 1
        gy, gx = torch.meshgrid(y, x, indexing="ij")
        return F.grid_sample(patch, torch.stack([gx, gy], dim=-1)[None], mode="bilinear",
                             padding_mode="border", align_corners=False)

    def _paste_fixed(self, patch, crop, box, region, colour_match, amount, detail=None) -> torch.Tensor:
        if colour_match:
            offset = self._colour_offset(self._camera_crop(patch, box, region), crop,
                                         self._ring, self._ring_weight,
                                         CROP_SIZE if detail is None else detail.shape[-1])
        if detail is not None:
            crop = detail
        if amount > 0:
            crop = self._sharpen(crop, amount)
        if colour_match:
            crop = crop + offset
        u, v = self._crop_coordinates(box, region)
        grid = torch.stack([u, v], dim=-1)[None] * (2 / CROP_SIZE) - 1
        pasted = F.grid_sample(crop, grid, mode="bicubic", padding_mode="border",
                               align_corners=False).clamp(0, 255)
        return patch + _alpha(u, v) * (pasted - patch)

    def _paste_shape(self, patch, crop, box, region, colour_match, amount, shape, detail=None) -> torch.Tensor:
        tables, ring_weight = self._shape_inputs(shape)
        if colour_match:
            camera = F.grid_sample(patch, self._crop_grid(box, region), mode="bilinear",
                                   padding_mode="border", align_corners=False)
            offset = self._colour_offset(camera, crop, tables[:, 1:], ring_weight,
                                         CROP_SIZE if detail is None else detail.shape[-1])
        if detail is not None:
            crop = detail
        if amount > 0:
            crop = self._sharpen(crop, amount)
        if colour_match:
            crop = crop + offset
        grid = self._region_grid(box, region)
        pasted = F.grid_sample(crop, grid, mode="bicubic", padding_mode="border",
                               align_corners=False).clamp(0, 255)
        return patch + self._sample_mask(tables[:, :1], grid) * (pasted - patch)

    @torch.no_grad()
    def blend(self, frame: np.ndarray | torch.Tensor, generated: np.ndarray | torch.Tensor,
              box: CropBox, colour_match: bool = True, shape: MouthShape | None = None,
              sharpen: bool = True, detail: np.ndarray | torch.Tensor | None = None) -> np.ndarray | torch.Tensor:
        """A copy of the frame with the masked mouth taken from the generated crop.

        shape: the mouth mask (MouthShaper); None uses the fixed lower-face outline.
        sharpen: unsharp mask by the enlargement factor (sharpen_amount).
        detail: uint8 BGR (S, S, 3), a larger version of `generated` to paste from (see the module docstring)."""
        if tuple(generated.shape) != (CROP_SIZE, CROP_SIZE, 3):
            raise ValueError(f"generated must be ({CROP_SIZE}, {CROP_SIZE}, 3), "
                             f"got {tuple(generated.shape)}")
        if detail is not None and (len(detail.shape) != 3 or detail.shape[0] != detail.shape[1]
                                   or detail.shape[2] != 3):
            raise ValueError(f"detail must be (S, S, 3), got {tuple(detail.shape)}")
        for name, image in (("frame", frame), ("generated", generated), ("detail", detail)):
            if image is not None and image.dtype not in (np.uint8, torch.uint8):
                raise ValueError(f"{name} must be uint8, got {image.dtype}")
        on_cpu = isinstance(frame, np.ndarray)
        out = frame.copy() if on_cpu else frame.clone()
        region = self.region(box, frame.shape[0], frame.shape[1])
        if region is None:
            return out
        left, top, right, bottom = region

        if on_cpu:
            part = torch.from_numpy(np.ascontiguousarray(frame[top:bottom, left:right])).to(self.device)
        else:
            part = frame[top:bottom, left:right].to(self.device)
        if isinstance(generated, np.ndarray):
            generated = torch.from_numpy(np.ascontiguousarray(generated))
        patch = part.permute(2, 0, 1)[None].float()
        crop = generated.to(self.device).permute(2, 0, 1)[None].float()
        if detail is not None:
            if isinstance(detail, np.ndarray):
                detail = torch.from_numpy(np.ascontiguousarray(detail))
            detail = detail.to(self.device).permute(2, 0, 1)[None].float()
            fit = max(CROP_SIZE, math.ceil(box.side))
            if detail.shape[-1] > fit:  # larger than the box: shrink with antialiasing, not by sampling
                detail = F.interpolate(detail, size=(fit, fit), mode="bilinear", antialias=True,
                                       align_corners=False)
        size = CROP_SIZE if detail is None else detail.shape[-1]
        amount = sharpen_amount(box.side, size) if sharpen else 0.0
        if shape is None:
            mixed = self._paste_fixed(patch, crop, box, region, colour_match, amount, detail)
        else:
            mixed = self._paste_shape(patch, crop, box, region, colour_match, amount, shape, detail)
        result = mixed.round().to(torch.uint8)[0].permute(1, 2, 0)

        if on_cpu:
            out[top:bottom, left:right] = result.cpu().numpy()
        else:
            out[top:bottom, left:right] = result.to(out.device)
        return out


# -- finding the mouth ------------------------------------------------------------

def mouth_corners(landmarks: np.ndarray, box: CropBox) -> tuple[np.ndarray, np.ndarray]:
    """YuNet's two mouth corners (landmark rows 3 and 4) in crop pixels: (image-left, image-right)."""
    scale = CROP_SIZE / box.side
    points = (np.asarray(landmarks, np.float64)[3:5] - [box.x0, box.y0]) * scale
    left, right = sorted(points, key=lambda p: p[0])
    return left, right


def measure_mouth(camera: np.ndarray, generated: np.ndarray, landmarks: np.ndarray,
                  box: CropBox) -> MouthShape:
    """The mouth mask for one frame, before smoothing in time.

    camera: the camera's 256x256 crop (face_track.crop_face), generated: MuseTalk's crop
    made from it, landmarks: YuNet's 5 points in frame pixels, box: the crop's box. The solid
    part covers the camera's lips (BASE_* around its mouth corners) and every place touching
    them where the two crops differ by DIFF_LEVEL or more after a DIFF_BLUR blur (an open
    mouth, teeth, a lip or the jaw elsewhere), DIFF_MARGIN px past it, up to MAX_*."""
    left, right = mouth_corners(landmarks, box)
    centre = (left + right) / 2
    width = max(float(np.linalg.norm(right - left)), 8.0)
    angle = math.atan2(right[1] - left[1], right[0] - left[0])
    side, up, down = BASE_SIDE * width, BASE_UP * width, BASE_DOWN * width

    # The search area, axis-aligned in the crop (the mouth is never far from level).
    reach_side, reach_up, reach_down = (value * width for value in SEARCH)
    x0, x1 = max(0, int(centre[0] - reach_side)), min(CROP_SIZE, int(centre[0] + reach_side) + 1)
    y0, y1 = max(0, int(centre[1] - reach_up)), min(CROP_SIZE, int(centre[1] + reach_down) + 1)
    if x1 - x0 > 4 and y1 - y0 > 4:
        pad = math.ceil(3 * DIFF_BLUR)
        a0, a1 = max(0, x0 - pad), min(CROP_SIZE, x1 + pad)
        b0, b1 = max(0, y0 - pad), min(CROP_SIZE, y1 + pad)
        difference = (cv2.GaussianBlur(camera[b0:b1, a0:a1].astype(np.float32), (0, 0), DIFF_BLUR)
                      - cv2.GaussianBlur(generated[b0:b1, a0:a1].astype(np.float32), (0, 0), DIFF_BLUR))
        difference -= np.median(difference.reshape(-1, 3), axis=0)   # an overall colour shift is not a change
        changed = (np.abs(difference).max(axis=2) >= DIFF_LEVEL)[y0 - b0:y1 - b0, x0 - a0:x1 - a0]
        count, labels = cv2.connectedComponents(changed.astype(np.uint8), connectivity=8)
        if count > 1:
            # Keep the changed blobs that touch the camera's lips; edges elsewhere (the face
            # outline, a hand) are not the mouth.
            du = (_CENTRES[None, x0:x1] - centre[0]).astype(np.float32)
            dv = (_CENTRES[y0:y1, None] - centre[1]).astype(np.float32)
            cos, sin = math.cos(angle), math.sin(angle)
            along, across = du * cos + dv * sin, dv * cos - du * sin
            reach = np.where(across < 0, up, down)
            lips = (np.abs(along) / side) ** SHAPE_POWER + (np.abs(across) / reach) ** SHAPE_POWER <= 1
            keep = np.zeros(count, bool)
            keep[np.unique(labels[lips & changed])] = True
            keep[0] = False
            mouth = keep[labels]
            if mouth.any():
                side = max(side, float(np.abs(along[mouth]).max()) + DIFF_MARGIN)
                up = max(up, float(-across[mouth].min()) + DIFF_MARGIN)
                down = max(down, float(across[mouth].max()) + DIFF_MARGIN)
    return MouthShape(float(centre[0]), float(centre[1]), angle,
                      min(side, MAX_SIDE * width), min(up, MAX_UP * width), min(down, MAX_DOWN * width))


class MouthShaper:
    """The mouth mask frame after frame: measure_mouth, smoothed in time.

    The position, width and angle go through One-Euro filters (YuNet's corners jitter by a
    pixel or two). The reach of the solid part grows at once when the mouth needs more
    (so the camera's own mouth does not show through) and shrinks by at most RELEASE mouth
    widths per frame (so the outline does not flicker). Causal, so it also works live."""

    def __init__(self):
        self._position = [OneEuro(POSITION_CUTOFF, POSITION_BETA) for _ in range(4)]   # x, y, width, angle
        self._reach = None      # (side, up, down) in mouth widths
        self._t = None

    def update(self, t: float, camera: np.ndarray, generated: np.ndarray, landmarks: np.ndarray,
               box: CropBox) -> MouthShape:
        """The shape for the frame at t seconds (times must increase)."""
        raw = measure_mouth(camera, generated, landmarks, box)
        left, right = mouth_corners(landmarks, box)
        raw_width = max(float(np.linalg.norm(right - left)), 8.0)
        cx, cy, width, angle = (f(value, t) for f, value in
                                zip(self._position, (raw.cx, raw.cy, raw_width, raw.angle)))
        reach = np.array([raw.side, raw.up, raw.down]) / raw_width
        if self._reach is not None:
            frames = max(1.0, (t - self._t) * 25)
            reach = np.maximum(reach, self._reach - RELEASE * frames)
        self._reach, self._t = reach, t
        side, up, down = reach * width
        return MouthShape(cx, cy, angle, float(side), float(up), float(down))


# -- the masks a render used, for bench/lipsync_quality.py -----------------------

def masks_path(video: Path) -> Path:
    """Where a render keeps the masks it blended with: <video stem>_masks.json beside it."""
    return video.with_name(f"{video.stem}_masks.json")


def save_masks(path: Path, boxes: list, shapes: list) -> None:
    """One entry per frame: null (not blended, or the fixed outline) or the box and its shape.
    Stored at full precision, so the mask comes out exactly as it was blended."""
    frames = [None if shape is None or box is None else
              {"box": [box.cx, box.cy, box.side], "shape": list(asdict(shape).values())}
              for box, shape in zip(boxes, shapes)]
    path.write_text(json.dumps({"fade": FADE, "power": SHAPE_POWER, "frames": frames}), encoding="utf-8")


def load_masks(path: Path) -> list:
    """The entries of save_masks as (CropBox, MouthShape) or None per frame."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data["fade"], data["power"]) != (FADE, SHAPE_POWER):
        raise ValueError(f"{path} was made with fade={data['fade']} power={data['power']}, "
                         f"sidecar/blend.py now has {FADE} and {SHAPE_POWER}: render again")
    return [None if item is None else (CropBox(*item["box"]), MouthShape.from_list(item["shape"]))
            for item in data["frames"]]
