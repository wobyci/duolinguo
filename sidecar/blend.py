"""Paste a generated mouth back into the full frame, on the GPU.

Only a soft-edged patch of the lower face is taken from the generated crop. The
mask is defined in crop coordinates (the 256x256 framing of face_track) and
sampled at frame resolution, so it follows the face box at any size. It is
exactly zero outside its outline: those pixels keep their camera values.

Colour match: the generated crop is compared with the camera picture in a ring
around the mask, where both show the same thing. The difference, smoothed into a
slowly varying offset, is added to the generated pixels before blending.

    blender = Blender()
    out = blender.blend(frame_bgr, generated_crop, box)   # same type as frame_bgr

frame_bgr is uint8 BGR (H, W, 3), a numpy array or a torch tensor, and is not
modified. With a numpy frame only the part under the box goes to the GPU and
back. generated_crop is uint8 BGR (256, 256, 3), as MuseTalk.generate returns it.

There is no occlusion handling: a hand in front of the mouth is painted over.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

from sidecar.face_track import CROP_SIZE, CropBox

# The mask, in pixels of the 256x256 crop. The nose tip is near y=145, the mouth
# near y=190 and the chin near y=246.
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


def _radius(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """How far crop points are from the mask centre; 1 is the outline."""
    x = ((u - CENTRE_X) / RADIUS_X).abs()
    y = ((v - CENTRE_Y) / RADIUS_Y).abs()
    return (x ** POWER + y ** POWER) ** (1 / POWER)


def _alpha(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Mask weight at crop points: 1 in the middle, 0 from the outline outwards."""
    t = ((1 - _radius(u, v)) / (1 - SOLID)).clamp(0, 1)
    return t * t * (3 - 2 * t)  # smoothstep: no kink where the fade starts or ends


class Blender:
    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device)
        centres = torch.arange(CROP_SIZE, device=self.device, dtype=torch.float32) + 0.5
        self._centres = centres
        v, u = torch.meshgrid(centres, centres, indexing="ij")
        radius = _radius(u, v)
        self._ring = ((radius >= RING[0]) & (radius <= RING[1])).float()[None, None]
        reach = math.ceil(3 * SIGMA)
        x = torch.arange(-reach, reach + 1, device=self.device, dtype=torch.float32)
        kernel = torch.exp(-x ** 2 / (2 * SIGMA ** 2))
        self._kernel = kernel / kernel.sum()
        self._ring_weight = self._smooth(F.avg_pool2d(self._ring, CELL))

    def _smooth(self, cells: torch.Tensor) -> torch.Tensor:
        """Separable Gaussian over (1, C, h, w), treating outside as empty."""
        channels, reach = cells.shape[1], len(self._kernel) // 2
        across = self._kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
        cells = F.conv2d(cells, across, padding=(0, reach), groups=channels)
        return F.conv2d(cells, across.transpose(2, 3), padding=(reach, 0), groups=channels)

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

    def alpha(self, box: CropBox, height: int, width: int) -> torch.Tensor:
        """The mask for a whole frame, (height, width) in 0..1."""
        mask = torch.zeros(height, width, device=self.device)
        region = self.region(box, height, width)
        if region is not None:
            left, top, right, bottom = region
            mask[top:bottom, left:right] = _alpha(*self._crop_coordinates(box, region))
        return mask

    def _colour_offset(self, patch: torch.Tensor, generated: torch.Tensor,
                       box: CropBox, region: tuple) -> torch.Tensor:
        """(1, 3, 256, 256) to add to the generated crop so it matches the patch around the mask."""
        left, top, right, bottom = region
        x = 2 * (box.x0 + self._centres * (box.side / CROP_SIZE) - left) / (right - left) - 1
        y = 2 * (box.y0 + self._centres * (box.side / CROP_SIZE) - top) / (bottom - top) - 1
        gy, gx = torch.meshgrid(y, x, indexing="ij")
        camera = F.grid_sample(patch, torch.stack([gx, gy], dim=-1)[None], mode="bilinear",
                               padding_mode="border", align_corners=False)
        total = self._smooth(F.avg_pool2d((camera - generated) * self._ring, CELL))
        offset = total / self._ring_weight.clamp_min(1e-6)
        offset = F.interpolate(offset, size=(CROP_SIZE, CROP_SIZE), mode="bilinear",
                               align_corners=False)
        return offset.clamp(-MAX_OFFSET, MAX_OFFSET)

    @torch.no_grad()
    def blend(self, frame: np.ndarray | torch.Tensor, generated: np.ndarray | torch.Tensor,
              box: CropBox, colour_match: bool = True) -> np.ndarray | torch.Tensor:
        """A copy of the frame with the masked lower face taken from the generated crop."""
        if tuple(generated.shape) != (CROP_SIZE, CROP_SIZE, 3):
            raise ValueError(f"generated must be ({CROP_SIZE}, {CROP_SIZE}, 3), "
                             f"got {tuple(generated.shape)}")
        for name, image in (("frame", frame), ("generated", generated)):
            if image.dtype not in (np.uint8, torch.uint8):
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
        if colour_match:
            crop = crop + self._colour_offset(patch, crop, box, region)

        u, v = self._crop_coordinates(box, region)
        grid = torch.stack([u, v], dim=-1)[None] * (2 / CROP_SIZE) - 1
        pasted = F.grid_sample(crop, grid, mode="bicubic", padding_mode="border",
                               align_corners=False).clamp(0, 255)
        mixed = patch + _alpha(u, v) * (pasted - patch)
        result = mixed.round().to(torch.uint8)[0].permute(1, 2, 0)

        if on_cpu:
            out[top:bottom, left:right] = result.cpu().numpy()
        else:
            out[top:bottom, left:right] = result.to(out.device)
        return out
