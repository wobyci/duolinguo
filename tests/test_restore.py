"""T30: the mouth-detail candidates (sidecar/restore.py MouthSR, Blender.blend(detail=...), MuseTalk at other sizes).

- MouthSR returns a 1024 px crop: the rows above the mouth band are the plain bicubic enlargement, the band is
  Real-ESRGAN's, and shrunk back to 256 the band is close to the input (it adds detail, it does not change the picture);
  the CUDA graph gives the same result as running the network directly, also for a smaller (padded) batch.
- Blender.blend with a detail crop changes nothing outside the mouth mask, and a detail crop that is only an
  enlargement of the 256 crop gives nearly the same frame as the 256 crop itself.
- The VRAM estimate (and so every batch size) at 256 is unchanged; a larger crop costs more per frame.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sidecar import lipsync, restore  # noqa: E402
from sidecar.blend import Blender, MouthShape  # noqa: E402
from sidecar.face_track import CROP_SIZE, CropBox  # noqa: E402

needs_sr = pytest.mark.skipif(not (torch.cuda.is_available() and restore.WEIGHTS.exists()),
                              reason="needs CUDA and python tools/setup_restore.py")


def face_like_crops(count: int) -> np.ndarray:
    """Smooth crops with some edges (a dark 'mouth' band on skin tones), different per crop."""
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:CROP_SIZE, 0:CROP_SIZE].astype(np.float32)
    crops = []
    for i in range(count):
        base = np.array([120, 140, 190], np.float32) + rng.normal(0, 10, 3)
        image = base + 20 * np.sin(x / (17 + i))[..., None] + 10 * np.cos(y / 23)[..., None]
        mouth = (np.abs(y - 190 - i) < 8) & (np.abs(x - 128) < 50)
        image[mouth] = (60, 50, 110)
        crops.append(np.clip(image, 0, 255).astype(np.uint8))
    return np.stack(crops)


@needs_sr
def test_mouth_sr_band_and_rest():
    sr = restore.MouthSR()
    crops = torch.from_numpy(face_like_crops(3)).cuda()
    detail = sr(crops)
    assert detail.shape == (3, 1024, 1024, 3) and detail.dtype == torch.uint8
    top = restore.SR_TOP * restore.SCALE
    rgb = crops.flip(-1).permute(0, 3, 1, 2).half() / 255
    bicubic = F.interpolate(rgb, scale_factor=restore.SCALE, mode="bicubic", align_corners=False)
    bicubic = (bicubic.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).flip(-1)
    assert torch.equal(detail[:, :top], bicubic[:, :top])
    back = F.interpolate(detail[:, top:].permute(0, 3, 1, 2).float(), scale_factor=1 / restore.SCALE,
                         mode="area")
    source = crops[:, restore.SR_TOP:].permute(0, 3, 1, 2).float()
    assert (back - source).abs().mean() < 4.0


@needs_sr
def test_mouth_sr_graph_matches_eager():
    sr = restore.MouthSR()
    crops = torch.from_numpy(face_like_crops(4)).cuda()
    eager = sr(crops[:3])
    sr.optimise(4)
    graphed = sr(crops[:3])     # padded to the graph's batch of 4
    assert graphed.shape == eager.shape
    assert (graphed.int() - eager.int()).abs().max() <= 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_blend_with_detail():
    rng = np.random.default_rng(1)
    frame = rng.integers(0, 256, (1280, 720, 3), dtype=np.uint8)
    box = CropBox(360.0, 700.0, 480.0)
    generated = face_like_crops(1)[0]
    shape = MouthShape(128.0, 185.0, 0.0, 40.0, 14.0, 30.0)
    blender = Blender("cuda")
    plain = blender.blend(frame, generated, box, shape=shape, colour_match=False, sharpen=False)
    big = np.repeat(np.repeat(generated, 4, axis=0), 4, axis=1)     # an enlargement of the same crop
    with_detail = blender.blend(frame, generated, box, shape=shape, colour_match=False, sharpen=False, detail=big)
    changed = (plain != frame).any(axis=2) | (with_detail != frame).any(axis=2)
    # outside the mask (where neither paste changed anything) the frame is untouched by both
    assert np.array_equal(with_detail[~changed], frame[~changed])
    # the two pastes differ only by resampling: nearly the same inside
    inside = np.abs(with_detail.astype(int) - plain.astype(int))[changed]
    assert inside.mean() < 6.0
    with pytest.raises(ValueError):
        blender.blend(frame, generated, box, shape=shape, detail=big[:, :1000])


def test_vram_estimate_by_size():
    for vae in ("full", "tiny"):
        for batch in (1, 8, 16):
            base, per_frame = lipsync.VRAM_MIB[vae]
            assert lipsync.vram_estimate_mib(batch, vae) == base + per_frame * batch
            assert lipsync.vram_estimate_mib(batch, vae, 384) > lipsync.vram_estimate_mib(batch, vae)
    assert lipsync.render_batch_size(6144) == 8 and lipsync.render_batch_size(20480) == 16
    assert lipsync.render_batch_size(6144, "full", 384) < 8
    assert lipsync.render_batch_size(20480, "full", 384) == 16


@pytest.mark.skipif(not (lipsync.MUSETALK_DIR / "musetalkV15" / "unet.pth").exists(), reason="needs MuseTalk weights")
def test_musetalk_size_must_be_multiple_of_64():
    with pytest.raises(ValueError):
        lipsync.MuseTalk(size=300)
