"""T28: the picture measures of bench/lipsync_quality.py behave as they should on camera frames.

- The camera picture scored against itself gives exactly 1.0 (sharpness and seam).
- A blurred copy of the camera frames scores lower than the frames themselves.
- A brighter patch pasted with the blend mask raises the seam score, a hard-edged one more so.
- SyncNet scores the camera's own audio as more in sync than the same audio 3 s later.
"""

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sidecar import face_track  # noqa: E402
from sidecar import lipsync_quality as quality  # noqa: E402
from sidecar import syncnet  # noqa: E402
from sidecar.blend import Blender  # noqa: E402

VIDEO = ROOT / "samples" / "host_10min.mp4"
FPS = 25
FIRST, STEP, COUNT = 100, 25, 10        # 10 frames, one a second from 0:04


def decode(first: int, count: int) -> np.ndarray:
    """Frames first..first+count-1 of the sample clip as BGR."""
    width, height = 720, 1280
    out = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(VIDEO), "-map", "0:v:0",
         "-vf", f"select=gte(n\\,{first}),scale=in_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,"
                "format=bgr24",
         "-fps_mode", "passthrough", "-frames:v", str(count), "-f", "rawvideo", "-"],
        check=True, capture_output=True).stdout
    return np.frombuffer(out, np.uint8).reshape(count, height, width, 3)


@pytest.fixture(scope="module")
def camera():
    """(frames, boxes, mouth areas) for COUNT camera frames with a face found in each."""
    if not VIDEO.exists():
        pytest.skip(f"missing {VIDEO}")
    clip = decode(FIRST, (COUNT - 1) * STEP + 1)
    tracker = face_track.FaceTracker()
    frames, boxes, areas = [], [], []
    for index, frame in enumerate(clip):
        result = tracker.update(frame, index / FPS)
        if index % STEP == 0:
            assert result.detected, f"no face in frame {FIRST + index}"
            area = quality.mouth_area(result.face.landmarks, *frame.shape[:2])
            assert area is not None
            frames.append(frame)
            boxes.append(result.box)
            areas.append(area)
    return frames, boxes, areas


@pytest.fixture(scope="module")
def blender():
    return Blender("cuda" if torch.cuda.is_available() else "cpu")


def mask(blender: Blender, frame: np.ndarray, box: face_track.CropBox) -> np.ndarray:
    return blender.alpha(box, *frame.shape[:2]).cpu().numpy()


def test_camera_against_itself_is_one(camera, blender):
    for frame, box, area in zip(*camera):
        assert quality.sharpness(frame, frame, area) == pytest.approx(1.0, abs=1e-12)
        assert quality.seam(frame, frame, mask(blender, frame, box), box.side) == pytest.approx(1.0, abs=1e-12)


def test_blurred_camera_scores_lower(camera):
    scores = []
    for frame, box, area in zip(*camera):
        blurred = cv2.GaussianBlur(frame, (0, 0), 2.0)
        score = quality.sharpness(blurred, frame, area)
        assert score < 0.9, f"blurred copy scored {score:.3f}"
        scores.append(score)
    # a milder blur scores between the two
    mild = [quality.sharpness(cv2.GaussianBlur(f, (0, 0), 0.8), f, a) for f, _, a in zip(*camera)]
    assert np.median(scores) < np.median(mild) < 1.0


def test_seam_sees_a_pasted_edge(camera, blender):
    """The camera picture 25 levels brighter inside the mask: fading with the mask, and with a hard
    edge at the mask's outline (weight 0.5). A blurred inside (no edge, less texture) is below 1.
    The fading patch is judged on the median: where the face darkens towards the inside (a shadow),
    the added brightness cancels part of that change and a single frame can score just under 1."""
    soft_scores, hard_scores = [], []
    for frame, box, _ in zip(*camera):
        alpha = mask(blender, frame, box)
        weight = alpha[..., None]
        brighter = np.clip(frame.astype(np.float32) + 25, 0, 255)
        feathered = (frame + weight * (brighter - frame)).round().astype(np.uint8)
        hard = np.where(weight >= quality.SEAM_LEVEL, brighter, frame).round().astype(np.uint8)
        blurred = cv2.GaussianBlur(frame, (0, 0), 3.0).astype(np.float32)
        softer = (frame + weight * (blurred - frame)).round().astype(np.uint8)
        soft_score = quality.seam(feathered, frame, alpha, box.side)
        hard_score = quality.seam(hard, frame, alpha, box.side)
        assert soft_score < hard_score, (soft_score, hard_score)
        assert quality.seam(softer, frame, alpha, box.side) < 1.0
        soft_scores.append(soft_score)
        hard_scores.append(hard_score)
    assert np.median(soft_scores) > 1.1, soft_scores
    assert np.median(hard_scores) > 1.5, hard_scores


def test_size_bins():
    assert quality.size_bin(317) == "far"
    assert quality.size_bin(400) == "mid"
    assert quality.size_bin(459.9) == "mid"
    assert quality.size_bin(460.1) == "near"


def test_mouth_area_from_corners():
    landmarks = np.array([[0, 0], [0, 0], [0, 0], [300, 700], [400, 700]], float)
    left, top, right, bottom = quality.mouth_area(landmarks, 1280, 720)
    assert (right - left, bottom - top) == (180, 130)
    assert (left + right) / 2 == 350 and (top + bottom) / 2 == 700


@pytest.mark.skipif(not syncnet.WEIGHTS.exists(), reason="run python tools/setup_syncnet.py")
def test_syncnet_prefers_the_real_audio():
    first, count, shift = 250, 250, 3 * FPS     # 10 s from 0:10; audio shifted by 3 s
    clip = decode(first, count)
    tracker = face_track.FaceTracker()
    rows = []
    for index, frame in enumerate(clip):
        faces = tracker.detect(frame)
        face = max(faces, key=lambda f: f.w * f.h)
        rows.append((face.x, face.y, face.w, face.h))
    boxes = syncnet.smooth_boxes(np.array(rows))
    crops = np.stack([syncnet.face_crop(f, b) for f, b in zip(clip, boxes)])
    audio = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(VIDEO), "-map", "0:a:0", "-ss", str(first / FPS),
         "-t", str((count + shift) / FPS + 1), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
        check=True, capture_output=True).stdout
    audio = np.frombuffer(audio, np.float32)
    per_frame = syncnet.SAMPLES_PER_FRAME
    net = syncnet.SyncNet("cuda" if torch.cuda.is_available() else "cpu")
    real = net.score(crops, audio[:count * per_frame])
    late = net.score(crops, audio[shift * per_frame:(shift + count) * per_frame])
    assert real.lse_c > late.lse_c + 1.0, (real, late)
    assert real.lse_d < late.lse_d, (real, late)
    assert abs(real.offset) <= 3, real
