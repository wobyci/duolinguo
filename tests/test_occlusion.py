"""Covered-mouth detector against the hand labels, and the camera switch.

The labels (tests/occlusion_labels.json) were made by eye before the detector.
The face box comes from FaceTracker, as in tools/render_lipsync_preview.py.
"""

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from sidecar import face_track, occlusion

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "samples" / "host_10min.mp4"
LABELS = Path(__file__).with_name("occlusion_labels.json")
WIDTH, HEIGHT, FPS = 720, 1280, 25
FRAMES = 120 * FPS


def labelled(name: str) -> list[int]:
    ranges = json.loads(LABELS.read_text(encoding="utf-8"))[name]
    return [i for first, last in ranges for i in range(first, last + 1)]


@pytest.fixture(scope="module")
def run():
    """The detector's answer and time for every frame of the first 2 minutes."""
    tracker = face_track.FaceTracker()
    detector = occlusion.OcclusionDetector()
    decoder = subprocess.Popen(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(VIDEO), "-map", "0:v:0",
         "-frames:v", str(FRAMES), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        stdout=subprocess.PIPE)
    flags, seconds = [], []
    try:
        for index in range(FRAMES):
            data = decoder.stdout.read(WIDTH * HEIGHT * 3)
            assert len(data) == WIDTH * HEIGHT * 3, f"the clip ended at frame {index}"
            frame = np.frombuffer(data, np.uint8).reshape(HEIGHT, WIDTH, 3)
            box = tracker.update(frame, index / FPS).box
            assert box is not None, f"no face at frame {index}"
            if index == 0:
                detector.covered(frame, box)    # warm-up, not timed
            started = time.perf_counter()
            flags.append(detector.covered(frame, box))
            seconds.append(time.perf_counter() - started)
    finally:
        decoder.kill()
        decoder.wait()
    return np.array(flags), np.array(seconds)


def test_labels_are_usable():
    covered, clear = set(labelled("covered")), set(labelled("clear"))
    assert len(covered) >= 50 and len(clear) >= 50
    assert not covered & clear
    assert max(covered | clear) < FRAMES
    assert covered & set(range(21 * FPS, 23 * FPS))


def test_covered_frames_are_flagged(run):
    frames = labelled("covered")
    missed = [i for i in frames if not run[0][i]]
    print(f"covered: {len(frames) - len(missed)}/{len(frames)} flagged, missed {missed}")
    assert 1 - len(missed) / len(frames) >= 0.95


def test_clear_frames_are_not_flagged(run):
    frames = labelled("clear")
    wrong = [i for i in frames if run[0][i]]
    print(f"clear: {len(wrong)}/{len(frames)} flagged {wrong}")
    assert len(wrong) / len(frames) <= 0.05


def test_speed(run):
    ms = 1000 * run[1]
    print(f"ms per frame: mean {ms.mean():.2f}, p95 {np.percentile(ms, 95):.2f}, max {ms.max():.2f}")
    assert ms.mean() <= 10


def switch_weights(flags) -> np.ndarray:
    switch = occlusion.CameraSwitch()
    weights = []
    for index, flag in enumerate(flags):
        weights += switch.push(flag)
        assert len(weights) == max(0, index + 1 - occlusion.LOOKAHEAD)
    return np.array(weights + switch.flush())


def test_switch_fades_around_covered_frames():
    flags = np.zeros(40, dtype=bool)
    flags[15:20] = True
    weights = switch_weights(flags)
    assert len(weights) == 40
    assert (weights[15:20] == 0).all()
    assert weights[11:15].tolist() == [1.0, 0.75, 0.5, 0.25]
    assert weights[20:24].tolist() == [0.25, 0.5, 0.75, 1.0]
    assert (weights[:12] == 1).all() and (weights[23:] == 1).all()


def test_switch_does_not_flicker_over_short_gaps():
    flags = np.zeros(60, dtype=bool)
    flags[[10, 10 + occlusion.HOLD_FRAMES + 1, 40, 40 + occlusion.HOLD_FRAMES + 2]] = True
    weights = switch_weights(flags)
    assert (weights[10:11 + occlusion.HOLD_FRAMES + 1] == 0).all()     # a gap of HOLD_FRAMES: held
    assert weights[41:41 + occlusion.HOLD_FRAMES].max() > 0            # one longer: faded back


def test_switch_never_jumps_on_the_real_clip(run):
    weights = switch_weights(run[0])
    assert len(weights) == FRAMES
    assert (weights[run[0]] == 0).all()
    assert np.abs(np.diff(weights)).max() <= 1 / (occlusion.FADE_FRAMES + 1) + 1e-9
