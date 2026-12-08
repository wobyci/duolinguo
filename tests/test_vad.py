"""T3: audio extraction + VAD on the real sample clip."""

import json
import subprocess

import pytest

from sidecar.audio import OUT_DIR, ROOT, segment_video

CLIP = ROOT / "samples" / "host_10min.mp4"
SEGMENTS_JSON = OUT_DIR / "vad_segments.json"


@pytest.fixture(scope="module")
def duration() -> float:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(CLIP)],
        check=True, capture_output=True, text=True,
    )
    return float(probe.stdout.strip())


@pytest.fixture(scope="module")
def segments() -> list[dict]:
    segment_video(CLIP, segments_json=SEGMENTS_JSON)
    return json.loads(SEGMENTS_JSON.read_text(encoding="utf-8"))


def test_enough_segments(segments):
    assert len(segments) >= 20


def test_segments_inside_clip(segments, duration):
    for s in segments:
        assert set(s) == {"start", "end"}
        assert 0 <= s["start"] < s["end"] <= duration


def test_segments_do_not_overlap(segments):
    for previous, current in zip(segments, segments[1:]):
        assert previous["end"] <= current["start"]


def test_speech_share(segments, duration):
    speech = sum(s["end"] - s["start"] for s in segments)
    assert speech >= 0.40 * duration
