"""T8: time-stretching generated TTS lines keeps duration on target and pitch unchanged.

Needs the wavs from T7 (python bench/tts_bench.py).
"""

import numpy as np
import pytest
import pyworld
import soundfile

from sidecar import audio, stretch

TTS_DIR = audio.OUT_DIR / "tts_ko"


def tts_files() -> list:
    """Three generated lines: the shortest, a middle one and the longest."""
    wavs = sorted(TTS_DIR.glob("*.wav"), key=lambda p: (soundfile.info(p).duration, p.name))
    assert len(wavs) >= 3, f"need generated TTS files in {TTS_DIR}"
    return [wavs[0], wavs[len(wavs) // 2], wavs[-1]]


def median_f0(samples: np.ndarray, sample_rate: int) -> float:
    """Median fundamental frequency of the voiced frames, in Hz."""
    f0, _ = pyworld.harvest(samples.astype(np.float64), sample_rate)
    voiced = f0[f0 > 0]
    assert len(voiced) > 20, "too little voiced speech to measure pitch"
    return float(np.median(voiced))


@pytest.mark.parametrize("factor", [0.85, 1.15])
@pytest.mark.parametrize("index", [0, 1, 2])
def test_duration_and_pitch(tmp_path, index, factor):
    source = tts_files()[index]
    samples, sample_rate = soundfile.read(source, dtype="float32")
    target = factor * len(samples) / sample_rate

    out = tmp_path / "stretched.wav"
    result = stretch.stretch_file(source, out, target)
    stretched, out_rate = soundfile.read(out, dtype="float32")

    assert not result.clamped
    assert out_rate == sample_rate and stretched.ndim == 1
    assert abs(len(stretched) / out_rate - target) <= 0.02 * target
    before, after = median_f0(samples, sample_rate), median_f0(stretched, out_rate)
    print(f"{source.name} x{factor}: {len(stretched) / out_rate:.3f}s (target {target:.3f}s), "
          f"F0 {before:.1f} -> {after:.1f} Hz ({100 * (after / before - 1):+.2f}%)")
    assert abs(after - before) <= 0.03 * before


@pytest.mark.parametrize("factor, limit", [(0.5, stretch.MIN_RATIO), (2.0, stretch.MAX_RATIO)])
def test_out_of_range_is_clamped_and_flagged(factor, limit):
    samples, sample_rate = soundfile.read(tts_files()[1], dtype="float32")
    seconds = len(samples) / sample_rate

    result = stretch.stretch(samples, sample_rate, factor * seconds)

    assert result.clamped
    assert result.ratio == limit
    assert result.seconds == pytest.approx(limit * seconds, rel=0.02)


@pytest.mark.parametrize("factor", [stretch.MIN_RATIO, 1.0, stretch.MAX_RATIO])
def test_limits_and_no_change_are_not_flagged(factor):
    samples, sample_rate = soundfile.read(tts_files()[0], dtype="float32")

    result = stretch.stretch(samples, sample_rate, factor * len(samples) / sample_rate)

    assert not result.clamped
    assert result.seconds == pytest.approx(factor * len(samples) / sample_rate, rel=0.001)
    if factor == 1.0:
        assert np.array_equal(result.samples, samples)


@pytest.mark.parametrize("samples, target", [
    (np.zeros(0), 1.0),
    (np.zeros((100, 2)), 1.0),
    (np.zeros(100), 0.0),
    (np.zeros(100), float("nan")),
])
def test_bad_input_is_rejected(samples, target):
    with pytest.raises(ValueError):
        stretch.stretch(samples, 24000, target)
