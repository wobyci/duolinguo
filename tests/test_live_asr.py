"""LiveASR on the CPU with scripted stand-ins for Whisper and Silero VAD (no GPU, no model files).

The test audio carries its own clock: every sample's value is its clip time in seconds, so the stand-ins
know which part of the recording a window or a VAD frame covers.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from sidecar.audio import SAMPLE_RATE
from sidecar.live_asr import CHUNK_S, KEEP_S, MAX_WINDOW_S, LiveASR, StreamingVAD
from sidecar.script_follower import ScriptFollower


def sentence(text: str, start: float, word_s: float = 0.4) -> list[tuple[str, float, float]]:
    return [(w, start + i * word_s, start + (i + 1) * word_s) for i, w in enumerate(text.split())]


WORDS = sentence("hello there my friend", 1.0) + sentence("this is a test line", 4.0)
SPEECH = [(1.0, 2.6), (4.0, 6.0)]
SCRIPT = {1: "Hello there, my friend.", 2: "This is a test line."}


class ScheduledVADModel:
    """Silero stand-in: speech wherever the schedule says."""

    def __init__(self, speech):
        self.speech = speech

    def reset_states(self):
        pass

    def __call__(self, frame, sample_rate):
        t = float(frame[len(frame) // 2])
        return 1.0 if any(a <= t < b for a, b in self.speech) else 0.0


class ScriptedWhisper:
    """Whisper stand-in: hears every scheduled word that lies wholly inside the window.

    extra: more (text, start, end) words it "hears" (noise, hallucinations); mishear: {word: n}, the
    first n times a word is heard it comes out wrong; stretch: the first word of a window starts at
    the window start, as Whisper often does over a quiet lead-in.
    """

    def __init__(self, words, extra=(), mishear=None, stretch=False):
        self.words = sorted(list(words) + list(extra), key=lambda w: w[1])
        self.mishear = dict(mishear or {})
        self.stretch = stretch
        self.windows = []

    def transcribe(self, audio, **options):
        assert options["temperature"] == 0.0 and options["word_timestamps"]
        start = float(audio[0])
        end = start + len(audio) / SAMPLE_RATE
        self.windows.append((start, end))
        heard = []
        for text, a, b in self.words:
            if a >= start - 1e-4 and b <= end + 1e-4:
                if self.mishear.get(text, 0) > 0:
                    self.mishear[text] -= 1
                    text += "s"
                if self.stretch and not heard:
                    a = start
                heard.append(SimpleNamespace(word=" " + text, start=a - start, end=b - start, probability=0.9))
        return iter([SimpleNamespace(words=heard)]), None


def make(whisper, speech=SPEECH, script=SCRIPT) -> LiveASR:
    return LiveASR(whisper, ScriptFollower(script), vad=StreamingVAD(ScheduledVADModel(speech)))


def run(asr: LiveASR, seconds: float) -> list[dict]:
    audio = (np.arange(round(seconds * SAMPLE_RATE)) / SAMPLE_RATE).astype(np.float32)
    chunk = round(CHUNK_S * SAMPLE_RATE)
    results = []
    for i in range(0, len(audio), chunk):
        asr.add_audio(audio[i:i + chunk])
        results += asr.step()
    return results + asr.flush()


def heard_at(end: float) -> float:
    """Clip time of the first pass that has the whole word: the end of the chunk holding its end."""
    return math.ceil(end / CHUNK_S - 1e-6) * CHUNK_S


def test_word_is_final_when_two_passes_agree():
    asr = make(ScriptedWhisper(WORDS))
    results = run(asr, 8.0)
    assert [w["word"] for w in asr.final] == [w[0] for w in WORDS]
    for word, (_, _, end) in zip(asr.final, WORDS):
        assert word["final_at"] == pytest.approx(heard_at(end) + CHUNK_S)
    assert [r["line_id"] for r in results if r["line_id"] is not None] == [1, 2]


def test_word_waits_while_passes_disagree():
    asr = make(ScriptedWhisper(WORDS, mishear={"friend": 1}))
    run(asr, 8.0)
    friend = next(w for w in asr.final if w["word"] == "friend")
    assert friend["final_at"] == pytest.approx(heard_at(2.6) + 2 * CHUNK_S)
    assert "friends" not in [w["word"] for w in asr.final]


def test_noise_words_dropped_real_word_in_pause_kept():
    squeezed = [("thanks", 6.10, 6.12), ("for", 6.12, 6.14), ("watching", 6.14, 6.16)]
    asr = make(ScriptedWhisper(WORDS, extra=squeezed))
    run(asr, 8.0)
    assert [w["word"] for w in asr.final] == [w[0] for w in WORDS]
    assert asr.dropped > 0

    asr = make(ScriptedWhisper(WORDS, extra=[("grinding", 6.05, 6.45)]))
    run(asr, 8.0)
    assert [w["word"] for w in asr.final][-2:] == ["line", "grinding"]


def test_first_word_starts_where_speech_starts():
    asr = make(ScriptedWhisper(WORDS, stretch=True))
    run(asr, 8.0)
    starts = {w["word"]: w["start"] for w in asr.final}
    assert starts["hello"] == pytest.approx(1.0, abs=0.04)
    assert starts["this"] == pytest.approx(4.0, abs=0.04)


def test_silence_skips_passes_and_keeps_window_short():
    whisper = ScriptedWhisper(WORDS)
    asr = make(whisper)
    run(asr, 20.0)
    assert asr.skipped >= 20  # 14 s of silence after the last word
    late = [end - start for start, end in whisper.windows if start > 7.0]
    assert all(length <= KEEP_S + CHUNK_S + 1e-3 for length in late)


def test_continuous_speech_window_bounded_no_word_lost():
    words = sentence(" ".join(f"word{i}" for i in range(80)), 0.5)  # 32 s, no pause
    whisper = ScriptedWhisper(words)
    asr = make(whisper, speech=[(0.5, 32.5)], script={1: "something else entirely"})
    run(asr, 34.0)
    assert max(end - start for start, end in whisper.windows) <= MAX_WINDOW_S + CHUNK_S + 1e-3
    assert [w["word"] for w in asr.final] == [w[0] for w in words]
    assert asr.forced == 0


def test_window_cut_in_a_pause():
    # Speech with a 0.4 s pause every 3 words: when the window is too long it is cut inside a pause.
    words, speech, t = [], [], 0.5
    for i in range(30):
        group = sentence(f"a{i} b{i} c{i}", t)
        words += group
        speech.append((t, group[-1][2]))
        t = group[-1][2] + 0.4
    whisper = ScriptedWhisper(words)
    asr = make(whisper, speech=speech, script={1: "something else entirely"})
    run(asr, t + 2.0)
    assert [w["word"] for w in asr.final] == [w[0] for w in words]
    cuts = sorted({start for start, _ in whisper.windows})
    in_pause = [c for c in cuts if not any(a < c < b for a, b in speech)]
    assert len(in_pause) == len(cuts)
