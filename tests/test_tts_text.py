"""Text normalisation and broken-take detection around the TTS model."""

import json
import re

import pytest
import torch

from sidecar import audio, tts

CASES = [
    ("무게는 겨우 420그램", "무게는 겨우 사백이십그램"),
    ("12단계", "십이단계"),
    ("30번 정도", "서른 번 정도"),
    ("약 2시간", "약 두 시간"),
    ("20개", "스무 개"),
    ("6개월", "육개월"),
    ("59.99파운드", "오십구 점 구구파운드"),
    ("3분의 1이", "삼분의 일이"),
    ("선착순 100분께는", "선착순 백분께는"),
    ("10,000원", "만원"),
    ("25,000원", "이만오천원"),
    ("바로 BrewMate예요", "바로 브루메이트예요"),
    ("USB-C 케이블", "유에스비 씨 케이블"),
]


@pytest.mark.parametrize("written, said", CASES)
def test_spoken_form(written, said):
    assert tts.spoken_form(written) == said


def test_script_has_no_digits_or_latin_left():
    path = audio.OUT_DIR / "script_ko.json"
    if not path.exists():
        pytest.skip("out/script_ko.json not generated")
    for line in json.loads(path.read_text(encoding="utf-8")):
        said = tts.spoken_form(line["ko"])
        assert not re.search("[0-9A-Za-z]", said), f"line {line['line_id']}: {said}"


def _tone(seconds: float) -> torch.Tensor:
    return 0.5 * torch.sin(torch.arange(int(seconds * 24000)) * 0.06)


def test_speech_problem():
    text = "가방에 쏙 들어갈 만큼 작은데요"  # 13 syllables
    assert tts.speech_problem(_tone(3.0), 24000, text) is None
    assert "silence" in tts.speech_problem(
        torch.cat([_tone(1.5), torch.zeros(48000), _tone(1.5)]), 24000, text)
    assert "syllables" in tts.speech_problem(_tone(9.0), 24000, text)
    assert "syllables" in tts.speech_problem(_tone(0.8), 24000, text)
    assert tts.speech_problem(torch.zeros(48000), 24000, text) == "silent or empty"
