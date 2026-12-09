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


# ------------------------------------------------------------ Mandarin (T23)

from sidecar import languages  # noqa: E402

ZH_CASES = [
    ("39.99英镑", "三十九点九九英镑"),
    ("2年", "两年"),
    ("100单", "一百单"),
    ("原价59.99英镑", "原价五十九点九九英镑"),
    ("直降20英镑", "直降二十英镑"),
    ("只有420克", "只有四百二十克"),
    ("12档研磨", "十二档研磨"),
    ("磨30次左右", "磨三十次左右"),
    ("充电2小时", "充电两小时"),
    ("2个", "两个"),
    ("6个月", "六个月"),
    ("3分之1", "三分之一"),
    ("第2步", "第二步"),
    ("12年", "十二年"),
    ("2号色", "二号色"),
    ("2.5", "二点五"),
    ("0.5", "零点五"),
    ("10", "十"),
    ("110", "一百一十"),
    ("200", "两百"),
    ("1005", "一千零五"),
    ("10,000", "一万"),
    ("10500", "一万零五百"),
    ("25,000", "两万五千"),
    ("50%", "百分之五十"),
    ("BrewMate只要39.99英镑", "BrewMate只要三十九点九九英镑"),
]


@pytest.mark.parametrize("written, said", ZH_CASES)
def test_spoken_form_zh(written, said):
    assert tts.spoken_form(written, "zh") == said
    assert languages.MANDARIN.spoken_form(written) == said


def test_korean_is_the_default():
    assert tts.spoken_form("2년") == tts.spoken_form("2년", "ko") == "이년"
    assert tts.syllables("2시간") == tts.syllables("2시간", "ko") == 3
    assert languages.get("ko") is languages.KOREAN
    with pytest.raises(ValueError):
        languages.get("ja")


def test_syllables_zh_count_chinese_characters():
    assert tts.syllables("两年保修", "zh") == 4
    # 只要 + 三十九点九九 + 英镑; the Latin name and punctuation are not counted
    assert tts.syllables("BrewMate只要39.99英镑！", "zh") == 10
    assert languages.MANDARIN.sounds("2年，保修。") == "两年保修"


def test_speech_problem_zh():
    text = "今天直播间下单立减二十英镑"  # 13 characters
    assert tts.speech_problem(_tone(3.0), 24000, text, "zh") is None
    assert "characters" in tts.speech_problem(_tone(9.0), 24000, text, "zh")
    assert "characters" in tts.speech_problem(_tone(0.8), 24000, text, "zh")


def test_paths_ko_unchanged_zh_suffixed():
    ko, zh = languages.get("ko").paths, languages.get("zh").paths
    out = audio.OUT_DIR
    assert (ko.script, ko.script_fit, ko.tts, ko.tts_fit) == (
        out / "script_ko.json", out / "script_ko_fit.json", out / "tts_ko", out / "tts_ko_fit")
    assert (ko.dub_voice, ko.dub_mix, ko.dub_placements, ko.dub_preview, ko.lipsync_preview) == (
        out / "dub_voice_ko.wav", out / "dub_mix.wav", out / "dub_placements.json",
        out / "dub_preview.mp4", out / "lipsync_preview.mp4")
    assert (zh.script, zh.script_fit, zh.tts, zh.tts_fit) == (
        out / "script_zh.json", out / "script_zh_fit.json", out / "tts_zh", out / "tts_zh_fit")
    assert (zh.dub_voice, zh.dub_mix, zh.dub_placements, zh.dub_preview, zh.lipsync_preview) == (
        out / "dub_voice_zh.wav", out / "dub_mix_zh.wav", out / "dub_placements_zh.json",
        out / "dub_preview_zh.mp4", out / "lipsync_preview_zh.mp4")
    assert set(vars(ko).values()).isdisjoint(vars(zh).values())


@pytest.mark.parametrize("name", ["script_zh.json", "script_zh_fit.json"])
def test_zh_script_has_no_digits_left(name):
    path = audio.OUT_DIR / name
    if not path.exists():
        pytest.skip(f"out/{name} not generated")
    for line in json.loads(path.read_text(encoding="utf-8")):
        said = tts.spoken_form(line["zh"], "zh")
        assert not re.search("[0-9]", said), f"line {line['line_id']}: {said}"


def test_tts_mode_per_language():
    """Korean keeps instruct mode (T7); Mandarin uses cross-lingual (chosen in T25)."""
    assert languages.KOREAN.tts_mode == "instruct"
    assert languages.MANDARIN.tts_mode == "cross_lingual"
    assert {lang.tts_mode for lang in languages.LANGUAGES.values()} <= set(tts.MODES)
