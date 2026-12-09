"""Target languages of the dub: their file names and the text side of TTS.

Korean (`ko`) is the default and keeps every file name it had before there was a
choice of language. Mandarin (`zh`, Simplified characters) puts `_zh` in each name.

What differs per language, behind one interface (`Language`):
  - `field`         the key holding the translation in script_<lang>.json ("ko", "zh")
  - `instruction`   what CosyVoice 2's instruct mode is told ("read this aloud in ...")
  - `spoken_form`   the text as it should be said: numbers (and for Korean, Latin
                    names) written out, because CosyVoice's own text frontend is off
  - `syllables`     spoken units: Hangul syllables for Korean, Chinese characters for Mandarin
  - `units_per_s`   the speaking rates a good take falls between
  - `tts_mode`      CosyVoice 2 mode: "instruct" (Korean) or "cross_lingual" (Mandarin)
  - `whisper`       the language code faster-whisper is given when checking the audio

No torch here, so the render tools can use the paths without loading a model.
"""

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "out"
DEFAULT = "ko"


@dataclass(frozen=True)
class Paths:
    """Every file of the dub pipeline that depends on the language."""

    script: Path            # translation draft: [{line_id, en, <lang>, needs_review}]
    script_fit: Path        # reworded to fit the English timing
    tts: Path               # one <line_id>.wav per line of `script`
    tts_fit: Path           # one <line_id>.wav per line of `script_fit`, plus manifest.json
    dub_voice: Path         # the dubbed voice alone, on the clip's timeline
    dub_mix: Path           # dub over the ducked original
    dub_placements: Path    # where each line went
    dub_preview: Path       # full clip, voice only
    lipsync_preview: Path   # first 2 minutes with lip sync
    lipsync_hands: Path     # camera / preview sheet around the hand at 0:22
    tts_check: Path         # tools/check_tts.py report for `tts`
    tts_check_fit: Path     # the same for `tts_fit`


def _paths(code: str) -> Paths:
    if code == "ko":    # the names from before the language setting, unchanged
        return Paths(
            script=OUT_DIR / "script_ko.json",
            script_fit=OUT_DIR / "script_ko_fit.json",
            tts=OUT_DIR / "tts_ko",
            tts_fit=OUT_DIR / "tts_ko_fit",
            dub_voice=OUT_DIR / "dub_voice_ko.wav",
            dub_mix=OUT_DIR / "dub_mix.wav",
            dub_placements=OUT_DIR / "dub_placements.json",
            dub_preview=OUT_DIR / "dub_preview.mp4",
            lipsync_preview=OUT_DIR / "lipsync_preview.mp4",
            lipsync_hands=OUT_DIR / "lipsync_hands_t20.jpg",
            tts_check=OUT_DIR / "tts_check.json",
            tts_check_fit=OUT_DIR / "tts_check_fit.json",
        )
    return Paths(
        script=OUT_DIR / f"script_{code}.json",
        script_fit=OUT_DIR / f"script_{code}_fit.json",
        tts=OUT_DIR / f"tts_{code}",
        tts_fit=OUT_DIR / f"tts_{code}_fit",
        dub_voice=OUT_DIR / f"dub_voice_{code}.wav",
        dub_mix=OUT_DIR / f"dub_mix_{code}.wav",
        dub_placements=OUT_DIR / f"dub_placements_{code}.json",
        dub_preview=OUT_DIR / f"dub_preview_{code}.mp4",
        lipsync_preview=OUT_DIR / f"lipsync_preview_{code}.mp4",
        lipsync_hands=OUT_DIR / f"lipsync_hands_{code}.jpg",
        tts_check=OUT_DIR / f"tts_check_{code}.json",
        tts_check_fit=OUT_DIR / f"tts_check_{code}_fit.json",
    )


class Language:
    """The text side of one target language. Subclasses fill in the details."""

    code = ""
    name = ""               # in English, as printed by the tools
    whisper = ""            # faster-whisper language code
    instruction = ""        # CosyVoice 2 instruct text, ending in <|endofprompt|>
    unit = "syllables"      # what `syllables` counts, as printed
    units_per_s = (2.0, 9.0)
    tts_mode = "instruct"   # CosyVoice 2 mode: "instruct" or "cross_lingual"

    @property
    def field(self) -> str:
        return self.code

    @property
    def dub_key(self) -> str:
        """Prefix of the start/end keys in dub_placements (korean_start, mandarin_start)."""
        return self.name.lower()

    @property
    def paths(self) -> Paths:
        return _paths(self.code)

    @property
    def fit_tool(self) -> str:
        return f"tools/make_script_{self.code}_fit.py"

    def spoken_form(self, text: str) -> str:
        raise NotImplementedError

    def is_spoken(self, char: str) -> bool:
        """True for a character that is one spoken unit (syllable)."""
        raise NotImplementedError

    def syllables(self, text: str) -> int:
        """Spoken units in `text` once numbers are written out."""
        return sum(self.is_spoken(c) for c in self.spoken_form(text))

    def sounds(self, text: str) -> str:
        """Only the spoken units, so spacing and punctuation do not count in a comparison."""
        return "".join(c for c in self.spoken_form(text) if self.is_spoken(c))

    def __repr__(self) -> str:
        return f"<{self.name} ({self.code})>"


# ---------------------------------------------------------------- Korean

# How to say the Latin-letter words in the script. Part of the broadcast's
# product data: a new product name needs an entry here.
PRONUNCIATIONS = {
    "BrewMate": "브루메이트",
    "USB-C": "유에스비 씨",
}

_SINO_DIGITS = "영일이삼사오육칠팔구"
_NATIVE_UNITS = ["", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉"]
_NATIVE_TENS = ["", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔"]
# Counters that take native Korean numbers (두 시간). Others take Sino-Korean (이 년).
_NATIVE_COUNTER = r"(?:시간|번|개(?!월)|잔|병|명|살)"
_KO_NUMBER = re.compile(rf"(\d+(?:,\d{{3}})*)(\.\d+)?(\s*{_NATIVE_COUNTER})?")


def _sino(n: int) -> str:
    """Sino-Korean reading of 0 <= n < 10^12."""
    if n == 0:
        return _SINO_DIGITS[0]
    groups = []
    for big in ("", "만", "억"):
        n, group = divmod(n, 10_000)
        if group:
            words = ""
            for value, unit in ((1000, "천"), (100, "백"), (10, "십"), (1, "")):
                digit = group // value % 10
                if digit:
                    words += ("" if digit == 1 and unit else _SINO_DIGITS[digit]) + unit
            if group == 1 and big == "만":
                words = ""  # 10000 is 만, not 일만
            groups.append(words + big)
    return "".join(reversed(groups))


def _native(n: int) -> str:
    """Native Korean reading of 1 <= n <= 99 as used before a counter."""
    if n == 20:
        return "스무"
    return _NATIVE_TENS[n // 10] + _NATIVE_UNITS[n % 10]


def _read_korean_number(match: re.Match) -> str:
    digits, decimals, counter = match.groups()
    n = int(digits.replace(",", ""))
    if counter and not decimals and 0 < n < 100:
        return f"{_native(n)} {counter.strip()}"
    words = _sino(n)
    if decimals:
        words += " 점 " + "".join(_SINO_DIGITS[int(d)] for d in decimals[1:])
    return words + (counter or "")


class Korean(Language):
    code = "ko"
    name = "Korean"
    whisper = "ko"
    # "Please read this sentence aloud in Korean", in the form CosyVoice 2 takes
    # instructions. Broken single takes over the 70 script lines: this wording 4,
    # "用韩语说这句话" 7, "Speak this sentence in Korean." 11.
    instruction = "请用韩语朗读这句话。<|endofprompt|>"
    unit = "syllables"
    # Good Korean lines are around 4 syllables per second with only short pauses.
    units_per_s = (2.0, 9.0)

    def spoken_form(self, text: str) -> str:
        """Latin names and numbers written in Hangul."""
        for written, said in PRONUNCIATIONS.items():
            text = text.replace(written, said)
        return _KO_NUMBER.sub(_read_korean_number, text)

    def is_spoken(self, char: str) -> bool:
        return "가" <= char <= "힣"


# ---------------------------------------------------------------- Mandarin

_ZH_DIGITS = "零一二三四五六七八九"
_ZH_BIG = ("", "万", "亿")
# Measure words after which a lone 2 is read 两 (两年, 两个, 两杯), not 二.
# Words not listed (号, 月, 楼, 代, 点 ...) keep 二, as do 第2, 12 and 2.5.
_ZH_MEASURE = ("小时", "分钟", "公斤", "英镑", "个", "年", "次", "杯", "天", "周", "档", "单", "台",
               "位", "种", "件", "包", "秒", "款", "份", "颗", "克", "瓶", "张", "把", "块", "人",
               "遍", "倍", "盒", "袋", "步", "岁", "根", "条", "只", "样", "下")
_ZH_NUMBER = re.compile(r"(\d+(?:,\d{3})*)(\.\d+)?\s*([%％])?")


def _zh_group(n: int) -> str:
    """Reading of 0 < n < 10000, zeros inside spoken once (一千零五)."""
    words, zero = "", False
    for value, unit in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
        digit = n // value % 10
        if digit:
            if zero:
                words += "零"
                zero = False
            words += _ZH_DIGITS[digit] + unit
        elif words:
            zero = True
    return words


def _zh_int(n: int) -> str:
    """Mandarin reading of 0 <= n < 10^12 (10 -> 十, 25000 -> 两万五千, 1005 -> 一千零五)."""
    if n == 0:
        return _ZH_DIGITS[0]
    groups = []
    while n:
        n, group = divmod(n, 10_000)
        groups.append(group)
    words, gap = "", False
    for big in reversed(range(len(groups))):
        group = groups[big]
        if not group:
            gap = gap or bool(words)
            continue
        if words and (gap or group < 1000):
            words += "零"
        words += _zh_group(group) + _ZH_BIG[big]
        gap = False
    if words.startswith("一十"):
        words = words[1:]                       # 十, 十二, 十万
    if words.startswith("二") and words[1:2] in ("百", "千", "万", "亿"):
        words = "两" + words[1:]                # 两百, 两千, 两万
    return words


def _read_mandarin_number(match: re.Match) -> str:
    digits, decimals, percent = match.groups()
    n = int(digits.replace(",", ""))
    if (n == 2 and not decimals and not percent
            and match.string.startswith(_ZH_MEASURE, match.end())
            and not match.string[:match.start()].endswith("第")):
        words = "两"
    else:
        words = _zh_int(n)
        if decimals:
            words += "点" + "".join(_ZH_DIGITS[int(d)] for d in decimals[1:])
    if percent:
        return "百分之" + words
    return words


class Mandarin(Language):
    code = "zh"
    name = "Mandarin"
    whisper = "zh"
    # "Please read this sentence aloud in Mandarin", worded like the Korean one.
    # Only used in instruct mode, which Mandarin does not use by default (below).
    instruction = "请用普通话朗读这句话。<|endofprompt|>"
    unit = "characters"
    # Mandarin is read at about 4-6 characters per second; live selling runs faster.
    # T25 takes (punctuation pauses included) ran 3-5 characters per second.
    units_per_s = (2.0, 9.0)
    # T25, 10 hardest lines x 2 seeds per mode (tools/try_tts_modes.py, laptop-5090):
    # no broken first take in either mode; Whisper character error mean 0.011
    # (cross-lingual) vs 0.021 (instruct); median 3.66 vs 4.58 characters per second.
    # Mandarin comes out shorter than the English lines, so the slower mode fits better.
    tts_mode = "cross_lingual"

    def spoken_form(self, text: str) -> str:
        """Numbers and prices read in Chinese (39.99英镑 -> 三十九点九九英镑, 2年 -> 两年).

        Latin names (BrewMate, USB-C) stay as written: CosyVoice 2 reads English
        inside Mandarin text.
        """
        return _ZH_NUMBER.sub(_read_mandarin_number, text)

    def is_spoken(self, char: str) -> bool:
        return "一" <= char <= "鿿"


LANGUAGES = {"ko": Korean(), "zh": Mandarin()}
KOREAN = LANGUAGES["ko"]
MANDARIN = LANGUAGES["zh"]


def get(lang: "str | Language") -> Language:
    if isinstance(lang, Language):
        return lang
    try:
        return LANGUAGES[lang]
    except KeyError:
        raise ValueError(f"unknown language {lang!r}; choose from {sorted(LANGUAGES)}") from None


def add_argument(parser: argparse.ArgumentParser) -> None:
    """--lang ko|zh, default ko."""
    parser.add_argument("--lang", choices=sorted(LANGUAGES), default=DEFAULT,
                        help=f"target language (default {DEFAULT}): "
                             + ", ".join(f"{c} = {l.name}" for c, l in LANGUAGES.items()))


def stale_fit_audio(lang: "str | Language", audio_dir: Path) -> list[int] | None:
    """For the fitted audio directory of `lang`: lines whose wav is missing or was
    made from other wording than script_<lang>_fit.json now has.

    Uses the manifest the fit tool keeps beside the wavs (tts_<lang>_fit/manifest.json,
    {"audio": {line_id: text}}). Returns [] for any other directory, and None when
    the fitted script does not exist yet.
    """
    lang = get(lang)
    paths = lang.paths
    if audio_dir.resolve() != paths.tts_fit.resolve():
        return []
    if not paths.script_fit.exists():
        return None
    manifest = paths.tts_fit / "manifest.json"
    done = json.loads(manifest.read_text(encoding="utf-8")).get("audio", {}) if manifest.exists() else {}
    entries = json.loads(paths.script_fit.read_text(encoding="utf-8"))
    return [e["line_id"] for e in entries
            if done.get(str(e["line_id"])) != e[lang.field] or not (audio_dir / f"{e['line_id']}.wav").exists()]
