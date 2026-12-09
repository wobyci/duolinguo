"""Korean TTS in the broadcaster's cloned voice (CosyVoice 2).

Setup (once):  python tools/setup_cosyvoice.py

The voice comes from a few seconds cut from the reference recording. Synthesis
uses CosyVoice's instruct mode ("read this sentence aloud in Korean"), in which the
language model does not hear that audio. On the 20 hardest script lines, takes
broken per mode were: cross-lingual 15, zero-shot with an English transcript 4,
instruct 2 (instruct measured with the LLM in bfloat16).

CosyVoice's own text frontend is switched off: it treats any non-Chinese text
as English and would read Korean prices as English words. `spoken_form` writes
numbers and Latin-letter names out in Hangul instead.
"""

import logging
import re
import sys
from pathlib import Path

import soundfile
import torch

from sidecar import audio, fast_flow, fast_llm

ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "third_party" / "CosyVoice"
MODEL_DIR = ROOT / "models" / "CosyVoice2-0.5B"
MODEL_REPO = "FunAudioLLM/CosyVoice2-0.5B"
MODEL_REVISION = "eec1ae6c79877dbd9379285cf8789c9e0879293d"

VOICE_REF = ROOT / "samples" / "voice_ref_30s.wav"
PROMPT_WAV = audio.OUT_DIR / "tts_prompt.wav"
# The flow model re-processes the prompt for every line, so a long prompt makes
# every line slower. A few seconds of speech is enough to carry the voice.
MAX_PROMPT_S = 6.0
SPEAKER_ID = "broadcaster"
# "Please read this sentence aloud in Korean", in the form CosyVoice 2 takes
# instructions. Broken single takes over the 70 script lines: this wording 4,
# "用韩语说这句话" 7, "Speak this sentence in Korean." 11.
INSTRUCTION = "请用韩语朗读这句话。<|endofprompt|>"
SEED = 1986

# CosyVoice sometimes produces a broken take: it stops part way and runs on in
# silence, or drawls. Such a take is retried with another seed. Good Korean
# lines are around 4 syllables per second with only short pauses.
MAX_ATTEMPTS = 5
MAX_SILENCE_S = 1.5
SYLLABLES_PER_S = (2.0, 9.0)
TOKENS_PER_S = 25  # CosyVoice speech tokens per second of audio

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
_NUMBER = re.compile(rf"(\d+(?:,\d{{3}})*)(\.\d+)?(\s*{_NATIVE_COUNTER})?")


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


def _read_number(match: re.Match) -> str:
    digits, decimals, counter = match.groups()
    n = int(digits.replace(",", ""))
    if counter and not decimals and 0 < n < 100:
        return f"{_native(n)} {counter.strip()}"
    words = _sino(n)
    if decimals:
        words += " 점 " + "".join(_SINO_DIGITS[int(d)] for d in decimals[1:])
    return words + (counter or "")


def spoken_form(text: str) -> str:
    """The text as it should be said: Latin names and numbers written in Hangul."""
    for written, said in PRONUNCIATIONS.items():
        text = text.replace(written, said)
    return _NUMBER.sub(_read_number, text)


def syllables(text: str) -> int:
    """Number of Hangul syllables spoken for `text`."""
    return sum("가" <= c <= "힣" for c in spoken_form(text))


def speech_problem(speech, sample_rate: int, text: str) -> str | None:
    """Why this take of `text` looks broken, or None if it looks usable.

    Only catches takes that are wrong in length or silence, not wrong words.
    """
    if not torch.isfinite(speech).all():
        return "non-finite samples"
    frame = sample_rate // 50  # 20 ms
    if len(speech) < frame or speech.abs().max() < 0.02:
        return "silent or empty"
    level = speech[: len(speech) // frame * frame].reshape(-1, frame).pow(2).mean(1).sqrt()
    longest = run = 0
    for quiet in (level < 0.02 * level.max()).tolist():
        run = run + 1 if quiet else 0
        longest = max(longest, run)
    if longest * 0.02 > MAX_SILENCE_S:
        return f"{longest * 0.02:.1f}s of silence"
    rate = syllables(text) * sample_rate / len(speech)
    # Very short lines vary too much in rate to judge.
    if syllables(text) >= 8 and not SYLLABLES_PER_S[0] <= rate <= SYLLABLES_PER_S[1]:
        return f"{rate:.1f} syllables per second"
    return None


def make_prompt(reference: Path = VOICE_REF, prompt: Path = PROMPT_WAV) -> Path:
    """Cut the voice prompt from the reference: from the first speech up to the
    last pause that keeps it within MAX_PROMPT_S."""
    wav_16k = audio.extract_wav(reference, audio.OUT_DIR / "voice_ref_16k.wav")
    segments = audio.detect_speech(audio.load_wav(wav_16k), audio.load_vad_model())
    if not segments:
        raise ValueError(f"no speech found in {reference}")
    start = segments[0]["start"]
    end = max((s["end"] for s in segments if s["end"] - start <= MAX_PROMPT_S),
              default=start + MAX_PROMPT_S)
    data, rate = soundfile.read(reference, dtype="float32")
    prompt.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(prompt, data[int(start * rate):int(end * rate)], rate, subtype="PCM_16")
    return prompt


class KoreanTTS:
    """CosyVoice 2 with one cloned voice loaded."""

    def __init__(self, prompt_wav: Path | None = None, fp16: bool = True):
        if not (CODE_DIR / "cosyvoice").is_dir() or not (MODEL_DIR / "llm.pt").exists():
            raise FileNotFoundError("CosyVoice is missing: run python tools/setup_cosyvoice.py")
        for path in (CODE_DIR, CODE_DIR / "third_party" / "Matcha-TTS"):
            if str(path) not in sys.path:
                sys.path.append(str(path))
        from cosyvoice.cli.cosyvoice import CosyVoice2
        from cosyvoice.utils.common import set_all_random_seed

        logging.getLogger().setLevel(logging.WARNING)  # CosyVoice turns on DEBUG
        self._seed = set_all_random_seed
        self.model = CosyVoice2(str(MODEL_DIR), fp16=fp16)
        self.sample_rate = self.model.sample_rate
        self.decoder = None
        if fp16:
            llm = self.model.model.llm
            self.decoder = fast_llm.GraphDecoder(llm)
            llm.inference_wrapper = self.decoder.generate
            cfm = self.model.model.flow.decoder
            cfm.estimator = fast_flow.GraphEstimator(cfm.estimator)
        self.model.add_zero_shot_spk(INSTRUCTION, str(prompt_wav or make_prompt()), SPEAKER_ID)

    def synthesize(self, text: str, seed: int = SEED):
        """Return the speech for `text` as a 1-D float tensor at `sample_rate`.

        Broken takes are retried (see `speech_problem`); `attempts` records how
        many the last call needed. Raises ValueError if none was usable.
        """
        if self.decoder:
            # Stop a runaway take once it is too long to be accepted anyway.
            longest_s = max(syllables(text), 8) / SYLLABLES_PER_S[0]
            self.decoder.token_limit = int(TOKENS_PER_S * (longest_s + 1))
        for attempt in range(MAX_ATTEMPTS):
            self.attempts = attempt + 1
            self._seed(seed + 1000 * attempt)
            chunks = [
                out["tts_speech"]
                for out in self.model.inference_instruct2(
                    spoken_form(text), "", None, zero_shot_spk_id=SPEAKER_ID, text_frontend=False)
            ]
            speech = torch.cat(chunks, dim=1).squeeze(0).float()
            problem = speech_problem(speech, self.sample_rate, text)
            if problem is None:
                return speech
        raise ValueError(f"no usable take in {MAX_ATTEMPTS} attempts: {problem}")
