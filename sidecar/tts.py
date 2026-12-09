"""TTS in the broadcaster's cloned voice (CosyVoice 2), Korean or Mandarin.

Setup (once):  python tools/setup_cosyvoice.py

The voice comes from a few seconds cut from the reference recording. In both modes
used here the language model does not hear that audio (only the flow model does).
Korean uses CosyVoice's instruct mode ("read this sentence aloud in Korean"): on
the 20 hardest Korean script lines, takes broken per mode were: cross-lingual 15,
zero-shot with an English transcript 4, instruct 2 (LLM in bfloat16). Mandarin
uses cross-lingual mode (no text prompt), chosen in T25 with
tools/try_tts_modes.py; `Language.tts_mode` holds each language's choice.

What depends on the language (the instruction, `spoken_form`, syllable counting,
the speaking-rate limits) is in sidecar/languages.py; `CloneTTS(lang)` takes a
language code. Korean is the default everywhere, and the module-level names
below (`spoken_form`, `syllables`, `INSTRUCTION`, `KoreanTTS` ...) are the Korean ones.

CosyVoice's own text frontend is switched off: it treats any non-Chinese text
as English and would read Korean prices as English words. `spoken_form` writes
numbers (and Latin-letter names, for Korean) out instead.
"""

import logging
import sys
from pathlib import Path

import soundfile
import torch

from sidecar import audio, fast_flow, fast_llm, languages
from sidecar.languages import KOREAN, PRONUNCIATIONS, Language  # noqa: F401  (PRONUNCIATIONS re-exported)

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
MODES = ("instruct", "cross_lingual")
INSTRUCTION = KOREAN.instruction
SEED = 1986

# CosyVoice sometimes produces a broken take: it stops part way and runs on in
# silence, or drawls. Such a take is retried with another seed. The speaking-rate
# limits are per language (Language.units_per_s).
MAX_ATTEMPTS = 5
MAX_SILENCE_S = 1.5
SYLLABLES_PER_S = KOREAN.units_per_s
TOKENS_PER_S = 25  # CosyVoice speech tokens per second of audio


def spoken_form(text: str, lang: "str | Language" = languages.DEFAULT) -> str:
    """The text as it should be said in `lang` (default Korean)."""
    return languages.get(lang).spoken_form(text)


def syllables(text: str, lang: "str | Language" = languages.DEFAULT) -> int:
    """Spoken units of `text`: Hangul syllables for Korean, Chinese characters for Mandarin."""
    return languages.get(lang).syllables(text)


def speech_problem(speech, sample_rate: int, text: str,
                   lang: "str | Language" = languages.DEFAULT) -> str | None:
    """Why this take of `text` looks broken, or None if it looks usable.

    Only catches takes that are wrong in length or silence, not wrong words.
    """
    lang = languages.get(lang)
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
    count = lang.syllables(text)
    rate = count * sample_rate / len(speech)
    low, high = lang.units_per_s
    # Very short lines vary too much in rate to judge.
    if count >= 8 and not low <= rate <= high:
        return f"{rate:.1f} {lang.unit} per second"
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


class CloneTTS:
    """CosyVoice 2 with one cloned voice loaded, speaking one language."""

    def __init__(self, lang: "str | Language" = languages.DEFAULT,
                 prompt_wav: Path | None = None, fp16: bool = True, mode: str | None = None):
        self.lang = languages.get(lang)
        # "instruct" (the language's instruction, LLM does not hear the prompt audio)
        # or "cross_lingual" (no text prompt). Default: the language's choice.
        self.mode = mode or self.lang.tts_mode
        if self.mode not in MODES:
            raise ValueError(f"unknown TTS mode {self.mode!r}; choose from {MODES}")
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
        # The instruction is stored with the speaker, so each language has its own.
        self.speaker = SPEAKER_ID if self.lang is KOREAN else f"{SPEAKER_ID}_{self.lang.code}"
        self.model.add_zero_shot_spk(self.lang.instruction, str(prompt_wav or make_prompt()), self.speaker)

    def synthesize(self, text: str, seed: int = SEED):
        """Return the speech for `text` as a 1-D float tensor at `sample_rate`.

        Broken takes are retried (see `speech_problem`); `attempts` records how
        many the last call needed. Raises ValueError if none was usable.
        """
        units = self.lang.syllables(text)
        if self.decoder:
            # Stop a runaway take once it is too long to be accepted anyway.
            longest_s = max(units, 8) / self.lang.units_per_s[0]
            self.decoder.token_limit = int(TOKENS_PER_S * (longest_s + 1))
        for attempt in range(MAX_ATTEMPTS):
            self.attempts = attempt + 1
            self._seed(seed + 1000 * attempt)
            said = self.lang.spoken_form(text)
            if self.mode == "instruct":
                outputs = self.model.inference_instruct2(
                    said, "", None, zero_shot_spk_id=self.speaker, text_frontend=False)
            else:  # cross_lingual: the registered speaker without its instruction
                outputs = self.model.inference_cross_lingual(
                    said, None, zero_shot_spk_id=self.speaker, text_frontend=False)
            chunks = [out["tts_speech"] for out in outputs]
            speech = torch.cat(chunks, dim=1).squeeze(0).float()
            problem = speech_problem(speech, self.sample_rate, text, self.lang)
            if problem is None:
                return speech
        raise ValueError(f"no usable take in {MAX_ATTEMPTS} attempts: {problem}")


class KoreanTTS(CloneTTS):
    """CloneTTS speaking Korean (the name used before there was a language setting)."""

    def __init__(self, prompt_wav: Path | None = None, fp16: bool = True):
        super().__init__(KOREAN, prompt_wav, fp16)
