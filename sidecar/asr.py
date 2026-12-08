"""Transcribe VAD speech segments with faster-whisper on the GPU (English, word timestamps).

Run:  python -m sidecar.asr [--model large-v3|medium]
Needs out/audio_16k.wav and out/vad_segments.json (python -m sidecar.audio <video>).
"""

import argparse
import json
from pathlib import Path

# torch is imported before faster-whisper so that the CUDA DLLs bundled with torch
# (cuBLAS, cuDNN) are already loaded when CTranslate2 asks for them.
import torch  # noqa: F401
from faster_whisper import WhisperModel, download_model

from sidecar.audio import MODELS_DIR, OUT_DIR, SAMPLE_RATE, load_wav

# Preferred model first; the next one is the fallback if it is too slow or does not fit.
MODEL_NAMES = ("large-v3", "medium")
# Hugging Face commits of the Systran/faster-whisper-* repos.
MODEL_REVISIONS = {
    "large-v3": "edaa852ec7e145841d8ffdb056a99866b5f0a478",
    "medium": "08e178d48790749d25932bbc082711ddcfdfbc4f",
}
LANGUAGE = "en"
COMPUTE_TYPE = "float16"


def load_model(name: str = MODEL_NAMES[0]) -> tuple[WhisperModel, Path]:
    """Load a model on CUDA, downloading it into models/ the first time.

    Returns the model and its snapshot folder (the folder name is the commit).
    """
    options = {"cache_dir": str(MODELS_DIR), "revision": MODEL_REVISIONS[name]}
    try:
        path = download_model(name, local_files_only=True, **options)
    except Exception:  # not downloaded yet
        path = download_model(name, **options)
    return WhisperModel(path, device="cuda", compute_type=COMPUTE_TYPE), Path(path)


def transcribe_segments(model: WhisperModel, audio, segments: list[dict]) -> list[dict]:
    """Transcribe each VAD segment on its own, as a live pipeline would receive them.

    `audio` is 16 kHz mono float32. All times in the result are on the clip's
    timeline: [{"start", "end", "text", "words": [{"word", "start", "end", "probability"}]}].
    """
    results = []
    for segment in segments:
        start, end = segment["start"], segment["end"]
        chunk = audio[round(start * SAMPLE_RATE):round(end * SAMPLE_RATE)]
        # The result is a lazy generator: decoding happens while it is consumed.
        pieces, _ = model.transcribe(
            chunk,
            language=LANGUAGE,
            word_timestamps=True,
            condition_on_previous_text=False,
        )
        texts, words = [], []
        for piece in pieces:
            texts.append(piece.text.strip())
            for word in piece.words or []:
                words.append({
                    "word": word.word.strip(),
                    "start": round(min(start + word.start, end), 3),
                    "end": round(min(start + word.end, end), 3),
                    "probability": round(float(word.probability), 3),
                })
        results.append({"start": start, "end": end, "text": " ".join(texts).strip(), "words": words})
    return results


def load_inputs() -> tuple:
    """Return the audio samples and VAD segments written by sidecar.audio."""
    audio = load_wav(OUT_DIR / "audio_16k.wav").numpy()
    segments = json.loads((OUT_DIR / "vad_segments.json").read_text(encoding="utf-8"))
    return audio, segments


def save_transcript(model_name: str, segments: list[dict], path: Path | str = OUT_DIR / "transcript.json") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {"model": model_name, "language": LANGUAGE, "segments": segments}
    path.write_text(json.dumps(document, indent=1, ensure_ascii=False), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=MODEL_NAMES[0], choices=MODEL_NAMES)
    args = parser.parse_args()

    audio, segments = load_inputs()
    model, _ = load_model(args.model)
    path = save_transcript(args.model, transcribe_segments(model, audio, segments))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
