"""Audio extraction (ffmpeg) and speech segmentation (Silero VAD).

Run:  python -m sidecar.audio samples/host_10min.mp4
"""

import argparse
import json
import shutil
import subprocess
import time
import wave
from importlib import resources
from pathlib import Path

import numpy as np
import torch
from silero_vad import get_speech_timestamps

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
OUT_DIR = ROOT / "out"

SAMPLE_RATE = 16000

# A pause this long ends a segment. Short enough to separate script lines,
# long enough not to cut at the small gaps inside a sentence.
MIN_SILENCE_MS = 300
# Longer segments are split at a pause, so ASR never waits on a very long one.
MAX_SPEECH_S = 15.0


def extract_wav(video: Path | str, wav: Path | str) -> Path:
    """Write the first audio track of `video` as 16 kHz mono 16-bit PCM.

    Sample 0 of the wav is time 0 of the video, so segment times can be used
    directly on the video timeline even if the audio track starts late.
    """
    wav = Path(wav)
    wav.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            "-i", str(video),
            "-map", "0:a:0",
            "-af", "aresample=async=1:first_pts=0",
            "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le",
            str(wav),
        ],
        check=True,
    )
    return wav


def load_wav(wav: Path | str) -> torch.Tensor:
    """Read a wav made by `extract_wav` as a float32 tensor in [-1, 1]."""
    with wave.open(str(wav), "rb") as f:
        fmt = (f.getframerate(), f.getnchannels(), f.getsampwidth())
        if fmt != (SAMPLE_RATE, 1, 2):
            raise ValueError(f"{wav}: expected 16 kHz mono 16-bit, got {fmt}")
        data = f.readframes(f.getnframes())
    return torch.from_numpy(np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0)


def load_vad_model(device: str = "cpu") -> torch.jit.ScriptModule:
    """Load Silero VAD from models/, copying the weights out of the package once."""
    weights = MODELS_DIR / "silero_vad.jit"
    if not weights.exists():
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        with resources.as_file(resources.files("silero_vad.data") / "silero_vad.jit") as packaged:
            shutil.copyfile(packaged, weights)
    model = torch.jit.load(str(weights), map_location=device)
    model.eval()
    return model


def detect_speech(audio: torch.Tensor, model, device: str = "cpu") -> list[dict]:
    """Return speech segments as [{"start": s, "end": s}] in seconds, in order."""
    stamps = get_speech_timestamps(
        audio.to(device),
        model,
        sampling_rate=SAMPLE_RATE,
        min_silence_duration_ms=MIN_SILENCE_MS,
        max_speech_duration_s=MAX_SPEECH_S,
    )
    return [
        {"start": round(s["start"] / SAMPLE_RATE, 3), "end": round(s["end"] / SAMPLE_RATE, 3)}
        for s in stamps
    ]


def segment_video(
    video: Path | str,
    segments_json: Path | str = OUT_DIR / "vad_segments.json",
    wav: Path | str = OUT_DIR / "audio_16k.wav",
    device: str = "cpu",
) -> list[dict]:
    """Extract audio from `video`, run VAD, and save the segments as JSON.

    CPU is the default: Silero is a tiny model fed 32 ms at a time, so on a GPU
    the per-call transfer overhead outweighs the compute.
    """
    segments = detect_speech(load_wav(extract_wav(video, wav)), load_vad_model(device), device)
    segments_json = Path(segments_json)
    segments_json.parent.mkdir(parents=True, exist_ok=True)
    segments_json.write_text(json.dumps(segments, indent=1), encoding="utf-8")
    return segments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()

    started = time.perf_counter()
    segments = segment_video(args.video, device=args.device)
    elapsed = time.perf_counter() - started

    audio_s = len(load_wav(OUT_DIR / "audio_16k.wav")) / SAMPLE_RATE
    speech_s = sum(s["end"] - s["start"] for s in segments)
    lengths = [s["end"] - s["start"] for s in segments]
    print(f"device={args.device} audio={audio_s:.1f}s took={elapsed:.1f}s")
    print(f"segments={len(segments)} speech={speech_s:.1f}s ({100 * speech_s / audio_s:.1f}%)")
    if lengths:
        print(f"segment length: min={min(lengths):.2f}s median={np.median(lengths):.2f}s max={max(lengths):.2f}s")


if __name__ == "__main__":
    main()
