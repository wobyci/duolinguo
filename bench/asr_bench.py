"""Benchmark faster-whisper on the VAD segments and write out/transcript.json.

Run:  python bench/asr_bench.py

RTF = processing time / audio time, where audio time is the speech actually
transcribed (the sum of the VAD segments, not the whole clip). Model download,
model load and one warm-up segment are not timed.
"""

import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sidecar import asr  # noqa: E402

RTF_LIMIT = 0.30


def nvidia_smi(field: str) -> str:
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True,
    ).stdout
    return out.splitlines()[0].strip()


class VramPeak:
    """Poll the GPU's used memory. CTranslate2 allocations are invisible to torch."""

    def __enter__(self):
        self.peak_mib = int(nvidia_smi("memory.used"))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def _poll(self):
        while not self._stop.wait(0.2):
            self.peak_mib = max(self.peak_mib, int(nvidia_smi("memory.used")))

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


def run(name: str, audio, segments: list[dict]) -> dict:
    """Transcribe all segments with one model and measure it."""
    idle_mib = int(nvidia_smi("memory.used"))
    with VramPeak() as vram:
        started = time.perf_counter()
        model, path = asr.load_model(name)
        load_s = time.perf_counter() - started

        asr.transcribe_segments(model, audio, segments[:1])  # warm-up

        started = time.perf_counter()
        transcript = asr.transcribe_segments(model, audio, segments)
        took_s = time.perf_counter() - started

    speech_s = sum(s["end"] - s["start"] for s in segments)
    return {
        "model": name,
        "revision": path.name,
        "transcript": transcript,
        "load_s": load_s,
        "took_s": took_s,
        "speech_s": speech_s,
        "rtf": took_s / speech_s,
        "vram_idle_mib": idle_mib,
        "vram_peak_mib": vram.peak_mib,
    }


def main() -> int:
    print(f"GPU={nvidia_smi('name')}")
    audio, segments = asr.load_inputs()

    result = None
    for name in asr.MODEL_NAMES:
        try:
            result = run(name, audio, segments)
        except RuntimeError as error:  # CTranslate2 reports CUDA and memory errors this way
            print(f"{name} failed: {error}")
            continue
        if result["rtf"] <= RTF_LIMIT:
            break
        print(f"{name} too slow: real-time factor {result['rtf']:.3f} > {RTF_LIMIT}")
    if result is None:
        print("no model could run")
        return 1

    transcript = result["transcript"]
    words = [w for s in transcript for w in s["words"]]
    latencies = result["took_s"] / len(segments)
    path = asr.save_transcript(result["model"], transcript)

    print(f"model={result['model']} revision={result['revision']} compute={asr.COMPUTE_TYPE}")
    print(f"segments={len(segments)} speech={result['speech_s']:.1f}s took={result['took_s']:.1f}s "
          f"load={result['load_s']:.1f}s mean_per_segment={latencies:.2f}s")
    print(f"words={len(words)} empty_segments={sum(not s['text'] for s in transcript)} "
          f"mean_word_probability={sum(w['probability'] for w in words) / max(len(words), 1):.3f}")
    print(f"VRAM before={result['vram_idle_mib']}MiB peak={result['vram_peak_mib']}MiB (whole GPU)")
    print(f"wrote {path}")
    print(f"RTF={result['rtf']:.3f}")
    return 0 if result["rtf"] <= RTF_LIMIT else 1


if __name__ == "__main__":
    sys.exit(main())
