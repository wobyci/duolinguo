"""Generate the Korean line for every script entry and measure the speed.

Run:  python bench/tts_bench.py

Writes out/tts_ko/<line_id>.wav (24 kHz mono) from out/script_ko.json.
RTF = synthesis time / length of the audio made. The printed RTF is the average
over lines. Model load, voice prompt setup and one warm-up line are not timed.
A line fails if synthesis raises, which includes every take looking broken
(non-finite, silent, long silence, implausible speaking rate). Retries count
towards the line's synthesis time.
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import soundfile  # noqa: E402
import torch  # noqa: E402
from asr_bench import VramPeak, nvidia_smi  # noqa: E402

from sidecar import audio, tts  # noqa: E402

RTF_LIMIT = 0.5
SCRIPT_KO = audio.OUT_DIR / "script_ko.json"
TTS_DIR = audio.OUT_DIR / "tts_ko"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"GPU={nvidia_smi('name')}")
    lines = json.loads(SCRIPT_KO.read_text(encoding="utf-8"))
    TTS_DIR.mkdir(parents=True, exist_ok=True)
    for old in TTS_DIR.glob("*.wav"):  # never leave a stale line for later steps
        old.unlink()

    results, failed, retried = [], [], []
    idle_mib = int(nvidia_smi("memory.used"))
    with VramPeak() as vram:
        started = time.perf_counter()
        engine = tts.KoreanTTS()
        load_s = time.perf_counter() - started
        engine.synthesize(lines[0]["ko"])  # warm-up

        for line in lines:
            try:
                started = time.perf_counter()
                speech = engine.synthesize(line["ko"], seed=tts.SEED + line["line_id"])
                torch.cuda.synchronize()
                took_s = time.perf_counter() - started
                seconds = len(speech) / engine.sample_rate
                if engine.attempts > 1:
                    retried.append(line["line_id"])
            except Exception as error:  # count it and carry on with the other lines
                failed.append(line["line_id"])
                print(f"line {line['line_id']} failed: {error!r}")
                continue
            soundfile.write(TTS_DIR / f"{line['line_id']}.wav", speech.clamp(-1, 1).numpy(),
                            engine.sample_rate, subtype="PCM_16")
            results.append((line["line_id"], took_s, seconds))

    if not results:
        print(f"lines={len(lines)} failures={len(failed)}")
        return 1
    rtfs = [took / seconds for _, took, seconds in results]
    rtf = sum(rtfs) / len(rtfs)
    took_total = sum(took for _, took, _ in results)
    audio_total = sum(seconds for _, _, seconds in results)
    print(f"model={tts.MODEL_REPO} revision={tts.MODEL_REVISION[:8]} fp16=True load={load_s:.1f}s")
    print(f"audio={audio_total:.1f}s synthesis={took_total:.1f}s overall_RTF={took_total / audio_total:.3f} "
          f"worst_line_RTF={max(rtfs):.3f}")
    print(f"mean_per_line={took_total / len(results):.2f}s max_per_line={max(t for _, t, _ in results):.2f}s")
    print(f"VRAM before={idle_mib}MiB peak={vram.peak_mib}MiB (whole GPU)")
    print(f"retried_lines={retried}")
    print(f"lines={len(lines)} failures={len(failed)}")
    print(f"RTF={rtf:.3f}")
    return 0 if not failed and rtf <= RTF_LIMIT else 1


if __name__ == "__main__":
    sys.exit(main())
