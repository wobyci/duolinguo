"""Live ASR into the script follower, on a simulated clock, with ASR time included.

Run:  python bench/live_asr.py [--model medium|large-v3] [--beam 1] [--window 12]

out/audio_16k.wav is cut into 0.5 s chunks. A chunk exists at its end time. A step starts at
max(arrival of the next chunk, end of the previous step), takes every chunk that exists by then, and its
decisions happen at its start plus its measured compute time (VAD + ASR + agreement + follower). So the
bench need not run in real time, but a slow pass delays every later one, as it would live.

  median_delay, p90_delay  seconds from a line's end in out/follower_real.json (offline follower on the
                           T4 transcript, not hand-labelled) to the live decision for that line
  lines                    distinct script lines the live path matched
  false_adlib              of the two ad-libs of T15 (ADLIB_SPANS), how many the live path matched to a line
  rtf                      total compute time / audio time
  vram_used_mib            peak rise of the GPU memory in use (nvidia-smi, whole GPU, sampled every second)
                           over its level before the model was loaded
  start_vs_ref             live line start minus the reference line start (the dub places a Korean line at
                           the start of its English line); informational, like wrong and missed

Also writes out/live_asr.json: every final word, and every decision with its time.
"""

import argparse
import json
import statistics
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

from follower_latency import ADLIB_SPANS, gpu_name, overlap, score  # noqa: E402
from sidecar.asr import load_model  # noqa: E402
from sidecar.audio import OUT_DIR, SAMPLE_RATE, load_wav  # noqa: E402
from sidecar.live_asr import CHUNK_S, MAX_WINDOW_S, PROMPT_WORDS, LiveASR, StreamingVAD  # noqa: E402
from sidecar.machine import detect  # noqa: E402
from sidecar.script_follower import ScriptFollower, load_script  # noqa: E402

SMALLEST_BUDGET_MIB = 6144  # laptop-3060


def gpu_memory_used_mib() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             check=True, capture_output=True, text=True).stdout
        return int(out.splitlines()[0].strip())
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        return -1


class PeakMemory:
    """Samples the GPU memory in use in a background thread; .peak is the highest value seen."""

    def __init__(self, interval_s: float = 1.0):
        self.peak = gpu_memory_used_mib()
        self._interval = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self.peak = max(self.peak, gpu_memory_used_mib())

    def stop(self) -> int:
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, gpu_memory_used_mib())
        return self.peak


def replay(asr: LiveASR, audio, chunk: int) -> list[tuple[float, dict]]:
    """Replay the audio on the simulated clock: [(decision time, result)]."""
    total = len(audio)
    decisions, free, fed = [], 0.0, 0
    while fed < total:
        arrival = min(fed + chunk, total) / SAMPLE_RATE  # the next chunk exists at its end
        start = max(arrival, free)
        if start * SAMPLE_RATE + 1e-6 >= total:
            exists = total
        else:  # every whole chunk that has arrived by the start of this step
            exists = max(fed + chunk, int(start * SAMPLE_RATE + 1e-6) // chunk * chunk)
        asr.add_audio(audio[fed:exists])
        fed = exists
        results = asr.step()
        free = start + asr.last_compute_s
        decisions += [(free, r) for r in results]
    results = asr.flush()
    end = max(free, total / SAMPLE_RATE) + asr.last_compute_s
    return decisions + [(end, r) for r in results]


def start_offsets(decisions: list[tuple[float, dict]], reference: list[dict]) -> list[float]:
    """Live start minus reference start, pairing lines as follower_latency.score does."""
    offsets, found = [], set()
    for _, result in decisions:
        if result["line_id"] is None:
            continue
        candidates = [i for i, r in enumerate(reference)
                      if r["line_id"] == result["line_id"] and overlap(r, result) > 0 and i not in found]
        if candidates:
            best = max(candidates, key=lambda i: overlap(reference[i], result))
            found.add(best)
            offsets.append(result["start"] - reference[best]["start"])
    return sorted(offsets)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="medium", choices=("medium", "large-v3"))
    parser.add_argument("--beam", type=int, default=1)
    parser.add_argument("--window", type=float, default=MAX_WINDOW_S)
    parser.add_argument("--prompt-words", type=int, default=PROMPT_WORDS)
    parser.add_argument("--save", default=str(OUT_DIR / "live_asr.json"))
    args = parser.parse_args()

    machine = detect()
    audio = load_wav(OUT_DIR / "audio_16k.wav").numpy()
    reference = [r for r in json.loads((OUT_DIR / "follower_real.json").read_text(encoding="utf-8"))
                 if r["line_id"] is not None]
    script = load_script()

    memory = PeakMemory()
    before = memory.peak
    model, path = load_model(args.model)
    # Warm-up on 2 s of speech (CUDA kernels, allocator, VAD); not counted.
    warm = LiveASR(model, ScriptFollower(script), beam_size=args.beam)
    for i in range(4):
        warm.add_audio(audio[60 * SAMPLE_RATE + i * 8000:60 * SAMPLE_RATE + (i + 1) * 8000])
        warm.step()

    asr = LiveASR(model, ScriptFollower(script), vad=StreamingVAD(), beam_size=args.beam,
                  max_window_s=args.window, prompt_words=args.prompt_words)
    decisions = replay(asr, audio, round(CHUNK_S * SAMPLE_RATE))
    peak = memory.stop()
    duration = len(audio) / SAMPLE_RATE

    matched = [r for _, r in decisions if r["line_id"] is not None]
    false_adlib = sum(any(overlap(r, {"start": s, "end": e}) > 0 for r in matched) for s, e in ADLIB_SPANS)
    live = score(decisions, reference)
    offsets = start_offsets(decisions, reference)
    used = peak - before if before >= 0 and peak >= 0 else -1

    Path(args.save).write_text(json.dumps({
        "model": args.model, "machine": machine.id, "beam_size": args.beam, "max_window_s": args.window,
        "prompt_words": args.prompt_words, "words": asr.final,
        "decisions": [{"time": round(t, 3), **r} for t, r in decisions],
    }, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"machine={machine.id} GPU={gpu_name()} model={args.model} ({path.name[:8]}) "
          f"beam={args.beam} window={args.window:g}s chunk={CHUNK_S}s prompt_words={args.prompt_words}")
    print(f"median_delay={live['median']:.2f} p90_delay={live['p90']:.2f} max_delay={live['max']:.2f}")
    print(f"lines={len({r['line_id'] for r in matched})} false_adlib={false_adlib}")
    print(f"decisions={len(matched)} reference={len(reference)} wrong={live['wrong']} missed={live['missed']} "
          f"words={len(asr.final)} forced_words={asr.forced} noise_words_dropped={asr.dropped} (counted per pass)")
    print(f"start_vs_ref median={statistics.median(offsets):+.2f}s p10={offsets[len(offsets) // 10]:+.2f}s "
          f"early_by_0.3s_or_more={sum(x <= -0.3 for x in offsets)}/{len(offsets)}")
    print(f"rtf={asr.compute_s / duration:.3f} compute={asr.compute_s:.1f}s audio={duration:.1f}s "
          f"passes={asr.passes} skipped={asr.skipped} "
          f"ms_per_pass={1000 * asr.compute_s / max(1, asr.passes):.0f} "
          f"mean_window={asr.window_s / max(1, asr.passes):.1f}s")
    fits = "unknown" if used < 0 else "yes" if used <= SMALLEST_BUDGET_MIB else "no"
    print(f"vram_used_mib={used} budget_mib={machine.vram_budget_mib} fits_6gb={fits}")
    print(f"wrote {args.save}")


if __name__ == "__main__":
    main()
