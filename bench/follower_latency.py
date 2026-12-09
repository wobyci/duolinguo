"""How soon the live script follower decides each line, on the real transcript.

Run:  python bench/follower_latency.py   (needs out/transcript.json)

Words go in one at a time as each one ends; ASR time is not included. The reference
for "which line, ending when" is the offline follower, which sees the whole
transcript. It is not a hand-labelled ground truth.

  median_delay, p90_delay  seconds from the end of the line's last word (reference)
                           to the live decision; negative means decided early
  lines                    distinct script lines the live follower matched
  false_adlib              of the two known ad-libs, how many still match a line
  wrong                    live decisions with no reference line at that time
  missed                   reference lines the live follower did not report

The second row repeats the delay with words arriving only when their VAD segment
ends, which is how sidecar/asr.py works today.

Uses the CPU only; the GPU name is printed because every benchmark does.
"""

import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sidecar.script_follower import follow, load_script, stream  # noqa: E402

TRANSCRIPT = ROOT / "out" / "transcript.json"
# (start, end) in the recording of the two ad-libs that matched a line in T5:
# "it's really good coffee grinder" and "deserve it. ... Okay, thank you so much."
ADLIB_SPANS = [(583.858, 585.638), (588.606, 594.966)]


def gpu_name() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                              check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def overlap(a: dict, b: dict) -> float:
    return min(a["end"], b["end"]) - max(a["start"], b["start"])


def score(decisions: list[tuple[float, dict]], reference: list[dict]) -> dict:
    """Pair each live line decision with the reference line it overlaps most."""
    delays, wrong, found = [], 0, set()
    for now, result in decisions:
        if result["line_id"] is None:
            continue
        candidates = [i for i, r in enumerate(reference)
                      if r["line_id"] == result["line_id"] and overlap(r, result) > 0 and i not in found]
        if not candidates:
            wrong += 1
            continue
        best = max(candidates, key=lambda i: overlap(reference[i], result))
        found.add(best)
        delays.append(now - reference[best]["end"])
    delays.sort()
    return {
        "median": statistics.median(delays),
        "p90": delays[int(len(delays) * 0.9)],
        "max": delays[-1],
        "wrong": wrong,
        "missed": len(reference) - len(found),
    }


def main() -> None:
    transcript = json.loads(TRANSCRIPT.read_text(encoding="utf-8"))
    words = [word for segment in transcript["segments"] for word in segment["words"]]
    script = load_script()
    reference = [r for r in follow(words, script) if r["line_id"] is not None]

    decisions = stream(words, script)
    matched = [r for _, r in decisions if r["line_id"] is not None]
    false_adlib = sum(any(overlap(r, {"start": start, "end": end}) > 0 for r in matched + reference)
                      for start, end in ADLIB_SPANS)
    live = score(decisions, reference)

    arrivals = [segment["end"] for segment in transcript["segments"] for _ in segment["words"]]
    by_segment = score(stream(words, script, arrivals), reference)

    print(f"GPU={gpu_name()} (not used)  asr_model={transcript['model']}  words={len(words)}")
    print(f"median_delay={live['median']:.2f} p90_delay={live['p90']:.2f} max_delay={live['max']:.2f}")
    print(f"lines={len({r['line_id'] for r in matched})} false_adlib={false_adlib}")
    print(f"decisions={len(matched)} reference={len(reference)} wrong={live['wrong']} missed={live['missed']}")
    print(f"words at VAD segment end: median={by_segment['median']:.2f} p90={by_segment['p90']:.2f} "
          f"wrong={by_segment['wrong']} missed={by_segment['missed']}")


if __name__ == "__main__":
    main()
