"""How well the reworded Korean lines fit the English timing.

Run:  python tools/make_script_ko_fit.py   (once, to make the audio)
      python bench/fit_bench.py

Places the lines exactly as tools/render_dub_preview.py does (same follower, same
`place_lines`). `out_of_range` counts placements whose stretch ratio had to be
clamped to 0.80-1.25; `late_over_0.5s` counts Korean lines starting more than
0.5 s after the English one. The same numbers for out/tts_ko are printed first,
for comparison.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import make_script_ko_fit as fit  # noqa: E402
import render_dub_preview as preview  # noqa: E402
from asr_bench import nvidia_smi  # noqa: E402

from sidecar.script_follower import follow, load_script  # noqa: E402

MAX_OUT_OF_RANGE = 18
MAX_LATE = 2


def measure(matched: list[dict], total: int, tts_dir: Path) -> tuple[int, int, int]:
    """Return (placements, out_of_range, late_over_0.5s)."""
    # The level only sets how loud the voice is, not where it goes.
    _, placements = preview.place_lines(matched, total, level=0.1, tts_dir=tts_dir)
    return (len(placements),
            sum(p["clamped"] for p in placements),
            sum(p["delay"] > 0.5 for p in placements))


def main() -> int:
    print(f"GPU={nvidia_smi('name')} (placement and stretching run on the CPU)")
    transcript = json.loads((preview.OUT_DIR / "transcript.json").read_text(encoding="utf-8"))
    words = [word for segment in transcript["segments"] for word in segment["words"]]
    matched = [r for r in follow(words, load_script()) if r["line_id"] is not None]
    total = round(preview.probe_durations(preview.VIDEO)["video"] * preview.SAMPLE_RATE)

    # The numbers below only mean something if every wav says what the script says.
    done = fit.load_manifest().get("audio", {})
    stale = [e["line_id"] for e in fit.read_json(fit.OUT_PATH)
             if done.get(str(e["line_id"])) != e["ko"] or not (fit.TTS_DIR / f"{e['line_id']}.wav").exists()]
    if stale:
        print(f"audio missing or out of date for lines {stale} (run python tools/make_script_ko_fit.py)")
        return 1

    old = preview.OUT_DIR / "tts_ko"
    if old.is_dir():
        placements, out_of_range, late = measure(matched, total, old)
        print(f"before (tts_ko): placements={placements} out_of_range={out_of_range} late_over_0.5s={late}")

    placements, out_of_range, late = measure(matched, total, fit.TTS_DIR)
    print(f"placements={placements}")
    print(f"out_of_range={out_of_range}")
    print(f"late_over_0.5s={late}")
    return 0 if out_of_range <= MAX_OUT_OF_RANGE and late <= MAX_LATE else 1


if __name__ == "__main__":
    sys.exit(main())
