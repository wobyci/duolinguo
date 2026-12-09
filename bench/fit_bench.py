"""How well the reworded dub lines fit the English timing.

Run:  python tools/make_script_ko_fit.py   (once, to make the audio)
      python bench/fit_bench.py [--lang ko|zh]     (default ko)

Places the lines exactly as tools/render_dub_preview.py does (same follower, same
`place_lines`). `out_of_range` counts placements whose stretch ratio had to be
clamped to 0.80-1.25; `late_over_0.5s` counts dubbed lines starting more than
0.5 s after the English one. The same numbers for the first draft (out/tts_ko,
out/tts_zh) are printed first, for comparison; for Mandarin they are printed even
before out/script_zh_fit.json exists, as the starting point for the rewording.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import render_dub_preview as preview  # noqa: E402
from asr_bench import nvidia_smi  # noqa: E402

from sidecar import languages  # noqa: E402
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


def missing_wavs(matched: list[dict], tts_dir: Path) -> list[int]:
    return sorted({r["line_id"] for r in matched if not (tts_dir / f"{r['line_id']}.wav").exists()})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    languages.add_argument(parser)
    args = parser.parse_args()
    lang = languages.get(args.lang)
    paths = lang.paths

    print(f"GPU={nvidia_smi('name')} (placement and stretching run on the CPU)")
    if lang.code != languages.DEFAULT:
        print(f"lang={lang.code} ({lang.name})")
    transcript = json.loads((preview.OUT_DIR / "transcript.json").read_text(encoding="utf-8"))
    words = [word for segment in transcript["segments"] for word in segment["words"]]
    matched = [r for r in follow(words, load_script()) if r["line_id"] is not None]
    total = round(preview.probe_durations(preview.VIDEO)["video"] * preview.SAMPLE_RATE)

    # The numbers below only mean something if every wav says what the script says.
    stale = languages.stale_fit_audio(lang, paths.tts_fit)
    if stale:
        print(f"audio missing or out of date for lines {stale} (run python {lang.fit_tool})")
        return 1

    old = paths.tts
    if old.is_dir():
        lacking = missing_wavs(matched, old)
        if lacking:
            print(f"before ({old.name}): missing wavs for lines {lacking}")
        else:
            placements, out_of_range, late = measure(matched, total, old)
            print(f"before ({old.name}): placements={placements} out_of_range={out_of_range} "
                  f"late_over_0.5s={late}")

    if stale is None:
        print(f"{paths.script_fit} not found (run python {lang.fit_tool})")
        return 1
    lacking = missing_wavs(matched, paths.tts_fit)
    if lacking:
        print(f"missing wavs in {paths.tts_fit.name} for lines {lacking}")
        return 1
    placements, out_of_range, late = measure(matched, total, paths.tts_fit)
    print(f"placements={placements}")
    print(f"out_of_range={out_of_range}")
    print(f"late_over_0.5s={late}")
    return 0 if out_of_range <= MAX_OUT_OF_RANGE and late <= MAX_LATE else 1


if __name__ == "__main__":
    sys.exit(main())
