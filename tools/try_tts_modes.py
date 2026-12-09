"""Compare CosyVoice 2's instruct and cross-lingual modes on the hardest lines.

Run:  python tools/try_tts_modes.py [--lang zh] [--lines 10] [--seeds 2]

Nobody listens during a night run, so each mode is judged by machine:
  - broken takes: how many first takes `speech_problem` rejected (length,
    silence or speaking rate wrong), and lines with no usable take in 5 tries
  - Whisper's reading: character error rate against `spoken_form` (as in
    tools/check_tts.py), and how many takes are over 0.30
  - speaking rate (spoken units per second) and RTF

The hardest lines are the ones with Latin-letter names (BrewMate, USB-C), then the
longest lines with numbers, then the longest of the rest. Each line is said with
`--seeds` seeds per mode. The wavs go to out/tts_modes_<lang>/<mode>/ and the
numbers to out/tts_modes_<lang>.json.
"""

import argparse
import gc
import json
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import soundfile  # noqa: E402
import torch  # noqa: E402

from check_tts import char_error, transcribe  # noqa: E402
from sidecar import asr, languages, tts  # noqa: E402


def hardest(lines: list[dict], field: str, count: int) -> list[dict]:
    """Latin names first, then numbers, longest first within each group."""
    def rank(line):
        text = line[field]
        return (not re.search(r"[A-Za-z]", text), not re.search(r"\d", text), -len(text))
    return sorted(lines, key=rank)[:count]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    languages.add_argument(parser)
    parser.add_argument("--lines", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--modes", nargs="+", default=list(tts.MODES), choices=tts.MODES)
    args = parser.parse_args()
    lang = languages.get(args.lang)
    sys.stdout.reconfigure(encoding="utf-8")

    lines = hardest(json.loads(lang.paths.script.read_text(encoding="utf-8")), lang.field, args.lines)
    print(f"lang={lang.code} lines={[line['line_id'] for line in lines]} seeds={args.seeds}")
    out_dir = languages.OUT_DIR / f"tts_modes_{lang.code}"
    takes = []
    engine = tts.CloneTTS(lang)
    engine.synthesize(lines[0][lang.field])  # warm-up
    for mode in args.modes:
        engine.mode = mode
        (out_dir / mode).mkdir(parents=True, exist_ok=True)
        for line in lines:
            for k in range(args.seeds):
                seed = tts.SEED + line["line_id"] + 500 * k
                take = {"mode": mode, "line_id": line["line_id"], "seed": seed}
                started = time.perf_counter()
                try:
                    speech = engine.synthesize(line[lang.field], seed=seed)
                except ValueError as error:
                    take.update(failed=str(error), attempts=tts.MAX_ATTEMPTS)
                    takes.append(take)
                    print(f"{mode} line {line['line_id']} seed {seed}: {error}")
                    continue
                torch.cuda.synchronize()
                took = time.perf_counter() - started
                seconds = len(speech) / engine.sample_rate
                wav = out_dir / mode / f"{line['line_id']}_{k}.wav"
                soundfile.write(wav, speech.clamp(-1, 1).numpy(), engine.sample_rate, subtype="PCM_16")
                take.update(wav=str(wav.relative_to(languages.ROOT)), attempts=engine.attempts,
                            seconds=round(seconds, 2), rtf=round(took / seconds, 3),
                            rate=round(lang.syllables(line[lang.field]) / seconds, 2))
                takes.append(take)
    del engine
    gc.collect()
    torch.cuda.empty_cache()

    model, _ = asr.load_model("medium")
    text_of = {line["line_id"]: line[lang.field] for line in lines}
    for take in takes:
        if "wav" in take:
            take["heard"] = transcribe(model, languages.ROOT / take["wav"], lang)
            take["cer"] = round(char_error(lang, text_of[take["line_id"]], take["heard"]), 3)

    print(f"{'mode':14} takes broken_1st failed mean_cer max_cer over_0.3 median_rate RTF")
    for mode in args.modes:
        mine = [t for t in takes if t["mode"] == mode]
        done = [t for t in mine if "cer" in t]
        cers = [t["cer"] for t in done]
        print(f"{mode:14} {len(mine):5} {sum(t['attempts'] > 1 for t in mine):10} "
              f"{sum('failed' in t for t in mine):6} {statistics.mean(cers):8.3f} {max(cers):7.3f} "
              f"{sum(c > 0.3 for c in cers):8} {statistics.median(t['rate'] for t in done):11.2f} "
              f"{statistics.mean(t['rtf'] for t in done):.3f}")
    report = languages.OUT_DIR / f"tts_modes_{lang.code}.json"
    report.write_text(json.dumps({"said": {i: lang.spoken_form(t) for i, t in text_of.items()}, "takes": takes},
                                 ensure_ascii=False, indent=1), encoding="utf-8")
    for take in sorted(takes, key=lambda t: -t.get("cer", 9))[:8]:
        print(f"{take['mode']} line {take['line_id']} cer={take.get('cer')} heard: {take.get('heard')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
