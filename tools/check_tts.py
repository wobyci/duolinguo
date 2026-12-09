"""Sanity-check the generated dub lines without listening to all of them.

Run:  python tools/check_tts.py [--lang ko|zh] [--fit]     (default ko)

Transcribes every out/tts_<lang>/<line_id>.wav with faster-whisper (in that
language) and compares it with `spoken_form` of the text the TTS was asked to say,
counting only spoken units (Hangul syllables for Korean, Chinese characters for
Mandarin), so spacing and punctuation don't count. The error rate is a character
error rate over those units and includes Whisper's own mistakes, so use it to pick
lines to listen to, not as a score.

Writes out/tts_check.json (Korean) or out/tts_check_zh.json, worst lines first.
With --fit it checks the reworded lines (out/script_<lang>_fit.json,
out/tts_<lang>_fit/) and writes out/tts_check_fit.json or out/tts_check_zh_fit.json.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import soundfile  # noqa: E402
from faster_whisper.audio import decode_audio  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402

from sidecar import asr, languages  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    languages.add_argument(parser)
    parser.add_argument("--fit", action="store_true", help="check the lines reworded to fit the English timing")
    args = parser.parse_args()
    lang = languages.get(args.lang)
    paths = lang.paths
    script, tts_dir, report = ((paths.script_fit, paths.tts_fit, paths.tts_check_fit) if args.fit
                               else (paths.script, paths.tts, paths.tts_check))

    sys.stdout.reconfigure(encoding="utf-8")
    if not script.exists():
        print(f"{script} not found")
        return 1
    lines = json.loads(script.read_text(encoding="utf-8"))
    model, _ = asr.load_model("medium")
    results = []
    rate_key = f"{lang.unit}_per_s"
    for line in lines:
        wav = tts_dir / f"{line['line_id']}.wav"
        if not wav.exists():
            continue
        segments, _ = model.transcribe(decode_audio(str(wav)), language=lang.whisper,
                                       condition_on_previous_text=False)
        heard = " ".join(s.text.strip() for s in segments)
        text = line[lang.field]
        want, got = lang.sounds(text), lang.sounds(heard)
        seconds = soundfile.info(wav).duration
        results.append({
            "line_id": line["line_id"],
            "cer": round(Levenshtein.distance(want, got) / len(want), 3),
            "seconds": round(seconds, 2),
            rate_key: round(lang.syllables(text) / seconds, 2),
            "said": lang.spoken_form(text),
            "heard": heard,
        })
    if not results:
        print(f"no wavs in out/{tts_dir.name}")
        return 1
    results.sort(key=lambda r: -r["cer"])
    report.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    cers = sorted(r["cer"] for r in results)
    rates = sorted(r[rate_key] for r in results)
    print(f"lines={len(results)} median_cer={cers[len(cers) // 2]:.3f} "
          f"mean_cer={sum(cers) / len(cers):.3f} lines_over_0.3={sum(c > 0.3 for c in cers)}")
    print(f"{rate_key} min={rates[0]} median={rates[len(rates) // 2]} max={rates[-1]}")
    for r in results[:6]:
        print(f"line {r['line_id']} cer={r['cer']} {r['seconds']}s\n  said:  {r['said']}\n  heard: {r['heard']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
