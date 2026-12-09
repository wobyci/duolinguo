"""Sanity-check the generated Korean lines without listening to all of them.

Run:  python tools/check_tts.py [--fit]

Transcribes every out/tts_ko/<line_id>.wav with faster-whisper (Korean) and
compares it with the text the TTS was asked to say. The error rate includes
Whisper's own mistakes, so use it to pick lines to listen to, not as a score.
Writes out/tts_check.json, worst lines first. With --fit it checks the reworded
lines (out/script_ko_fit.json, out/tts_ko_fit/) and writes out/tts_check_fit.json.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import soundfile  # noqa: E402
from faster_whisper.audio import decode_audio  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402

from sidecar import asr, audio, tts  # noqa: E402


def sounds(text: str) -> str:
    """Hangul only, numbers written out, so spacing and punctuation don't count."""
    return "".join(c for c in tts.spoken_form(text) if "가" <= c <= "힣")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    suffix = "_fit" if "--fit" in sys.argv[1:] else ""
    lines = json.loads((audio.OUT_DIR / f"script_ko{suffix}.json").read_text(encoding="utf-8"))
    model, _ = asr.load_model("medium")
    results = []
    for line in lines:
        wav = audio.OUT_DIR / f"tts_ko{suffix}" / f"{line['line_id']}.wav"
        if not wav.exists():
            continue
        segments, _ = model.transcribe(decode_audio(str(wav)), language="ko",
                                       condition_on_previous_text=False)
        heard = " ".join(s.text.strip() for s in segments)
        want, got = sounds(line["ko"]), sounds(heard)
        seconds = soundfile.info(wav).duration
        results.append({
            "line_id": line["line_id"],
            "cer": round(Levenshtein.distance(want, got) / len(want), 3),
            "seconds": round(seconds, 2),
            "syllables_per_s": round(tts.syllables(line["ko"]) / seconds, 2),
            "said": tts.spoken_form(line["ko"]),
            "heard": heard,
        })
    if not results:
        print(f"no wavs in out/tts_ko{suffix}")
        return 1
    results.sort(key=lambda r: -r["cer"])
    (audio.OUT_DIR / f"tts_check{suffix}.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    cers = sorted(r["cer"] for r in results)
    rates = sorted(r["syllables_per_s"] for r in results)
    print(f"lines={len(results)} median_cer={cers[len(cers) // 2]:.3f} "
          f"mean_cer={sum(cers) / len(cers):.3f} lines_over_0.3={sum(c > 0.3 for c in cers)}")
    print(f"syllables_per_s min={rates[0]} median={rates[len(rates) // 2]} max={rates[-1]}")
    for r in results[:6]:
        print(f"line {r['line_id']} cer={r['cer']} {r['seconds']}s\n  said:  {r['said']}\n  heard: {r['heard']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
