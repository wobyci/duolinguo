"""Write the Mandarin script reworded to fit the English timing, and its audio.

Run:  python tools/make_script_zh_fit.py [--audio-only] [--force]
Then: python bench/fit_bench.py --lang zh
      python tools/check_tts.py --lang zh --fit

Reads out/script_zh.json (never writes it) and replaces the lines listed in FIT.
A line that a person has changed in out/script_zh.json is left as they wrote it.
Writes out/script_zh_fit.json and out/tts_zh_fit/<line_id>.wav (CosyVoice 2,
cross-lingual mode, the same voice prompt and per-line seed as out/tts_zh/). Only
lines whose text changed since the last run are synthesized again.

If out/script_zh_fit.json has been edited by hand, the tool will not overwrite it:
use --audio-only to make the audio for the edited file, or --force to discard
the edits.

Mandarin came out shorter than the English for most lines (T25: a median 0.67x
the first English reading), so most rewordings are fuller phrasing; a few long
lines were shortened. The rewording is a machine draft (Claude) and needs a
Mandarin review. Each wording was picked by the length of the audio it produced
(and Whisper's reading of it), for one recording of the broadcaster; another
reading speed needs other wording, and a small change to a line's text can
change its audio length by more than a second.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from make_script_zh import ZH as DRAFT  # noqa: E402

from sidecar.languages import MANDARIN  # noqa: E402

LANG = MANDARIN
FIELD = LANG.field
SOURCE = LANG.paths.script
OUT_PATH = LANG.paths.script_fit
TTS_DIR = LANG.paths.tts_fit
MANIFEST = TTS_DIR / "manifest.json"

# Line number -> Mandarin (Simplified) that replaces the draft in make_script_zh.py.
# Same numbers, prices (英镑) and Latin names as the draft.
FIT = {
    # Longer: fuller phrasing for lines the English reads slowly.
    1: "哈喽大家好，欢迎回到我们的直播间，今晚真的太谢谢大家来陪我了。",
    2: "新来的朋友们，记得点一下关注按钮哦，这样我们直播间的福利，你就一个都不会错过啦。",
    4: "给大家看一下，就是这款BrewMate便携式咖啡磨豆机！",
    8: "它只有420克重，大概就跟一瓶矿泉水差不多重。",
    9: "大家看，顶部这里只有一个简单的按钮。",
    10: "只要按一下，它就开始磨豆子了；再按一下，它就马上停下来。",
    11: "在它的里面，用的是不锈钢材质的锥形刀盘。",
    14: "它的研磨粗细呢，一共有12档可以自己选。",
    16: "往右拧呢，就是粗研磨，不管是用法压壶还是做冷萃，都特别合适。",
    21: "这些刚好够冲一大马克杯，或者两小杯。",
    27: "这个磨粉仓像这样一拧就下来了。",
    28: "而且还送一把小刷子，用它把残留的咖啡粉刷出来就行了。",
    30: "评论区有好多朋友在问，它能不能磨深烘的咖啡豆。",
    42: "这款BrewMate的原价，也就是平时的价格，是59.99英镑。",
    43: "但是呢，今晚只在这场直播里，价格只要39.99英镑！",
    44: "直接降价20英镑，相当于比原价整整便宜了三分之一！",
    45: "而且还有福利，前100单的朋友，我们还会免费再送一个旅行收纳袋。",
    47: "今天晚上我们有三种颜色可以选，第一种是黑色，第二种是银色，还有就是鼠尾草绿。",
    49: "今天晚上所有订单都包邮。",
    50: "下单以后，一般3到5个工作日就能送到。",
    52: "如果你不喜欢，30天之内都可以退货，而且是全额退款。",
    56: "这个价格库存真的有限，大家千万不要犹豫太久哦。",
    58: "先放豆子，再盖上盖子，然后按一下按钮，就搞定了！",
    65: "对的，旅行收纳袋只有前100单才会送哦。",
    # Shorter: lines the English reads quickly.
    3: "今晚我要给大家看个特别棒的好东西。",
    22: "电池可以充电，用USB-C线就能充。",
    29: "千万别用水冲哦，用刷子和干布擦擦就行。",
    35: "经常旅行的话，住酒店、去露营都很合适。",
    55: "我看到订单已经进来了，太感谢了！",
    60: "闻闻，太香了，像在咖啡店一样。",
    61: "这就是我每天都用这台磨豆机的原因。",
    64: "不用，不用装应用，就一个按钮。",
    67: "现在就点黄色购物袋下单吧！",
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def reword(source: list[dict]) -> tuple[list[dict], list[int]]:
    """Apply FIT to the entries. Also return the lines left alone because a person
    had changed their Mandarin."""
    entries, kept = [], []
    for entry in source:
        line_id = entry["line_id"]
        if line_id in FIT:
            if entry[FIELD] == DRAFT[line_id]:
                entry = {**entry, FIELD: FIT[line_id], "needs_review": True}
            else:
                kept.append(line_id)
        entries.append(entry)
    return entries, kept


def synthesize(entries: list[dict], done: dict[str, str]) -> list[int]:
    """Make the wavs that are missing or out of date; return the lines that failed.

    `done` maps line_id (as text) to the Mandarin already in its wav, and is saved
    after every line.
    """
    import soundfile

    from sidecar import tts

    def wav(line_id: int) -> Path:
        return TTS_DIR / f"{line_id}.wav"

    todo = [e for e in entries
            if done.get(str(e["line_id"])) != e[FIELD] or not wav(e["line_id"]).exists()]
    print(f"audio to make: {len(todo)} of {len(entries)} lines")
    if not todo:
        return []
    TTS_DIR.mkdir(parents=True, exist_ok=True)
    engine = tts.CloneTTS(LANG)
    failed = []
    for entry in todo:
        line_id = entry["line_id"]
        wav(line_id).unlink(missing_ok=True)  # never leave a stale line behind
        done.pop(str(line_id), None)
        try:
            # Same seed per line as bench/tts_bench.py, so an unchanged line sounds as in out/tts_zh/.
            speech = engine.synthesize(entry[FIELD], seed=tts.SEED + line_id)
        except ValueError as error:
            failed.append(line_id)
            print(f"line {line_id} failed: {error}")
            continue
        soundfile.write(wav(line_id), speech.clamp(-1, 1).numpy(), engine.sample_rate, subtype="PCM_16")
        done[str(line_id)] = entry[FIELD]
        update_manifest(audio=done)
    return failed


def load_manifest() -> dict:
    return read_json(MANIFEST) if MANIFEST.exists() else {}


def update_manifest(**values) -> None:
    write_json(MANIFEST, {**load_manifest(), **values})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--audio-only", action="store_true",
                        help="keep out/script_zh_fit.json and only make its audio")
    parser.add_argument("--force", action="store_true", help="discard hand edits of out/script_zh_fit.json")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    if args.audio_only:
        entries = read_json(OUT_PATH)
    else:
        if not SOURCE.exists():
            print(f"{SOURCE} not found (run python tools/make_script_zh.py)")
            return 1
        entries, kept = reword(read_json(SOURCE))
        edited = OUT_PATH.exists() and read_json(OUT_PATH) not in (entries, load_manifest().get("script"))
        if edited and not args.force:
            print(f"{OUT_PATH} was edited by hand; not overwriting (use --audio-only or --force)")
            return 1
        write_json(OUT_PATH, entries)
        update_manifest(script=entries)
        changed = sum(e[FIELD] == FIT.get(e["line_id"]) for e in entries)
        print(f"wrote {OUT_PATH}: {changed} lines reworded")
        if kept:
            print(f"changed by a person in {SOURCE.name}, so not reworded: {kept}")

    failed = synthesize(entries, load_manifest().get("audio", {}))
    print(f"failures={len(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
