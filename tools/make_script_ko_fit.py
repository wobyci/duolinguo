"""Write the Korean script reworded to fit the English timing, and its audio.

Run:  python tools/make_script_ko_fit.py [--audio-only] [--force]
Then: python bench/fit_bench.py

Reads out/script_ko.json (never writes it) and replaces the lines listed in FIT.
A line that a person has changed in out/script_ko.json is left as they wrote it.
Writes out/script_ko_fit.json and out/tts_ko_fit/<line_id>.wav. Only lines whose
text changed since the last run are synthesized again.

If out/script_ko_fit.json has been edited by hand, the tool will not overwrite it:
use --audio-only to make the audio for the edited file, or --force to discard
the edits.

The rewording is a machine draft (Claude) and needs a Korean review. The wording
was picked by the length of the audio it produced, for one recording of the
broadcaster; another reading speed needs another wording.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import soundfile  # noqa: E402
from make_script_ko import KO as DRAFT  # noqa: E402

from sidecar import audio, tts  # noqa: E402

SOURCE = audio.OUT_DIR / "script_ko.json"
OUT_PATH = audio.OUT_DIR / "script_ko_fit.json"
TTS_DIR = audio.OUT_DIR / "tts_ko_fit"
MANIFEST = TTS_DIR / "manifest.json"

# Line number -> Korean (해요체) that replaces the draft in make_script_ko.py.
FIT = {
    5: "작아서 가방에 쏙, 그런데 대형 머신처럼 갈려요.",
    6: "자, 가까이에서 어떻게 생겼는지 한번 보여드릴게요.",
    10: "한 번 꾹 누르면 분쇄가 시작되고요, 다시 한 번 누르면 그대로 멈춰요.",
    12: "코니컬 버를 쓰면 저렴한 칼날 그라인더보다 훨씬 더 고르게 갈 수 있어요.",
    19: "자, 들어 보세요, 정말 조용하죠. 이른 아침에 쓰셔도 아무도 안 깰 정도예요.",
    21: "큰 머그 한 잔 또는 작은 컵 두 잔이에요.",
    23: "한 번 완전히 충전하면 30번 정도 갈 수 있어요.",
    30: "댓글에 다크 로스트 원두도 갈 수 있냐고 많은 분들이 물어보고 계시네요.",
    32: "향신료도 갈리냐고 물으시네요.",
    33: "후추 맛 안 나게 커피에만 쓰길 권해요.",
    35: "여행 자주 하시면 호텔이나 캠핑에 딱이에요.",
    36: "사무실에선 책상에서 신선한 커피를 즐기세요.",
    39: "커피는요, 갈고 나서 몇 분만 지나도 그 좋은 향이 날아가기 시작해요.",
    40: "그래서 커피를 내리기 바로 직전에 가는 게 아주 큰 차이를 만들어 줘요.",
    42: "이 BrewMate의 원래 정상가는요, 바로 59.99파운드예요.",
    43: "하지만 오늘 밤, 딱 이 라이브 방송 중에만 특별히 39.99파운드에 드려요.",
    44: "자그마치 20파운드 할인이에요. 정상 가격에서 3분의 1이 빠진 거예요.",
    49: "오늘 밤은 전부 무료 배송이에요.",
    51: "그라인더마다 2년 보증이에요.",
    52: "마음에 안 들면 30일 안에 반품하고 전액 환불받을 수 있어요.",
    54: "색상 고르면 몇 초 만에 결제돼요.",
    59: "이제 브루어에 붓고 한 잔 내릴게요.",
    60: "와, 향 정말 좋아요. 카페 같아요.",
    64: "앱은 필요 없고, 버튼 하나예요.",
    67: "노란색 쇼핑백 눌러 지금 사세요.",
    69: "다음에 열리는 라이브 특가 알림을 받아 보고 싶으시면 채널을 팔로우해 주세요.",
    70: "또 만나요, 커피 맛있게 즐기세요.",
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def reword(source: list[dict]) -> tuple[list[dict], list[int]]:
    """Apply FIT to the entries. Also return the lines left alone because a person
    had changed their Korean."""
    entries, kept = [], []
    for entry in source:
        line_id = entry["line_id"]
        if line_id in FIT:
            if entry["ko"] == DRAFT[line_id]:
                entry = {**entry, "ko": FIT[line_id], "needs_review": True}
            else:
                kept.append(line_id)
        entries.append(entry)
    return entries, kept


def synthesize(entries: list[dict], done: dict[str, str]) -> list[int]:
    """Make the wavs that are missing or out of date; return the lines that failed.

    `done` maps line_id (as text) to the Korean already in its wav, and is saved
    after every line.
    """
    def wav(line_id: int) -> Path:
        return TTS_DIR / f"{line_id}.wav"

    todo = [e for e in entries
            if done.get(str(e["line_id"])) != e["ko"] or not wav(e["line_id"]).exists()]
    print(f"audio to make: {len(todo)} of {len(entries)} lines")
    if not todo:
        return []
    TTS_DIR.mkdir(parents=True, exist_ok=True)
    engine = tts.KoreanTTS()
    failed = []
    for entry in todo:
        line_id = entry["line_id"]
        wav(line_id).unlink(missing_ok=True)  # never leave a stale line behind
        done.pop(str(line_id), None)
        try:
            speech = engine.synthesize(entry["ko"], seed=tts.SEED + line_id)
        except ValueError as error:
            failed.append(line_id)
            print(f"line {line_id} failed: {error}")
            continue
        soundfile.write(wav(line_id), speech.clamp(-1, 1).numpy(), engine.sample_rate, subtype="PCM_16")
        done[str(line_id)] = entry["ko"]
        update_manifest(audio=done)
    return failed


def load_manifest() -> dict:
    return read_json(MANIFEST) if MANIFEST.exists() else {}


def update_manifest(**values) -> None:
    write_json(MANIFEST, {**load_manifest(), **values})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--audio-only", action="store_true",
                        help="keep out/script_ko_fit.json and only make its audio")
    parser.add_argument("--force", action="store_true", help="discard hand edits of out/script_ko_fit.json")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    if args.audio_only:
        entries = read_json(OUT_PATH)
    else:
        entries, kept = reword(read_json(SOURCE))
        edited = OUT_PATH.exists() and read_json(OUT_PATH) not in (entries, load_manifest().get("script"))
        if edited and not args.force:
            print(f"{OUT_PATH} was edited by hand; not overwriting (use --audio-only or --force)")
            return 1
        write_json(OUT_PATH, entries)
        update_manifest(script=entries)
        changed = sum(e["ko"] == FIT.get(e["line_id"]) for e in entries)
        print(f"wrote {OUT_PATH}: {changed} lines reworded")
        if kept:
            print(f"changed by a person in {SOURCE.name}, so not reworded: {kept}")

    failed = synthesize(entries, load_manifest().get("audio", {}))
    print(f"failures={len(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
