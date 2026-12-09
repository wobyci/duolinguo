"""Checks out/script_zh.json (made by tools/make_script_zh.py) against the English script."""

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from sidecar.script_follower import OUT_DIR, load_script

HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
POUNDS = re.compile(r"(?:£\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*pounds?\b)", re.IGNORECASE)


def numbers(text: str) -> Counter:
    """Whole numbers and decimals in the text, so "20" is not found inside "420"."""
    return Counter(re.findall(r"\d+(?:[.,]\d+)*", text))


def prices(text: str) -> Counter:
    """Prices in pounds in the English text: "59.99 pounds" or "£59.99" -> "59.99"."""
    return Counter(a or b for a, b in POUNDS.findall(text))


def zh_prices(text: str) -> Counter:
    """Prices written as <number>英镑 in the Mandarin text, not part of a longer number."""
    return Counter(re.findall(r"(?<![\d.])(\d+(?:\.\d+)?)英镑", text))


def load_entries(name: str) -> list[dict]:
    path = Path(OUT_DIR) / name
    if not path.exists():
        pytest.fail(f"out/{name} missing: run python tools/make_script_zh.py")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def entries() -> list[dict]:
    return load_entries("script_zh.json")


def check_one_entry_per_english_line(entries):
    script = load_script()
    assert [e["line_id"] for e in entries] == list(script)
    for entry in entries:
        assert entry["en"] == script[entry["line_id"]]
        assert isinstance(entry["needs_review"], bool)


def check_chinese_not_empty(entries):
    for entry in entries:
        assert HAN.search(entry["zh"]), f"line {entry['line_id']}: no Chinese characters"


def check_numbers_kept(entries):
    for entry in entries:
        missing = numbers(entry["en"]) - numbers(entry["zh"])
        assert not missing, f"line {entry['line_id']}: numbers missing from zh: {dict(missing)}"


def check_prices_in_pounds(entries):
    found = 0
    for entry in entries:
        want = prices(entry["en"])
        found += sum(want.values())
        missing = want - zh_prices(entry["zh"])
        assert not missing, f"line {entry['line_id']}: prices not written as <number>英镑: {dict(missing)}"
    assert found, "no prices in pounds found in the English script"


def check_brewmate_kept(entries):
    for entry in entries:
        if "BrewMate" in entry["en"]:
            assert "BrewMate" in entry["zh"], f"line {entry['line_id']}: BrewMate not kept"


def check_simplified_only(entries):
    for entry in entries:
        for char in HAN.findall(entry["zh"]):
            try:
                char.encode("gb2312")
            except UnicodeEncodeError:
                raise AssertionError(
                    f"line {entry['line_id']}: {char!r} is not in GB2312 (Traditional or rare)") from None


def test_one_entry_per_english_line(entries):
    check_one_entry_per_english_line(entries)


def test_chinese_not_empty(entries):
    check_chinese_not_empty(entries)


def test_numbers_kept(entries):
    check_numbers_kept(entries)


def test_prices_in_pounds(entries):
    check_prices_in_pounds(entries)


def test_brewmate_kept(entries):
    check_brewmate_kept(entries)


def test_simplified_only(entries):
    check_simplified_only(entries)


def test_checks_catch_mistakes():
    """The checks above fail on lines with a known mistake."""
    good = {"line_id": 1, "en": "It's 39.99 pounds for the BrewMate.", "zh": "BrewMate只要39.99英镑。",
            "needs_review": True}
    for check in (check_chinese_not_empty, check_numbers_kept, check_prices_in_pounds,
                  check_brewmate_kept, check_simplified_only):
        check([good])
    bad = [
        (check_chinese_not_empty, {"zh": "BrewMate 39.99 pounds"}),
        (check_numbers_kept, {"zh": "BrewMate只要三十九点九九英镑。"}),
        (check_prices_in_pounds, {"zh": "BrewMate只要39.99镑。"}),
        (check_prices_in_pounds, {"zh": "BrewMate只要139.99英镑，39.99元。"}),
        (check_brewmate_kept, {"zh": "这款磨豆机只要39.99英镑。"}),
        (check_simplified_only, {"zh": "BrewMate只要39.99英鎊。"}),
    ]
    for check, change in bad:
        with pytest.raises(AssertionError):
            check([{**good, **change}])
