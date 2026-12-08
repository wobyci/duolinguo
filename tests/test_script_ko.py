"""Checks out/script_ko.json (made by tools/make_script_ko.py) against the English script."""

import json
import re
from collections import Counter

import pytest

from sidecar.script_follower import OUT_DIR, load_script


def numbers(text: str) -> Counter:
    """Whole numbers and decimals in the text, so "20" is not found inside "420"."""
    return Counter(re.findall(r"\d+(?:[.,]\d+)*", text))


@pytest.fixture(scope="module")
def entries() -> list[dict]:
    return json.loads((OUT_DIR / "script_ko.json").read_text(encoding="utf-8"))


def test_one_entry_per_english_line(entries):
    script = load_script()
    assert [e["line_id"] for e in entries] == list(script)
    for entry in entries:
        assert entry["en"] == script[entry["line_id"]]
        assert isinstance(entry["needs_review"], bool)


def test_korean_not_empty(entries):
    for entry in entries:
        assert re.search("[가-힣]", entry["ko"]), f"line {entry['line_id']}: no Korean text"


def test_numbers_kept(entries):
    for entry in entries:
        missing = numbers(entry["en"]) - numbers(entry["ko"])
        assert not missing, f"line {entry['line_id']}: numbers missing from ko: {dict(missing)}"
