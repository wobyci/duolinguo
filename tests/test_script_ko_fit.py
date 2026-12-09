"""Checks out/script_ko_fit.json (made by tools/make_script_ko_fit.py).

It gets every check of test_script_ko.py, and must keep the numbers and
Latin-letter product names of out/script_ko.json.
"""

import json
import re

import pytest
from test_script_ko import (  # noqa: F401  (pytest collects the imported tests)
    numbers,
    test_korean_not_empty,
    test_numbers_kept,
    test_one_entry_per_english_line,
)

from sidecar.script_follower import OUT_DIR


def load(name: str) -> list[dict]:
    return json.loads((OUT_DIR / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def entries() -> list[dict]:
    """Used by the imported tests in place of the fixture in test_script_ko."""
    return load("script_ko_fit.json")


def test_numbers_and_names_unchanged(entries):
    for before, after in zip(load("script_ko.json"), entries, strict=True):
        line_id = before["line_id"]
        assert numbers(after["ko"]) == numbers(before["ko"]), f"line {line_id}: numbers changed"
        names = r"[A-Za-z][A-Za-z-]*"
        assert re.findall(names, after["ko"]) == re.findall(names, before["ko"]), f"line {line_id}: names changed"


def test_changed_lines_need_review(entries):
    for before, after in zip(load("script_ko.json"), entries, strict=True):
        if after["ko"] != before["ko"]:
            assert after["needs_review"], f"line {before['line_id']}: changed but not marked for review"
