"""Checks out/script_zh_fit.json (made by tools/make_script_zh_fit.py).

It gets every check of test_script_zh.py, and must keep the numbers and
Latin-letter product names of out/script_zh.json.
"""

import json
import re

import pytest
from test_script_zh import (  # noqa: F401  (pytest collects the imported tests)
    numbers,
    test_brewmate_kept,
    test_chinese_not_empty,
    test_numbers_kept,
    test_one_entry_per_english_line,
    test_prices_in_pounds,
    test_simplified_only,
)

from sidecar.languages import MANDARIN

NAMES = re.compile(r"[A-Za-z][A-Za-z-]*")


def load(path, tool: str) -> list[dict]:
    if not path.exists():
        pytest.fail(f"{path.name} missing: run python {tool}")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def entries() -> list[dict]:
    """Used by the imported tests in place of the fixture in test_script_zh."""
    return load(MANDARIN.paths.script_fit, MANDARIN.fit_tool)


@pytest.fixture(scope="module")
def draft() -> list[dict]:
    return load(MANDARIN.paths.script, "tools/make_script_zh.py")


def test_numbers_and_names_unchanged(entries, draft):
    for before, after in zip(draft, entries, strict=True):
        line_id = before["line_id"]
        assert numbers(after["zh"]) == numbers(before["zh"]), f"line {line_id}: numbers changed"
        assert NAMES.findall(after["zh"]) == NAMES.findall(before["zh"]), f"line {line_id}: names changed"


def test_changed_lines_need_review(entries, draft):
    for before, after in zip(draft, entries, strict=True):
        if after["zh"] != before["zh"]:
            assert after["needs_review"], f"line {before['line_id']}: changed but not marked for review"
