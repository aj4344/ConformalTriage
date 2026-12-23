"""README.md and report.tex agree with the stored results."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import audit  # noqa: E402


def test_documents_match_results() -> None:
    assert audit.check_documents() == []


def test_audit_rejects_untraced_and_wrong_numerals() -> None:
    flat = {"a.rows": 2126, "a.alpha": 0.1}
    keys = {"2,126": "a.rows", "0.90": "1 - a.alpha", "35": "a.alpha"}
    assert audit._check_typed("doc", "2,126 rows at 0.90, item 1", keys, {"1"}, flat) == []
    assert len(audit._check_typed("doc", "0.744 of cases", keys, set(), flat)) == 1
    assert len(audit._check_typed("doc", "35 percent", keys, set(), flat)) == 1


@pytest.mark.parametrize(("numeral", "value", "expected"), [
    ("0.744", 0.74381, True), ("74.4", 0.74381, True), ("0.745", 0.74381, False),
    ("1,000", 1000, True), ("49", 49, True), ("50", 49, False),
])
def test_match_uses_printed_precision(numeral: str, value: float, expected: bool) -> None:
    assert audit._matches(numeral, value) is expected
