"""Tests for the eval harness fixture discovery (no photo needed).

``tests/eval/score.py`` is a script, not a package module, so it is loaded by
path. These tests pin the ``--private`` behaviour: public fixtures always score,
a missing ``private/`` (CI) never crashes, and a temp ``private/`` is included.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_EVAL_SCORE = Path(__file__).resolve().parents[1] / "eval" / "score.py"
_spec = importlib.util.spec_from_file_location("eval_score", _EVAL_SCORE)
score = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
# Register before exec so the module-level @dataclass classes can resolve their
# __module__ via sys.modules (a CPython dataclass requirement).
sys.modules["eval_score"] = score
_spec.loader.exec_module(score)  # type: ignore[union-attr]


def test_discover_fixtures_default_only_public() -> None:
    dirs = score.discover_fixtures(private=False)
    names = [d.name for d in dirs]
    assert "sample_01" in names
    # private samples are excluded by default
    assert all(d.parent != score.PRIVATE for d in dirs)


def test_discover_fixtures_private_absent_no_crash() -> None:
    # private/ does not exist in CI -> still only fixtures/*, no error.
    if score.PRIVATE.is_dir():
        pytest.skip("private/ exists locally; absent-path branch can't be exercised")
    dirs = score.discover_fixtures(private=True)
    assert dirs
    assert all(d.parent != score.PRIVATE for d in dirs)


def test_discover_fixtures_includes_temp_private(monkeypatch, tmp_path) -> None:
    fake_private = tmp_path / "private"
    (fake_private / "real_photo").mkdir(parents=True)
    (fake_private / "real_photo" / "input.jpg").write_bytes(b"x")
    monkeypatch.setattr(score, "PRIVATE", fake_private)

    dirs = score.discover_fixtures(private=True)
    names = [d.name for d in dirs]
    assert "real_photo" in names
    assert "sample_01" in names  # public fixtures still present


# ---- item matching (amount rescue for OCR-garbled names) --------------------


def test_match_items_name_match_still_works() -> None:
    # Born-digital path: identical names match (backwards compatible).
    exp = [{"name": "Mleko", "line_total": "7.00", "quantity": "1"}]
    pred = [{"name": "Mleko", "line_total": "7.00", "quantity": "1"}]
    matches, used = score._match_items(exp, pred)
    assert matches == [(exp[0], pred[0])]
    assert used == [True]


def test_match_items_amount_rescues_garbled_name() -> None:
    # OCR photo: names disagree but the amount matches -> counted as a TP
    # (was a FN/FP pair before the amount rescue).
    exp = [{"name": "Pierwsza pozycja", "line_total": "10.00", "quantity": "1"}]
    pred = [{"name": "1sztx10.00", "line_total": "10.00", "quantity": "1"}]
    matches, used = score._match_items(exp, pred)
    assert matches == [(exp[0], pred[0])]
    assert used == [True]


def test_match_items_neither_name_nor_amount_match_stays_unmatched() -> None:
    exp = [{"name": "Mleko", "line_total": "7.00", "quantity": "1"}]
    pred = [{"name": "Chleb", "line_total": "4.20", "quantity": "1"}]
    matches, used = score._match_items(exp, pred)
    assert matches == [(exp[0], None)]
    assert used == [False]


def test_match_items_amount_rescue_distinguishes_by_total() -> None:
    # Two expected, two predicted, all names garbled, distinct totals: each
    # expected must claim the predicted with the matching amount.
    exp = [
        {"name": "A", "line_total": "10.00", "quantity": "1"},
        {"name": "B", "line_total": "3.57", "quantity": "2"},
    ]
    pred = [
        {"name": "x", "line_total": "3.57", "quantity": "2"},
        {"name": "y", "line_total": "10.00", "quantity": "1"},
    ]
    matches, used = score._match_items(exp, pred)
    assert all(used)
    by_total = {m[0]["line_total"]: m[1]["line_total"] for m in matches}
    assert by_total == {"10.00": "10.00", "3.57": "3.57"}


def test_match_items_amount_rescue_prefers_quantity_match() -> None:
    # Same total on both candidates; the one whose quantity matches wins.
    exp = [{"name": "A", "line_total": "10.00", "quantity": "2"}]
    pred = [
        {"name": "x", "line_total": "10.00", "quantity": "1"},
        {"name": "y", "line_total": "10.00", "quantity": "2"},
    ]
    matches, used = score._match_items(exp, pred)
    assert matches[0][1] is pred[1]
    assert used == [False, True]
