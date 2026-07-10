"""Tests for stage 7 — normalization."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from expense_ocr.pipeline.draft import ItemDraft, ParsedDocument, VatLegendEntry
from expense_ocr.pipeline.normalization import (
    fix_digit_confusions,
    normalize_document,
    normalize_number,
    normalize_text,
    parse_date,
)
from expense_ocr.utils.date import find_date_in_text


def test_fix_digit_confusions() -> None:
    assert fix_digit_confusions("3,5O") == "3,50"
    assert fix_digit_confusions("l2,99") == "12,99"
    assert fix_digit_confusions("SB") == "58"


def test_normalize_number_fixes_ocr_then_parses() -> None:
    assert normalize_number("3,5O") == Decimal("3.50")
    assert normalize_number("O,99") == Decimal("0.99")
    assert normalize_number(None) is None
    assert normalize_number("abc") is None


def test_parse_date_formats() -> None:
    assert parse_date("01.07.2026") == date(2026, 7, 1)
    assert parse_date("1.7.26") == date(2026, 7, 1)
    assert parse_date("not a date") is None
    assert parse_date(None) is None


def test_parse_date_iso_first_regression() -> None:
    # ISO dates must parse as-is (DMY regex alone would misread "2019-03-15").
    assert parse_date("2019-03-15") == date(2019, 3, 15)


def test_parse_date_rejects_out_of_window_year() -> None:
    assert parse_date("01.07.1890") is None  # before 1995 sanity floor


def test_find_date_in_text_prefers_iso() -> None:
    assert find_date_in_text("Data: 2019-03-15 foo") == "2019-03-15"
    assert find_date_in_text("brak daty") is None


def test_normalize_text_collapses_whitespace_keeps_digits() -> None:
    assert normalize_text("  Mleko   2% ") == "Mleko 2%"
    assert normalize_text(None) is None


def test_normalize_document_fills_typed_fields() -> None:
    doc = ParsedDocument(
        seller_name="  Sklep  ",
        seller_nip_raw="1234563224",
        issue_date_raw="01.07.2026",
        total_raw="11,2O",        # OCR O instead of 0
        total_net_raw="9,11",
        total_vat_raw="2,O9",     # OCR O instead of 0
        items=[
            ItemDraft(
                name=" Mleko ",
                raw={"quantity": "2", "unit_price": "3,5O", "line_total": "7,OO"},
            )
        ],
        vat_legend={
            "A": VatLegendEntry(
                letter="A", rate="23", net_raw="9,11", vat_raw="2,09", gross_raw="11,20"
            )
        },
    )
    normalize_document(doc)

    assert doc.seller_name == "Sklep"
    assert doc.issue_date == date(2026, 7, 1)
    assert doc.total == Decimal("11.20")
    assert doc.total_vat == Decimal("2.09")

    item = doc.items[0]
    assert item.name == "Mleko"
    assert item.quantity == Decimal("2")
    assert item.unit_price == Decimal("3.50")
    assert item.line_total == Decimal("7.00")

    assert doc.vat_legend["A"].gross == Decimal("11.20")
    assert doc.vat_legend["A"].vat == Decimal("2.09")
