"""Tests for stage 8 — validation and self-correction."""

from __future__ import annotations

from decimal import Decimal

from expense_ocr.pipeline.draft import ItemDraft, ParsedDocument, VatLegendEntry
from expense_ocr.pipeline.validation import validate

D = Decimal


def _item(qty=None, price=None, total=None, conf=0.8, name="X") -> ItemDraft:
    return ItemDraft(name=name, quantity=qty, unit_price=price, line_total=total, confidence=conf)


def _doc(items, **kw) -> ParsedDocument:
    return ParsedDocument(items=list(items), **kw)


def _codes(item_or_doc) -> list[str]:
    ws = item_or_doc.warnings if isinstance(item_or_doc, ParsedDocument) else item_or_doc.warnings
    return [w["code"] for w in ws]


def test_corrects_missing_line_total() -> None:
    item = _item(qty=D("2"), price=D("3.50"))
    validate(_doc([item]))
    assert item.line_total == D("7.00")
    assert item.confidence == 0.9
    assert item.fields_confidence["line_total"] == 0.9


def test_corrects_missing_unit_price() -> None:
    item = _item(qty=D("2"), total=D("7.00"))
    validate(_doc([item]))
    assert item.unit_price == D("3.50")


def test_corrects_missing_quantity() -> None:
    item = _item(price=D("3.50"), total=D("7.00"))
    validate(_doc([item]))
    assert item.quantity == D("2.000")


def test_consistent_item_no_warning() -> None:
    item = _item(qty=D("2"), price=D("3.50"), total=D("7.00"))
    validate(_doc([item]))
    assert item.warnings == []
    assert item.confidence == 0.8  # unchanged


def test_single_digit_misread_in_total_is_corrected() -> None:
    item = _item(qty=D("2"), price=D("3.50"), total=D("7.60"))  # 7.60 vs product 7.00
    validate(_doc([item]))
    assert item.line_total == D("7.00")
    assert "LINE_TOTAL_MISMATCH" not in _codes(item)


def test_large_mismatch_flagged_not_overridden() -> None:
    item = _item(qty=D("2"), price=D("3.50"), total=D("70.00"))  # wildly off
    validate(_doc([item]))
    assert item.line_total == D("70.00")  # left in place
    assert "LINE_TOTAL_MISMATCH" in _codes(item)
    assert item.confidence == 0.5


def test_missing_values_flagged() -> None:
    item = _item(qty=D("2"))  # only one of three
    validate(_doc([item]))
    assert "MISSING_VALUES" in _codes(item)
    assert item.confidence == 0.5


def test_sum_mismatch_against_suma() -> None:
    doc = _doc([_item(total=D("7.00")), _item(total=D("4.00"))], total=D("12.00"))
    validate(doc)
    assert doc.subtotal == D("11.00")
    assert "SUM_MISMATCH" in _codes(doc)


def test_legend_net_vat_gross_checked() -> None:
    doc = _doc([], vat_legend={
        "A": VatLegendEntry(letter="A", rate="23", net=D("9.00"), vat=D("2.00"), gross=D("12.00"))
    })
    validate(doc)  # 9 + 2 != 12
    assert "VAT_SUM_MISMATCH" in _codes(doc)
