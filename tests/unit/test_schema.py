"""Tests for the Pydantic response/request contract — the wire surface."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from expense_ocr.schema import (
    BBox,
    DocumentMeta,
    DocumentTotals,
    ExtractRequest,
    ExtractResponse,
    LineItem,
    ProcessingInfo,
    Seller,
    VatSummaryEntry,
    Warning,
)


def _sample_response() -> ExtractResponse:
    return ExtractResponse(
        document=DocumentMeta(
            document_type="receipt",
            doc_number="PAR/001",
            issue_date=date(2026, 7, 1),
            currency="PLN",
            price_basis="gross",
        ),
        seller=Seller(name="Sklep Przykladowy Sp. z o.o.", nip="1234563224", address="ul. Testowa 1"),
        totals=DocumentTotals(total=Decimal("12.99"), subtotal=Decimal("12.99"), currency="PLN"),
        vat_summary=[
            VatSummaryEntry(rate="23", letter="A", net=Decimal("10.56"), vat=Decimal("2.43"), gross=Decimal("12.99"))
        ],
        line_items=[
            LineItem(
                name="Woda mineralna 1.5l",
                quantity=Decimal("2"),
                unit="szt",
                unit_price=Decimal("3.50"),
                line_total=Decimal("7.00"),
                vat_rate="23",
                vat_letter="A",
                confidence=0.95,
                bbox=BBox(points=[[10, 20], [30, 20], [30, 25], [10, 25]]),
            )
        ],
        confidence=0.93,
        warnings=[Warning(code="LOW_CONFIDENCE", message="row 1 fuzzy", location="line_items[0]")],
        processing=ProcessingInfo(
            route="ocr", engine="rapidocr", ocr_model="PP-OCRv4", dpi=300, page_count=1
        ),
    )


def test_response_round_trips_through_json() -> None:
    resp = _sample_response()
    blob = resp.model_dump_json()
    restored = ExtractResponse.model_validate_json(blob)
    assert restored.schema_version == "1.0"
    assert restored.totals.total == Decimal("12.99")
    assert restored.line_items[0].quantity == Decimal("2")
    assert restored.vat_summary[0].letter == "A"


def test_decimal_money_serializes_as_json_string() -> None:
    """Money travels as a JSON string (lossless, BigDecimal-friendly on the Java side)."""
    import json

    blob = _sample_response().model_dump_json()
    parsed = json.loads(blob)
    assert parsed["totals"]["total"] == "12.99"
    assert isinstance(parsed["totals"]["total"], str)


def test_defaults_match_contract() -> None:
    item = LineItem(name="x", confidence=0.5)
    assert item.warnings == []
    meta = DocumentMeta()
    assert meta.currency == "PLN"
    assert meta.document_type == "unknown"
    assert meta.price_basis == "unknown"


def test_confidence_bounds_enforced() -> None:
    with pytest.raises(ValidationError):
        LineItem(name="x", confidence=1.5)
    with pytest.raises(ValidationError):
        ExtractResponse(
            document=DocumentMeta(),
            seller=Seller(),
            totals=DocumentTotals(),
            vat_summary=[],
            line_items=[],
            confidence=-0.1,
            processing=ProcessingInfo(route="ocr", engine="rapidocr", page_count=1),
        )


def test_bbox_requires_four_xy_points() -> None:
    BBox(points=[[0, 0], [1, 0], [1, 1], [0, 1]])  # ok
    with pytest.raises(ValidationError):
        BBox(points=[[0, 0], [1, 1]])
    with pytest.raises(ValidationError):
        BBox(points=[[0], [1], [1], [0]])


def test_extract_request_strips_and_rejects_empty_key() -> None:
    req = ExtractRequest(key="  invoices/2026/001.pdf  ")
    assert req.key == "invoices/2026/001.pdf"
    with pytest.raises(ValidationError):
        ExtractRequest(key="   ")
    with pytest.raises(ValidationError):
        ExtractRequest(key="x" * 1025)
    assert ExtractRequest().key is None
