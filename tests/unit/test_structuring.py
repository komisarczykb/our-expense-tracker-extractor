"""Tests for stage 6 — structuring, the parser registry, and field extraction."""

from __future__ import annotations

from datetime import date

from expense_ocr.parsers.base import ParserRegistry
from expense_ocr.parsers.generic import GenericReceiptParser
from expense_ocr.pipeline.draft import ItemDraft
from expense_ocr.pipeline.layout import reconstruct_layout
from expense_ocr.pipeline.normalization import normalize_document
from expense_ocr.pipeline.structuring import structure
from expense_ocr.pipeline.types import BBox, Token


def _tok(text: str, x: int, y: int, w: int = 46, h: int = 10) -> Token:
    return Token(text=text, score=1.0, bbox=BBox.from_rect(x, y, x + w, y + h), page_index=0)


def _receipt_tokens() -> list[Token]:
    return [
        _tok("Sklep Testowy", 10, 5, w=110),
        _tok("NIP 1234563224", 10, 18, w=120),
        _tok("01.07.2026", 10, 30, w=80),
        # column header
        _tok("Nazwa", 10, 45), _tok("Ilosc", 300, 45), _tok("Cena", 400, 45),
        _tok("Wartosc", 500, 45), _tok("PTU", 580, 45),
        # items
        _tok("Mleko", 10, 65), _tok("2", 310, 65), _tok("3,50", 400, 65),
        _tok("7,00", 500, 65), _tok("A", 585, 65),
        _tok("Chleb", 10, 85), _tok("1", 310, 85), _tok("4,20", 400, 85),
        _tok("4,20", 500, 85), _tok("A", 585, 85),
        # PTU legend (below items, has its own header-like row)
        _tok("PTU", 10, 105), _tok("Stawka", 90, 105), _tok("Netto", 220, 105),
        _tok("VAT", 360, 105), _tok("Brutto", 500, 105),
        _tok("A", 10, 120), _tok("23%", 90, 120), _tok("10,56", 220, 120),
        _tok("2,43", 360, 120), _tok("12,99", 500, 120),
        # totals
        _tok("SUMA", 400, 140), _tok("11,20", 500, 140),
    ]


def test_structure_extracts_document_fields() -> None:
    doc = structure(reconstruct_layout([_receipt_tokens()]))
    assert doc.seller_name == "Sklep Testowy"
    assert doc.seller_nip_raw == "1234563224"
    assert doc.issue_date_raw == "01.07.2026"
    assert doc.document_type == "receipt"
    assert doc.price_basis == "gross"
    assert doc.total_raw == "11,20"
    assert doc.warnings == []  # NIP valid


def test_structure_parses_items_with_resolved_vat_rate() -> None:
    doc = structure(reconstruct_layout([_receipt_tokens()]))
    assert len(doc.items) == 2
    item = doc.items[0]
    assert item.name == "Mleko"
    assert item.raw == {"quantity": "2", "unit_price": "3,50", "line_total": "7,00"}
    assert item.vat_letter == "A"
    assert item.vat_rate == "23"  # resolved from the parsed legend, not hardcoded

    assert doc.items[1].name == "Chleb"
    assert doc.items[1].raw["line_total"] == "4,20"


def test_structure_captures_vat_legend() -> None:
    doc = structure(reconstruct_layout([_receipt_tokens()]))
    assert "A" in doc.vat_legend
    assert doc.vat_legend["A"].rate == "23"
    assert doc.vat_legend["A"].gross_raw == "12,99"


def test_structure_flags_missing_nip() -> None:
    tokens = [t for t in _receipt_tokens() if "NIP" not in t.text]
    doc = structure(reconstruct_layout([tokens]))
    assert doc.seller_nip_raw is None
    assert any(w["code"] == "MISSING_NIP" for w in doc.warnings)


def test_structure_extracts_iso_date() -> None:
    # ISO dates (common on this receipt photo) must survive to a typed date.
    tokens = [
        _tok("Sklep Testowy", 10, 5, w=110),
        _tok("NIP 1234563224", 10, 18, w=120),
        _tok("2019-03-15", 10, 30, w=80),
        _tok("Nazwa", 10, 45), _tok("Wartosc", 500, 45),
        _tok("Mleko", 10, 65), _tok("7,00", 500, 65),
        _tok("SUMA", 400, 110), _tok("7,00", 500, 110),
    ]
    doc = normalize_document(structure(reconstruct_layout([tokens])))
    assert doc.issue_date == date(2019, 3, 15)


class _FakeParser:
    def __init__(self, nip_keys: set[str]):
        self.nip_keys = nip_keys

    def parse_items(self, layout, legend):  # noqa: ANN001
        return [ItemDraft(name="FAKE")]


def test_registry_falls_back_to_generic_and_matches_nip() -> None:
    generic = GenericReceiptParser()
    reg = ParserRegistry(generic)
    assert reg.for_nip(None) is generic
    assert reg.for_nip("0000000000") is generic  # not registered

    fake = _FakeParser({"1111111111"})
    reg.register(fake)
    assert reg.for_nip("1111111111") is fake
    assert reg.for_nip("2222222222") is generic
