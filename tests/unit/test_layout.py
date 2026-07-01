"""Tests for stage 5 — layout reconstruction."""

from __future__ import annotations

from expense_ocr.pipeline.layout import (
    LINE_TOTAL,
    NAME,
    QTY,
    UNIT_PRICE,
    VAT_LETTER,
    RowKind,
    reconstruct_layout,
)
from expense_ocr.pipeline.types import BBox, Token


def _tok(text: str, x: int, y: int, w: int = 46, h: int = 10, page: int = 0) -> Token:
    return Token(text=text, score=1.0, bbox=BBox.from_rect(x, y, x + w, y + h), page_index=page)


def _receipt_tokens() -> list[Token]:
    return [
        # header
        _tok("Nazwa", 10, 10), _tok("Ilosc", 300, 10), _tok("Cena", 400, 10),
        _tok("Wartosc", 500, 10), _tok("PTU", 580, 10),
        # item 1
        _tok("Mleko", 10, 40), _tok("2", 310, 40), _tok("3,50", 400, 40),
        _tok("7,00", 500, 40), _tok("A", 585, 40),
        # item 2
        _tok("Chleb", 10, 70), _tok("1", 310, 70), _tok("4,20", 400, 70),
        _tok("4,20", 500, 70), _tok("A", 585, 70),
        # totals
        _tok("SUMA", 400, 110), _tok("11,20", 500, 110),
    ]


def test_classifies_header_items_and_totals() -> None:
    result = reconstruct_layout([_receipt_tokens()])
    assert result.header_row is not None
    assert result.header_row.kind is RowKind.HEADER
    assert len(result.item_rows) == 2
    assert all(r.kind is RowKind.ITEM for r in result.item_rows)
    assert len(result.totals_rows) == 1


def test_header_anchored_column_assignment() -> None:
    result = reconstruct_layout([_receipt_tokens()])
    row = result.item_rows[0]
    assert row.columns[NAME].text == "Mleko"
    assert row.columns[QTY].text == "2"
    assert row.columns[UNIT_PRICE].text == "3,50"
    assert row.columns[LINE_TOTAL].text == "7,00"
    assert row.columns[VAT_LETTER].text == "A"

    row2 = result.item_rows[1]
    assert row2.columns[NAME].text == "Chleb"
    assert row2.columns[LINE_TOTAL].text == "4,20"


def test_multi_cell_name_is_joined() -> None:
    tokens = [
        _tok("Nazwa", 10, 10), _tok("Ilosc", 300, 10), _tok("Wartosc", 500, 10),
        _tok("Mleko", 10, 40), _tok("2%", 60, 40), _tok("7,00", 500, 40),
    ]
    row = reconstruct_layout([tokens]).item_rows[0]
    assert row.columns[NAME].text == "Mleko 2%"
    assert row.columns[LINE_TOTAL].text == "7,00"


def test_clustering_groups_same_y_separates_different_y() -> None:
    tokens = [_tok("A", 10, 10), _tok("B", 100, 12), _tok("C", 10, 50)]
    result = reconstruct_layout([tokens])
    assert len(result.rows) == 2
    assert len(result.rows[0].cells) == 2  # A, B on the same line
    assert result.rows[0].cells[0].text == "A"
    assert result.rows[0].cells[1].text == "B"
    assert len(result.rows[1].cells) == 1


def test_heuristic_fallback_without_header() -> None:
    tokens = [
        _tok("Mleko", 10, 40), _tok("2", 300, 40), _tok("3,50", 400, 40),
        _tok("7,00", 500, 40), _tok("A", 585, 40),
        _tok("SUMA", 400, 110), _tok("11,20", 500, 110),
    ]
    row = reconstruct_layout([tokens]).item_rows[0]
    assert row.columns[NAME].text == "Mleko"
    assert row.columns[QTY].text == "2"
    assert row.columns[UNIT_PRICE].text == "3,50"
    assert row.columns[LINE_TOTAL].text == "7,00"
    assert row.columns[VAT_LETTER].text == "A"


def test_single_numeric_row_goes_to_line_total() -> None:
    # name + total only (qty/price omitted)
    tokens = [
        _tok("Nazwa", 10, 10), _tok("Wartosc", 500, 10),
        _tok("Maslo", 10, 40), _tok("9,99", 500, 40),
        _tok("SUMA", 400, 110), _tok("9,99", 500, 110),
    ]
    row = reconstruct_layout([tokens]).item_rows[0]
    assert row.columns[NAME].text == "Maslo"
    assert row.columns[LINE_TOTAL].text == "9,99"
    assert QTY not in row.columns
