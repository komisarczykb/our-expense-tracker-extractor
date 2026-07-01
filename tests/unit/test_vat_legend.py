"""Tests for the PTU/VAT legend parser."""

from __future__ import annotations

from expense_ocr.parsers.vat_legend import parse_vat_legend
from expense_ocr.pipeline.layout import Cell, Row
from expense_ocr.pipeline.types import BBox


def _row(texts: list[str], y: int = 0) -> Row:
    cells = []
    x = 0
    for t in texts:
        cells.append(Cell(text=t, score=1.0, bbox=BBox.from_rect(x, y, x + 30, y + 10)))
        x += 40
    return Row(page_index=0, cells=cells, y_top=y, y_bottom=y + 10)


def test_parses_standard_legend_rows() -> None:
    rows = [
        _row(["A", "23%", "10,56", "2,43", "12,99"]),
        _row(["B", "8%", "5,00", "0,40", "5,40"]),
    ]
    legend = parse_vat_legend(rows)
    assert legend["A"].rate == "23"
    assert legend["A"].net_raw == "10,56"
    assert legend["A"].vat_raw == "2,43"
    assert legend["A"].gross_raw == "12,99"
    assert legend["B"].rate == "8"
    assert legend["B"].gross_raw == "5,40"


def test_parses_exempt_and_not_applicable_rates() -> None:
    rows = [
        _row(["D", "zw", "0,00", "0,00", "0,00"]),
        _row(["E", "np", "1,00", "0,00", "1,00"]),
    ]
    legend = parse_vat_legend(rows)
    assert legend["D"].rate == "zw"
    assert legend["E"].rate == "np"


def test_returns_empty_when_no_legend_rows() -> None:
    rows = [
        _row(["Mleko", "2", "3,50", "7,00", "A"]),  # an item row, not legend
        _row(["SUMA", "11,20"]),
    ]
    assert parse_vat_legend(rows) == {}
