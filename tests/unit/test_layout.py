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


def _legend_footer_tokens(*, suma: bool) -> list[Token]:
    """A receipt whose footer prints a PTU summary legend (no legend DATA row).

    Used to verify legend-summary rows bound the item region even when the
    receipt has no SUMA line.
    """
    toks = [
        # header
        _tok("Nazwa", 10, 10), _tok("Ilosc", 300, 10), _tok("Cena", 400, 10),
        _tok("Wartosc", 500, 10), _tok("PTU", 580, 10),
        # 2 real items
        _tok("Mleko", 10, 40), _tok("2", 310, 40), _tok("3,50", 400, 40),
        _tok("7,00", 500, 40), _tok("A", 585, 40),
        _tok("Chleb", 10, 70), _tok("1", 310, 70), _tok("4,20", 400, 70),
        _tok("4,20", 500, 70), _tok("A", 585, 70),
        # PTU legend SUMMARY footer (rows that previously leaked as items).
        _tok("Sprzedaz opodatkowana A", 10, 110, w=200), _tok("10,56", 500, 110),
        _tok("Sprzedaz opodatkowana B", 10, 125, w=200), _tok("4,20", 500, 125),
        _tok("Kwota PTU A", 10, 140, w=150), _tok("2,43", 500, 140),
        # doc-number line
        _tok("Paragon nr 12345", 10, 160, w=170),
    ]
    if suma:
        toks += [_tok("SUMA", 400, 180), _tok("14,80", 500, 180)]
    return toks


def test_legend_footer_without_suma_does_not_leak_items() -> None:
    result = reconstruct_layout([_legend_footer_tokens(suma=False)])
    assert len(result.item_rows) == 2  # exactly the real items, not 5+
    names = " ".join(r.text for r in result.item_rows)
    assert "Sprzedaz" not in names
    assert "12345" not in names


def test_legend_footer_with_suma_keeps_same_item_count() -> None:
    result = reconstruct_layout([_legend_footer_tokens(suma=True)])
    assert len(result.item_rows) == 2


def test_doc_number_row_is_never_an_item() -> None:
    # A doc-number line placed in the item region must be skipped (defensive).
    tokens = [
        _tok("Nazwa", 10, 10), _tok("Wartosc", 500, 10),
        _tok("Paragon", 10, 40), _tok("nr", 80, 40), _tok("12345", 120, 40),
        _tok("Mleko", 10, 70), _tok("7,00", 500, 70),
        _tok("SUMA", 400, 110), _tok("7,00", 500, 110),
    ]
    result = reconstruct_layout([tokens])
    assert len(result.item_rows) == 1
    assert not any("12345" in r.text for r in result.item_rows)


def test_headerless_receipt_excludes_top_doc_number_row() -> None:
    # Mirrors an OCR'd photo: NO clean column header, a "Numer dokumentu 16"
    # row near the top, three priced items, then a legend-summary footer.
    # The doc-number row must NOT become a 4th item.
    tokens = [
        # top area: seller / NIP / document number
        _tok("IPOS Spolka", 10, 10, w=150),
        _tok("NIP 1182096330", 10, 30, w=150),
        _tok("Numer dokumentu", 10, 50, w=150), _tok("16", 500, 50),
        # garbled PARAGON FISKALNY that does NOT classify as a header
        _tok("PRRRGONFISKRLNY", 10, 70, w=170),
        # 3 priced items
        _tok("Pierwsza", 10, 100, w=120), _tok("10,00", 500, 100),
        _tok("Druga", 10, 130, w=120), _tok("3,57", 500, 130),
        _tok("Trzecia", 10, 160, w=120), _tok("24,00", 500, 160),
        # legend-summary footer
        _tok("Sprzedaz opodatkowana A", 10, 200, w=200), _tok("10,00", 500, 200),
    ]
    result = reconstruct_layout([tokens])
    assert len(result.item_rows) == 3
    assert not any("dokumentu" in r.text.lower() for r in result.item_rows)
    assert not any(c.text == "16" for r in result.item_rows for c in r.cells)


def test_doc_number_row_garbled_keyword_excluded_by_money_criterion() -> None:
    # OCR garble "dokumentu" -> "dokunentu" defeats the _DOCNUM_RE regex
    # (no word boundary), but the money-like item criterion still drops this
    # bare-integer row because "16" is not a decimal price.
    tokens = [
        _tok("Nuer dokunentu", 10, 10, w=150), _tok("16", 500, 10),
        _tok("Mleko", 10, 40), _tok("7,00", 500, 40),
        _tok("SUMA", 400, 80), _tok("7,00", 500, 80),
    ]
    result = reconstruct_layout([tokens])
    assert len(result.item_rows) == 1
    assert "Mleko" in result.item_rows[0].text
    assert not any("dokunentu" in r.text.lower() for r in result.item_rows)


def test_priced_item_with_nr_token_is_not_dropped() -> None:
    # A real priced item whose name contains a standalone "nr" token
    # (e.g. "Ser nr 5 7,00") must classify as ITEM — the doc-number predicate
    # yields to the presence of a money-like cell. Regression for the false
    # drop where such a row was excluded from the item region.
    tokens = [
        # header
        _tok("Nazwa", 10, 10), _tok("Ilosc", 300, 10), _tok("Cena", 400, 10),
        _tok("Wartosc", 500, 10), _tok("PTU", 580, 10),
        # priced item whose name contains " nr "
        _tok("Ser", 10, 40), _tok("nr", 60, 40), _tok("5", 300, 40),
        _tok("7,00", 500, 40), _tok("A", 585, 40),
        # a second real item below it — must also be found
        _tok("Chleb", 10, 70), _tok("1", 310, 70), _tok("4,20", 400, 70),
        _tok("4,20", 500, 70), _tok("A", 585, 70),
        # totals
        _tok("SUMA", 400, 110), _tok("11,20", 500, 110),
    ]
    result = reconstruct_layout([tokens])
    assert len(result.item_rows) == 2
    assert result.item_rows[0].kind is RowKind.ITEM
    assert "Ser" in result.item_rows[0].text
    assert "Chleb" in result.item_rows[1].text


def test_legend_summary_word_boundary_does_not_truncate_items() -> None:
    # An item row whose name contains "ptu" or "kwota" as part of a larger
    # word (e.g. a product "Kapot", or a promo with substring "kwota") must
    # NOT terminate the item region — subsequent real items are still found.
    # The real legend-summary footer rows ("Sprzedaz opodatkowana A",
    # "Kwota PTU A") still match and still bound the region.
    tokens = [
        # header
        _tok("Nazwa", 10, 10), _tok("Ilosc", 300, 10), _tok("Cena", 400, 10),
        _tok("Wartosc", 500, 10), _tok("PTU", 580, 10),
        # item whose name contains "ptu" as a substring of "Kapot"
        _tok("Kapot", 10, 40), _tok("1", 310, 40), _tok("5,00", 400, 40),
        _tok("5,00", 500, 40), _tok("A", 585, 40),
        # a second real item below it — must be found, not dropped
        _tok("Chleb", 10, 70), _tok("1", 310, 70), _tok("4,20", 400, 70),
        _tok("4,20", 500, 70), _tok("A", 585, 70),
        # real legend-summary footer — these DO bound the region
        _tok("Sprzedaz opodatkowana A", 10, 110, w=200), _tok("10,00", 500, 110),
        _tok("Kwota PTU A", 10, 125, w=150), _tok("2,30", 500, 125),
    ]
    result = reconstruct_layout([tokens])
    # both real items found; neither footer row leaked in as an item
    assert len(result.item_rows) == 2
    names = " ".join(r.text for r in result.item_rows)
    assert "Kapot" in names
    assert "Chleb" in names
    assert "Sprzedaz" not in names
    assert "Kwota PTU" not in names
