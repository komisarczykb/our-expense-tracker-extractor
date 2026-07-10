"""Stage 5 — Layout reconstruction.

Turns a flat stream of :class:`~expense_ocr.pipeline.types.Token` objects
(produced identically by the text-layer route or OCR) into structured rows:

1. cluster tokens into rows by vertical overlap,
2. order each row's cells left-to-right,
3. classify rows (header / item / totals / other) from Polish keywords,
4. isolate the item region between the header and the totals,
5. split each item row into named columns (header-anchored, with a
   numeric-heuristic fallback for header-less documents).

Output is a :class:`LayoutResult` consumed by the structuring stage.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum

from .types import BBox, Token

# Canonical column keys.
NAME = "name"
QTY = "quantity"
UNIT = "unit"
UNIT_PRICE = "unit_price"
LINE_TOTAL = "line_total"
VAT_LETTER = "vat_letter"


class RowKind(StrEnum):
    HEADER = "header"
    ITEM = "item"
    TOTALS = "totals"
    OTHER = "other"


@dataclass
class Cell:
    text: str
    score: float
    bbox: BBox


@dataclass
class Row:
    page_index: int
    cells: list[Cell]
    y_top: float
    y_bottom: float
    kind: RowKind = RowKind.OTHER
    columns: dict[str, Cell] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return " ".join(c.text for c in self.cells)


@dataclass
class LayoutResult:
    rows: list[Row]
    header_row: Row | None = None
    item_rows: list[Row] = field(default_factory=list)
    totals_rows: list[Row] = field(default_factory=list)


# ---- diacritic folding + keyword maps ----------------------------------------

_PL_MAP = str.maketrans("ąćęłńóśżźĄĆĘŁŃÓŚŻŹ", "acelnoszzACELNOSZZ")

# header keyword -> canonical column
_KW_TO_COLUMN = {
    "nazwa": NAME, "nazwe": NAME, "produkt": NAME, "towar": NAME, "art": NAME,
    "ilosc": QTY, "il": QTY, "liczba": QTY, "szt": QTY,
    "jm": UNIT, "j": UNIT, "jedn": UNIT, "opakowanie": UNIT, "opak": UNIT,
    "cena": UNIT_PRICE, "cj": UNIT_PRICE, "cenajedn": UNIT_PRICE, "cenajm": UNIT_PRICE,
    "wartosc": LINE_TOTAL, "wart": LINE_TOTAL, "kwota": LINE_TOTAL,
    "brutto": LINE_TOTAL, "netto": LINE_TOTAL,
    "ptu": VAT_LETTER, "vat": VAT_LETTER, "stawka": VAT_LETTER, "staw": VAT_LETTER,
}

_TOTALS_KEYWORDS = ("suma", "razem", "zapla", "nalezno")

# Footer rows that describe the PTU legend SUMMARY (rate totals), not products.
# Receipts without a SUMA line rely on these to bound the item region.
# "ptu"/"kwota" are anchored on word boundaries: a product whose OCR-mangled
# name contains those as substrings (e.g. "Kapot") must NOT truncate the item
# region. The remaining tokens are unambiguous and kept as plain substrings.
_LEGEND_SUMMARY_RE = re.compile(
    r"\b(?:sprzedaz|opodatkowan|naleznosc|podatek)\b|(?:\bptu\b|\bkwota\b)",
    re.IGNORECASE,
)
# A document-number line ("Paragon nr 12345") — never a product.
_DOCNUM_RE = re.compile(r"(?:paragon|faktura|fakt|nr|dokument)\b", re.IGNORECASE)

_NUM_RE = re.compile(r"^\d[\d.,\s]*$")
# A decimal price cell: digit + decimal sep + 1-3 digits (e.g. "10,00", "3.57",
# "24,000"). Rejects bare integers ("16"), labels, and long digit runs like a
# NIP. Used to tell a priced product row from a label/integer row such as a
# document-number line.
_MONEY_RE = re.compile(r"\d[.,]\d{1,3}")


def _deascii(s: str) -> str:
    return s.translate(_PL_MAP)


def _keywords(text: str) -> list[str]:
    cleaned = _deascii(text.lower()).replace(".", "")
    return re.findall(r"\w+", cleaned)


def _is_numberish(text: str) -> bool:
    return bool(_NUM_RE.match(text.strip()))


def _is_money_like(text: str) -> bool:
    """True if the cell contains a decimal price pattern (``10,00``, ``3.57``)."""
    return bool(_MONEY_RE.search(text))


def _is_vat_letter(text: str) -> bool:
    t = text.strip()
    return len(t) == 1 and t.isalpha()


# ---- public API --------------------------------------------------------------


def reconstruct_layout(pages: list[list[Token]]) -> LayoutResult:
    rows: list[Row] = []
    for page_index, tokens in enumerate(pages):
        rows.extend(_cluster_rows(tokens, page_index))
    _classify_rows(rows)
    _assign_columns(rows)
    return LayoutResult(
        rows=rows,
        header_row=next((r for r in rows if r.kind is RowKind.HEADER), None),
        item_rows=[r for r in rows if r.kind is RowKind.ITEM],
        totals_rows=[r for r in rows if r.kind is RowKind.TOTALS],
    )


# ---- row clustering ----------------------------------------------------------


def _cluster_rows(tokens: list[Token], page_index: int) -> list[Row]:
    clusters: list[dict] = []  # {cells, y_top, y_bottom}
    for t in sorted(tokens, key=lambda tok: (tok.bbox.y0, tok.bbox.x0)):
        best_idx, best_frac = -1, 0.0
        for i, cl in enumerate(clusters):
            frac = _v_overlap_frac(t.bbox, cl["y_top"], cl["y_bottom"])
            if frac > best_frac:
                best_idx, best_frac = i, frac
        if best_idx >= 0 and best_frac >= 0.5:
            cl = clusters[best_idx]
            cl["cells"].append(_to_cell(t))
            cl["y_top"] = min(cl["y_top"], t.bbox.y0)
            cl["y_bottom"] = max(cl["y_bottom"], t.bbox.y1)
        else:
            clusters.append(
                {"cells": [_to_cell(t)], "y_top": t.bbox.y0, "y_bottom": t.bbox.y1}
            )
    rows = []
    for cl in clusters:
        cells = sorted(cl["cells"], key=lambda c: c.bbox.x0)
        rows.append(
            Row(
                page_index=page_index,
                cells=cells,
                y_top=cl["y_top"],
                y_bottom=cl["y_bottom"],
            )
        )
    return sorted(rows, key=lambda r: (r.page_index, r.y_top))


def _to_cell(t: Token) -> Cell:
    return Cell(text=t.text, score=t.score, bbox=t.bbox)


def _v_overlap_frac(bbox: BBox, y_top: float, y_bottom: float) -> float:
    overlap = max(0.0, min(bbox.y1, y_bottom) - max(bbox.y0, y_top))
    span = min(bbox.height or 1.0, (y_bottom - y_top) or 1.0)
    return overlap / span


# ---- classification ----------------------------------------------------------


def _classify_rows(rows: list[Row]) -> None:
    for row in rows:
        kws = _keywords(row.text)
        cols = {_KW_TO_COLUMN.get(k) for k in kws}
        cols.discard(None)
        if len(cols) >= 2:
            row.kind = RowKind.HEADER
        elif any(k in _deascii(row.text.lower()) for k in _TOTALS_KEYWORDS):
            row.kind = RowKind.TOTALS
        else:
            row.kind = RowKind.OTHER

    # Column header = the FIRST header-like row. The PTU legend table below the
    # items also has a header-like row; using the first header anchors the item
    # region correctly.
    header_idx = next((i for i, r in enumerate(rows) if r.kind is RowKind.HEADER), -1)
    # Region start: just after the header. When no column header is detected
    # (common on OCR'd photos where "PARAGON FISKALNY" OCRs to a single garbled
    # token), anchor the region at the first row with a money-like cell so
    # header-area rows (seller / NIP / document-number) are never swept in.
    region_start = header_idx + 1
    if header_idx < 0:
        region_start = next(
            (i for i, r in enumerate(rows) if any(_is_money_like(c.text) for c in r.cells)),
            region_start,
        )
    # Item region is bounded by the FIRST totals row OR the first PTU-legend row
    # (legend summary / legend data) after the header — whichever comes first.
    # Footers that print a PTU summary without a SUMA line used to let legend
    # rows leak in as items.
    item_end = len(rows)
    for i in range(region_start, len(rows)):
        row = rows[i]
        if (
            row.kind is RowKind.TOTALS
            or _is_legend_data_row(row)
            or _is_legend_summary_row(row)
        ):
            item_end = i
            break
    for i in range(region_start, item_end):
        row = rows[i]
        if (
            _is_legend_data_row(row)
            or _is_legend_summary_row(row)
            or _is_doc_number_row(row)
        ):
            continue
        # A row is an ITEM only if it looks like a priced product: at least one
        # money-like cell, OR two+ numberish cells (a qty+total item whose total
        # OCR'd as a bare integer). This excludes label/integer rows such as a
        # document-number line ("Numer dokumentu 16") that slip past the
        # doc-number regex when the keyword is OCR-garbled.
        if any(_is_money_like(c.text) for c in row.cells) or (
            sum(1 for c in row.cells if _is_numberish(c.text)) >= 2
        ):
            row.kind = RowKind.ITEM


def _is_legend_data_row(row: Row) -> bool:
    """A PTU legend data row: single-letter first cell plus a rate token."""
    if not row.cells:
        return False
    first = row.cells[0].text.strip()
    if not (len(first) == 1 and first.isalpha()):
        return False
    low = _deascii(row.text.lower())
    return "%" in row.text or "zw" in low or "np" in low


def _is_legend_summary_row(row: Row) -> bool:
    """A PTU legend SUMMARY row (rate totals), e.g. "Sprzedaz opodatkowana A 10,56".

    These belong to the footer legend, not the item list. "ptu"/"kwota" are
    matched on word boundaries so a product name containing them as substrings
    (e.g. "Kapot") does not falsely bound the item region.
    """
    return bool(_LEGEND_SUMMARY_RE.search(_deascii(row.text.lower())))


def _is_doc_number_row(row: Row) -> bool:
    """A document-number line ("Paragon nr 12345") — never a product."""
    if any(_is_money_like(c.text) for c in row.cells):
        return False  # a priced row is an item, not a doc-number line
    return bool(_DOCNUM_RE.search(row.text)) and any(ch.isdigit() for ch in row.text)


# ---- column assignment -------------------------------------------------------


def _assign_columns(rows: list[Row]) -> None:
    header = next((r for r in rows if r.kind is RowKind.HEADER), None)
    anchors = _header_anchors(header) if header and len(header.cells) >= 3 else []
    for row in rows:
        if row.kind is RowKind.ITEM:
            if anchors:
                _assign_by_anchors(row, anchors)
            else:
                _assign_by_heuristic(row)


def _header_anchors(header: Row) -> list[tuple[str, float]]:
    """(canonical_column, cx) for recognized header cells, ordered by x."""
    anchors: list[tuple[str, float]] = []
    seen: set[str] = set()
    for cell in sorted(header.cells, key=lambda c: c.bbox.cx):
        for kw in _keywords(cell.text):
            col = _KW_TO_COLUMN.get(kw)
            if col and col not in seen:
                seen.add(col)
                anchors.append((col, cell.bbox.cx))
                break
    return anchors


def _assign_by_anchors(row: Row, anchors: list[tuple[str, float]]) -> None:
    name_anchor = next((cx for col, cx in anchors if col == NAME), None)
    numeric_min = min((cx for col, cx in anchors if col != NAME), default=float("inf"))
    buckets: dict[str, list[Cell]] = {}
    for cell in sorted(row.cells, key=lambda c: c.bbox.cx):
        if name_anchor is not None:
            # NAME is an explicit anchor -> assign every cell to its nearest column
            col = min(anchors, key=lambda a: abs(a[1] - cell.bbox.cx))[0]
        elif cell.bbox.cx < numeric_min:
            # no NAME anchor: anything left of the first numeric column is the name
            col = NAME
        else:
            col = min(anchors, key=lambda a: abs(a[1] - cell.bbox.cx))[0]
        buckets.setdefault(col, []).append(cell)
    _finalize_columns(row, buckets)


def _assign_by_heuristic(row: Row) -> None:
    cells = sorted(row.cells, key=lambda c: c.bbox.cx)
    # trailing single-letter cell -> VAT letter
    vat = cells.pop() if cells and _is_vat_letter(cells[-1].text) else None
    numerics = [c for c in cells if _is_numberish(c.text)]
    first_num_x = min((c.bbox.x0 for c in numerics), default=float("inf"))

    buckets: dict[str, list[Cell]] = {}
    name_cells = [c for c in cells if c.bbox.x0 < first_num_x and not _is_numberish(c.text)]
    if name_cells:
        buckets[NAME] = name_cells
    # Assign numerics to slots by count: 1 -> line_total; 2 -> qty + line_total;
    # 3+ -> qty, unit_price, line_total (extras dropped).
    if len(numerics) == 1:
        buckets[LINE_TOTAL] = [numerics[0]]
    elif len(numerics) == 2:
        buckets[QTY] = [numerics[0]]
        buckets[LINE_TOTAL] = [numerics[1]]
    else:
        for slot, cell in zip((QTY, UNIT_PRICE, LINE_TOTAL), numerics[:3], strict=False):
            buckets[slot] = [cell]
    if vat is not None:
        buckets[VAT_LETTER] = [vat]
    _finalize_columns(row, buckets)


def _finalize_columns(row: Row, buckets: dict[str, list[Cell]]) -> None:
    for col, cells in buckets.items():
        if not cells:
            continue
        if col == NAME and len(cells) > 1:
            row.columns[col] = _merge_cells(cells)
        else:
            row.columns[col] = cells[0]


def _merge_cells(cells: list[Cell]) -> Cell:
    x0 = min(c.bbox.x0 for c in cells)
    y0 = min(c.bbox.y0 for c in cells)
    x1 = max(c.bbox.x1 for c in cells)
    y1 = max(c.bbox.y1 for c in cells)
    text = " ".join(c.text for c in cells)
    score = min((c.score for c in cells), default=1.0)
    return Cell(text=text, score=score, bbox=BBox.from_rect(x0, y0, x1, y1))
