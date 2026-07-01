"""Generic fallback parser.

Turns the layout's already-split item rows into :class:`ItemDraft` objects:
name / unit / raw numeric strings from the column cells, the PTU letter, and the
rate resolved from the VAT legend (parsed off the receipt, never hardcoded).
"""

from __future__ import annotations

from ..pipeline.draft import ItemDraft, VatLegendEntry
from ..pipeline.layout import LINE_TOTAL, NAME, QTY, UNIT, UNIT_PRICE, VAT_LETTER, LayoutResult

_NUMERIC_RAW_KEYS = (QTY, UNIT_PRICE, LINE_TOTAL)


class GenericReceiptParser:
    """Fallback parser used when no shop-specific parser matches the NIP."""

    nip_keys: set[str] = set()

    def parse_items(
        self, layout: LayoutResult, legend: dict[str, VatLegendEntry]
    ) -> list[ItemDraft]:
        items: list[ItemDraft] = []
        for row in layout.item_rows:
            cols = row.columns
            if not cols:
                continue
            name_cell = cols.get(NAME)
            raw = {key: cols[key].text for key in _NUMERIC_RAW_KEYS if key in cols}
            unit_cell = cols.get(UNIT)
            letter_cell = cols.get(VAT_LETTER)
            letter = letter_cell.text.strip() if letter_cell else None
            rate = legend[letter.upper()].rate if letter and letter.upper() in legend else None
            scores = [c.score for c in cols.values()]
            confidence = min(scores) if scores else 1.0
            items.append(
                ItemDraft(
                    name=name_cell.text if name_cell else None,
                    unit=unit_cell.text if unit_cell else None,
                    raw=raw,
                    vat_letter=letter,
                    vat_rate=rate,
                    confidence=confidence,
                    bbox=name_cell.bbox if name_cell else None,
                )
            )
        return items
