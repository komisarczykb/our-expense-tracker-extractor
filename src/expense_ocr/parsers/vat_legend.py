"""Parse the PTU/VAT legend off a Polish receipt.

Rather than hardcoding letter→rate (A=23, B=8…), the legend printed on each
receipt is read directly. A legend data row starts with a single letter followed
by a rate (``23%``, ``8%``, ``0%``, ``zw``, ``np``) and optional net/VAT/gross
amounts. Line items reference the letter; structuring resolves it to a rate via
this map.
"""

from __future__ import annotations

import re

from ..pipeline.draft import VatLegendEntry
from ..pipeline.layout import Row

_PL_MAP = str.maketrans("ąćęłńóśżźĄĆĘŁŃÓŚŻŹ", "acelnoszzACELNOSZZ")
_AMOUNT_RE = re.compile(r"\d")


def _deascii(s: str) -> str:
    return s.translate(_PL_MAP)


def _extract_rate(text: str) -> str | None:
    low = _deascii(text.lower())
    if "zwoln" in low or re.search(r"\bzw\b", low):
        return "zw"
    if "niepodlega" in low.replace(" ", "") or re.search(r"\bnp\b", low):
        return "np"
    match = re.search(r"(\d{1,2})\s*%", text)
    return match.group(1) if match else None


def parse_vat_legend(rows: list[Row]) -> dict[str, VatLegendEntry]:
    """Return ``{letter: VatLegendEntry}`` parsed from legend data rows."""
    entries: dict[str, VatLegendEntry] = {}
    for row in rows:
        cells = row.cells
        if not cells:
            continue
        first = cells[0].text.strip()
        if not (len(first) == 1 and first.isalpha()):
            continue
        rate = _extract_rate(row.text)
        if rate is None:
            continue
        amounts = [c.text for c in cells[1:] if "%" not in c.text and _AMOUNT_RE.search(c.text)]
        net_raw = vat_raw = gross_raw = None
        if len(amounts) >= 3:
            net_raw, vat_raw, gross_raw = amounts[0], amounts[1], amounts[2]
        elif len(amounts) == 2:
            net_raw, gross_raw = amounts[0], amounts[1]
        elif len(amounts) == 1:
            gross_raw = amounts[0]
        entries[first.upper()] = VatLegendEntry(
            letter=first.upper(), rate=rate, net_raw=net_raw, vat_raw=vat_raw, gross_raw=gross_raw
        )
    return entries
