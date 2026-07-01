"""Stage 7 — Normalization.

Converts the raw strings produced by structuring into typed values, applying
OCR digit-confusion fixing to NUMERIC FIELDS ONLY (never to product names or
other free text). Confusions like O→0, l/I→1, S→5, B→8, Z→2, G→6 are common OCR
errors on receipts; fixing them only where a number is expected avoids corrupting
real text.

Mutates the :class:`~expense_ocr.pipeline.draft.ParsedDocument` in place
(filling Decimal/date fields) and returns it.
"""

from __future__ import annotations

import re
from datetime import date

from ..utils.money import parse_decimal
from .draft import ParsedDocument

# Common OCR confusions in numeric fields. Applied to numbers only.
_DIGIT_CONFUSIONS = str.maketrans(
    {"O": "0", "o": "0", "Q": "0", "D": "0", "l": "1", "I": "1", "i": "1", "|": "1",
     "S": "5", "s": "5", "B": "8", "Z": "2", "G": "6", "g": "9"}
)

_DATE_RE = re.compile(r"(\d{1,2})[.\-/](\d{1,2})[.\-/](\d{2,4})")


def fix_digit_confusions(text: str) -> str:
    """Apply the OCR digit-confusion map to ``text`` (use on numeric fields only)."""
    return text.translate(_DIGIT_CONFUSIONS)


def normalize_number(text: str | None):
    """Fix OCR confusions then parse a Polish-formatted number to Decimal."""
    if text is None:
        return None
    return parse_decimal(fix_digit_confusions(text))


def normalize_text(text: str | None) -> str | None:
    """Collapse whitespace in free text (names etc.); digits left untouched."""
    if text is None:
        return None
    return " ".join(text.split()) or None


def parse_date(raw: str | None) -> date | None:
    """Parse a DD.MM.YYYY-style date (2- or 4-digit year) to :class:`date`."""
    if not raw:
        return None
    match = _DATE_RE.match(raw.strip())
    if not match:
        return None
    day, month, year = (int(g) for g in match.groups())
    if year < 100:
        year += 2000
    try:
        return date(year, month, day)
    except ValueError:
        return None


def normalize_document(doc: ParsedDocument) -> ParsedDocument:
    """Fill Decimal/date fields on ``doc`` from its raw strings (in place)."""
    for item in doc.items:
        item.name = normalize_text(item.name)
        item.unit = normalize_text(item.unit)
        item.quantity = normalize_number(item.raw.get("quantity"))
        item.unit_price = normalize_number(item.raw.get("unit_price"))
        item.line_total = normalize_number(item.raw.get("line_total"))

    doc.seller_name = normalize_text(doc.seller_name)
    doc.total = normalize_number(doc.total_raw)
    doc.total_net = normalize_number(doc.total_net_raw)
    doc.total_vat = normalize_number(doc.total_vat_raw)
    doc.issue_date = parse_date(doc.issue_date_raw)

    for entry in doc.vat_legend.values():
        entry.net = normalize_number(entry.net_raw)
        entry.vat = normalize_number(entry.vat_raw)
        entry.gross = normalize_number(entry.gross_raw)

    return doc
