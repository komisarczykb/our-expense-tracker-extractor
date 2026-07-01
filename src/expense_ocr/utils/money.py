"""Decimal parsing for Polish-formatted numbers.

Polish convention: comma is the decimal separator and space (sometimes dot) is
the thousands separator, e.g. ``1 234,56``. This module extracts the first
numeric run from a string and converts it to :class:`~decimal.Decimal`.
Digit-confusion fixing (OCR errors) is applied separately by the normalization
stage before parsing.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

_NUM_RUN_RE = re.compile(r"\d[\d.,\s]*\d|\d")


def parse_decimal(text: str | None) -> Decimal | None:
    """Parse the first Polish-formatted number in ``text`` to Decimal, or None."""
    if text is None:
        return None
    match = _NUM_RUN_RE.search(text)
    if not match:
        return None
    s = match.group(0).strip()
    has_comma = "," in s
    has_dot = "." in s
    if has_comma:
        # comma is decimal; dots/spaces are thousands separators
        s = s.replace(" ", "").replace(".", "").replace(",", ".")
    elif has_dot:
        if s.count(".") > 1:  # multiple dots -> thousands separators
            s = s.replace(" ", "").replace(".", "")
        else:
            s = s.replace(" ", "")
    else:
        s = s.replace(" ", "")
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


def quantize_money(value: Decimal, places: int = 2) -> Decimal:
    """Round to ``places`` decimal places using standard Decimal quantizing."""
    return value.quantize(Decimal(10) ** -places)
