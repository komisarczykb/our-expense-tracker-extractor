"""NIP (Polish VAT identification number) helpers.

A NIP is 10 digits with a checksum (weights ``6,5,7,2,3,4,5,6,7``; the weighted
sum mod 11 equals the 10th digit). Used both to *detect* the seller (structuring)
and to *validate/clean* the value (normalization).
"""

from __future__ import annotations

import re

_WEIGHTS = (6, 5, 7, 2, 3, 4, 5, 6, 7)
# 10 digits, optionally separated by dashes/spaces/dots, bounded by non-digits.
_NIP_RE = re.compile(r"(?<!\d)(?:\d[\-\s.]?){10}(?!\d)")


def normalize_nip(text: str | None) -> str | None:
    """Extract a 10-digit NIP from ``text`` (handles ``PL``, dashes, spaces).

    Returns the bare 10-digit string, or ``None`` if no 10-digit sequence is
    found. Does NOT verify the checksum — use :func:`is_valid_nip` for that.
    """
    if not text:
        return None
    match = _NIP_RE.search(text)
    if not match:
        return None
    digits = re.sub(r"\D", "", match.group(0))
    return digits if len(digits) == 10 else None


def is_valid_nip(nip: str | None) -> bool:
    """True if ``nip`` is a 10-digit string with a valid checksum."""
    if not nip or len(nip) != 10 or not nip.isdigit():
        return False
    total = sum(int(nip[i]) * _WEIGHTS[i] for i in range(9))
    return total % 11 == int(nip[9])
