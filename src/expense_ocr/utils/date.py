"""Date parsing for receipt dates.

Polish receipts print dates in either ISO (``2019-03-15``) or DMY
(``15.03.2019`` / ``15.3.19``) form. ISO is tried FIRST so an ISO date is not
misread by the DMY pattern, and a sanity window rejects implausible years.

Both :func:`parse_date_str` (string -> :class:`~datetime.date`) and
:func:`find_date_in_text` (extract the first date substring) are used by the
structuring and normalization stages.
"""

from __future__ import annotations

import re
from datetime import date

ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
DMY_DATE_RE = re.compile(r"(\d{1,2})[.\-/](\d{1,2})[.\-/](\d{2,4})")

_MIN_YEAR = 1995
_MAX_YEAR = 2100


def parse_date_str(raw: str | None) -> date | None:
    """Parse a single date string (ISO first, then DMY) to :class:`date`, or None.

    2-digit years are expanded to 20xx. Years outside ``[1995, 2100]`` and
    invalid calendar dates are rejected (return None).
    """
    if not raw:
        return None
    s = raw.strip()
    iso = ISO_DATE_RE.match(s)
    if iso:
        year, month, day = (int(g) for g in iso.groups())
    else:
        dmy = DMY_DATE_RE.match(s)
        if not dmy:
            return None
        day, month, year = (int(g) for g in dmy.groups())
        if year < 100:
            year += 2000
    if not (_MIN_YEAR <= year <= _MAX_YEAR):
        return None
    try:
        return date(year, month, day)
    except ValueError:
        return None


def find_date_in_text(text: str | None) -> str | None:
    """Return the first ISO or DMY date substring in ``text``, or None."""
    if not text:
        return None
    match = ISO_DATE_RE.search(text)
    if match:
        return match.group(0)
    match = DMY_DATE_RE.search(text)
    if match:
        return match.group(0)
    return None
