"""Stage 6 — Structuring orchestrator.

Detects the seller NIP from the header rows, selects a per-shop parser from the
registry (falling back to the generic parser), parses the VAT legend off the
receipt, and extracts document-level fields (seller, date, totals). Item and
numeric values are still raw strings here; stage 7 normalizes them.
"""

from __future__ import annotations

import re

from ..parsers.base import ParserRegistry
from ..parsers.generic import GenericReceiptParser
from ..parsers.vat_legend import parse_vat_legend
from ..utils.nip import is_valid_nip, normalize_nip
from .draft import ParsedDocument
from .layout import LayoutResult, Row

_PL_MAP = str.maketrans("ąćęłńóśżźĄĆĘŁŃÓŚŻŹ", "acelnoszzACELNOSZZ")
_DATE_RE = re.compile(r"(\d{1,2})[.\-/](\d{1,2})[.\-/](\d{2,4})")
_DOCNUM_RE = re.compile(r"(?:nr|paragon|faktura|fakt)\s*(?:[:#])?\s*([0-9]+)", re.IGNORECASE)
_AMOUNT_RE = re.compile(r"\d")


def _deascii(s: str) -> str:
    return s.translate(_PL_MAP)


def default_registry() -> ParserRegistry:
    """Build the registry with the generic fallback. Shop parsers register here."""
    return ParserRegistry(GenericReceiptParser())


_REGISTRY = default_registry()


def structure(layout: LayoutResult, *, registry: ParserRegistry | None = None) -> ParsedDocument:
    reg = registry or _REGISTRY
    rows = layout.rows
    legend = parse_vat_legend(rows)
    nip_raw = _detect_nip(rows)
    items = reg.for_nip(nip_raw).parse_items(layout, legend)
    total_raw, net_raw, vat_raw = _extract_totals(layout.totals_rows)
    doc_type = _detect_doc_type(rows, legend)

    warnings: list = []
    if not nip_raw:
        warnings.append({"code": "MISSING_NIP", "message": "seller NIP not found"})
    elif not is_valid_nip(nip_raw):
        warnings.append({"code": "INVALID_NIP", "message": f"NIP checksum failed for {nip_raw}"})

    return ParsedDocument(
        document_type=doc_type,
        seller_name=_extract_seller(rows),
        seller_nip_raw=nip_raw,
        issue_date_raw=_extract_date(rows),
        doc_number=_extract_doc_number(rows),
        currency="PLN",
        price_basis=_price_basis(doc_type),
        total_raw=total_raw,
        total_net_raw=net_raw,
        total_vat_raw=vat_raw,
        vat_legend=legend,
        items=items,
        warnings=warnings,
    )


def _detect_nip(rows: list[Row]) -> str | None:
    # Prefer rows explicitly labelled "NIP".
    for row in rows:
        if "nip" in _deascii(row.text.lower()):
            nip = normalize_nip(row.text)
            if nip:
                return nip
    # Then any valid checksum.
    for row in rows:
        nip = normalize_nip(row.text)
        if nip and is_valid_nip(nip):
            return nip
    # Finally any 10-digit sequence (best effort, likely an OCR misread).
    for row in rows:
        nip = normalize_nip(row.text)
        if nip:
            return nip
    return None


def _detect_doc_type(rows: list[Row], legend: dict) -> str:
    blob = " ".join(_deascii(r.text.lower()) for r in rows)
    if "faktura" in blob:
        return "invoice"
    if "paragon" in blob:
        return "receipt"
    if legend:
        return "receipt"  # PTU legend is a receipt hallmark
    return "unknown"


def _price_basis(doc_type: str) -> str:
    if doc_type == "invoice":
        return "net"
    if doc_type == "receipt":
        return "gross"
    return "unknown"


def _extract_totals(totals_rows: list[Row]) -> tuple[str | None, str | None, str | None]:
    total_raw = net_raw = vat_raw = None
    for row in totals_rows:
        low = _deascii(row.text.lower())
        amount = _last_amount(row)
        if amount is None:
            continue
        if "netto" in low:
            net_raw = amount
        elif "vat" in low:
            vat_raw = amount
        else:  # suma / razem / do zapłaty / należność
            total_raw = amount
    return total_raw, net_raw, vat_raw


def _last_amount(row: Row) -> str | None:
    amounts = [c.text for c in row.cells if _AMOUNT_RE.search(c.text)]
    return amounts[-1] if amounts else None


def _extract_date(rows: list[Row]) -> str | None:
    for row in rows:
        match = _DATE_RE.search(row.text)
        if match:
            return match.group(0)
    return None


def _extract_seller(rows: list[Row]) -> str | None:
    for row in rows[:6]:
        text = row.text.strip()
        if not text or len(text) < 3:
            continue
        low = _deascii(text.lower())
        if "nip" in low or _DATE_RE.search(text):
            continue
        if not re.search(r"[A-Za-z]", text):
            continue
        return text
    return None


def _extract_doc_number(rows: list[Row]) -> str | None:
    for row in rows:
        match = _DOCNUM_RE.search(row.text)
        if match:
            return match.group(1)
    return None
