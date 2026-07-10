"""Intermediate carriers produced by structuring (stage 6) before normalization.

Kept separate from :mod:`expense_ocr.pipeline.types` (low-level carriers) and
from the parsers, so the import graph stays acyclic:
``types <- layout <- vat_legend <- draft <- base/generic <- structuring``.

At this stage numeric fields are still RAW STRINGS (``raw`` dict / ``*_raw``).
Stage 7 (normalization) converts them to typed :class:`~decimal.Decimal` values
and applies OCR digit-confusion fixing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from .types import BBox


@dataclass
class VatLegendEntry:
    """One row of the receipt's PTU/VAT legend, rate resolved, amounts still raw."""

    letter: str
    rate: str  # "23", "8", "5", "0", "zw", "np"…
    net_raw: str | None = None
    vat_raw: str | None = None
    gross_raw: str | None = None
    # Filled by normalization (stage 7):
    net: Decimal | None = None
    vat: Decimal | None = None
    gross: Decimal | None = None


@dataclass
class ItemDraft:
    name: str | None = None
    unit: str | None = None
    raw: dict[str, str] = field(default_factory=dict)  # quantity / unit_price / line_total
    # Filled by normalization (stage 7):
    quantity: Decimal | None = None
    unit_price: Decimal | None = None
    line_total: Decimal | None = None
    vat_rate: str | None = None  # resolved rate (from legend)
    vat_letter: str | None = None
    confidence: float = 1.0
    fields_confidence: dict[str, float] = field(default_factory=dict)
    bbox: BBox | None = None
    warnings: list = field(default_factory=list)


@dataclass
class ParsedDocument:
    document_type: str = "unknown"  # receipt | invoice | unknown
    seller_name: str | None = None
    seller_nip_raw: str | None = None
    seller_address: str | None = None
    issue_date_raw: str | None = None
    doc_number: str | None = None
    currency: str = "PLN"
    price_basis: str = "unknown"  # gross | net | unknown
    total_raw: str | None = None
    total_net_raw: str | None = None
    total_vat_raw: str | None = None
    # Filled by normalization (stage 7):
    total: Decimal | None = None
    total_net: Decimal | None = None
    total_vat: Decimal | None = None
    subtotal: Decimal | None = None  # Σ line totals, set by validation
    issue_date: date | None = None
    vat_legend: dict[str, VatLegendEntry] = field(default_factory=dict)
    items: list[ItemDraft] = field(default_factory=list)
    warnings: list = field(default_factory=list)
