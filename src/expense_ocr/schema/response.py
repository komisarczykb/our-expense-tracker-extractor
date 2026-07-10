"""The extraction response contract (``ExtractResponse``).

This is the JSON shape the Java application consumes from ``POST /extract``.
All money values are :class:`decimal.Decimal` for exact arithmetic. Pydantic v2
serializes ``Decimal`` to JSON as a **string** (e.g. ``"12.99"``) — this is
intentional and desirable for a money contract: lossless, preserves trailing
zeros, and trivially parsed into ``BigDecimal`` on the Java side.

Design notes:
- Line items expose both the resolved ``vat_rate`` (e.g. "23") and the original
  PTU ``vat_letter`` (A/B/C…) seen on the receipt.
- ``document.price_basis`` tells the caller whether ``unit_price`` / line values
  are gross (Polish receipts) or net (Polish invoices) — validation arithmetic
  depends on this.
- ``processing`` records which route/engine/DPI/preprocessing produced the
  result, which the evaluation harness uses to compare configurations.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

from .common import BBox

Severity = Literal["info", "warning", "error"]
DocumentType = Literal["receipt", "invoice", "unknown"]
PriceBasis = Literal["gross", "net", "unknown"]
RouteKind = Literal["pdf_text_layer", "ocr", "mixed"]


class Warning(BaseModel):
    """A single issue raised during extraction.

    ``location`` uses dotted/indexed paths (e.g. ``line_items[2]``, ``totals``)
    so the caller can highlight the offending field in a UI.
    """

    code: str
    message: str
    severity: Severity = "warning"
    location: str | None = None
    detail: dict[str, object] | None = None


class Seller(BaseModel):
    name: str | None = None
    nip: str | None = None  # normalized 10-digit Polish NIP
    address: str | None = None


class DocumentMeta(BaseModel):
    document_type: DocumentType = "unknown"
    doc_number: str | None = None  # paragon / faktura number
    issue_date: date | None = None
    currency: str = Field("PLN", description="ISO 4217 currency code")
    # Whether line/unit prices are gross (receipts) or net (invoices).
    price_basis: PriceBasis = "unknown"


class VatSummaryEntry(BaseModel):
    """One row of the receipt's PTU/VAT legend, resolved to a rate."""

    rate: str  # resolved: "23", "8", "5", "0", "zw" (exempt), "np" (not applicable)…
    letter: str | None = None  # original PTU letter A/B/C…
    net: Decimal | None = None
    vat: Decimal | None = None
    gross: Decimal | None = None


class DocumentTotals(BaseModel):
    total: Decimal | None = None  # SUMA / "do zapłaty"
    subtotal: Decimal | None = None  # sum of line items (gross) if derivable
    total_net: Decimal | None = None
    total_vat: Decimal | None = None
    currency: str = "PLN"


class LineItem(BaseModel):
    name: str
    quantity: Decimal | None = None
    unit: str | None = None  # szt, kg, opak…
    unit_price: Decimal | None = None
    line_total: Decimal | None = None
    vat_rate: str | None = None  # resolved rate
    vat_letter: str | None = None
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: BBox | None = None
    fields_confidence: dict[str, float] | None = None
    warnings: list[Warning] = []


class ProcessingInfo(BaseModel):
    """Provenance + timings; powers the eval harness and engine/DPI tuning."""

    route: RouteKind
    engine: str  # "text_layer" | "rapidocr" | "paddleocr" …
    ocr_model: str | None = None
    dpi: int | None = None
    page_count: int
    preprocessing: list[str] = []
    stage_timings_ms: dict[str, float] = {}


class ExtractResponse(BaseModel):
    schema_version: str = "1.0"
    document: DocumentMeta
    seller: Seller
    totals: DocumentTotals
    vat_summary: list[VatSummaryEntry]
    line_items: list[LineItem]
    confidence: float = Field(..., ge=0.0, le=1.0)
    warnings: list[Warning] = []
    processing: ProcessingInfo
