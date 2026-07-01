"""Pydantic request/response contract (the API surface for the Java caller)."""

from .common import BBox
from .request import ExtractRequest
from .response import (
    DocumentMeta,
    DocumentTotals,
    ExtractResponse,
    LineItem,
    ProcessingInfo,
    Seller,
    VatSummaryEntry,
    Warning,
)

__all__ = [
    "BBox",
    "ExtractRequest",
    "ExtractResponse",
    "DocumentMeta",
    "DocumentTotals",
    "LineItem",
    "ProcessingInfo",
    "Seller",
    "VatSummaryEntry",
    "Warning",
]
