"""ReceiptParser interface + a NIP-keyed registry (the per-shop swap seam).

Per-shop parsers implement :class:`ReceiptParser` and register for the seller
NIP(s) they handle. Structuring detects the seller NIP, asks the registry for
the matching parser, and falls back to :class:`~expense_ocr.parsers.generic.
GenericReceiptParser` when none matches (or no NIP was found).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..pipeline.draft import ItemDraft, VatLegendEntry
from ..pipeline.layout import LayoutResult


@runtime_checkable
class ReceiptParser(Protocol):
    nip_keys: set[str]

    def parse_items(
        self, layout: LayoutResult, legend: dict[str, VatLegendEntry]
    ) -> list[ItemDraft]:
        ...


class ParserRegistry:
    def __init__(self, generic: ReceiptParser):
        self._generic = generic
        self._by_nip: dict[str, ReceiptParser] = {}

    def register(self, parser: ReceiptParser) -> ReceiptParser:
        for nip in parser.nip_keys:
            self._by_nip[nip] = parser
        return parser

    def for_nip(self, nip: str | None) -> ReceiptParser:
        if nip and nip in self._by_nip:
            return self._by_nip[nip]
        return self._generic
