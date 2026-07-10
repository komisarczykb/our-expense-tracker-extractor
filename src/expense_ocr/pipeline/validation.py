"""Stage 8 — Validation and self-correction.

Cross-checks the parsed numbers with arithmetic and uses the results two ways:
(a) failing checks flag low-confidence rows in the response, and (b) where
arithmetic uniquely determines a value, self-correct it:

- exactly one of {quantity, unit_price, line_total} missing -> derive it from
  the other two;
- a single-digit OCR misread in line_total (qty*price close but not equal) ->
  recompute line_total from qty*price.

Larger discrepancies are left in place and flagged so the caller can review.
"""

from __future__ import annotations

from decimal import Decimal

from ..config import PIPELINE_CONFIG, ValidationConfig
from .draft import ItemDraft, ParsedDocument

_MONEY = Decimal("0.01")
_QTY = Decimal("0.001")


def _money(value: Decimal) -> Decimal:
    return value.quantize(_MONEY)


def _qty(value: Decimal) -> Decimal:
    return value.quantize(_QTY)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def validate(doc: ParsedDocument, *, cfg: ValidationConfig | None = None) -> ParsedDocument:
    cfg = cfg or PIPELINE_CONFIG.validation
    for index, item in enumerate(doc.items):
        _validate_item(item, index, cfg)
    _validate_totals(doc, cfg)
    _validate_legend(doc, cfg)
    return doc


def _validate_item(item: ItemDraft, index: int, cfg: ValidationConfig) -> None:
    qty, price, total = item.quantity, item.unit_price, item.line_total
    have = sum(v is not None for v in (qty, price, total))

    corrected: str | None = None
    problem = False

    if have < 2:
        problem = True
        item.warnings.append(
            _warning("MISSING_VALUES", f"only {have}/3 numeric values present",
                     f"line_items[{index}]", "warning")
        )
    elif have == 2:
        # derive the missing one from the other two
        if total is None:
            item.line_total = _money(qty * price)
            corrected = "line_total"
        elif price is None and qty != 0:
            item.unit_price = _money(total / qty)
            corrected = "unit_price"
        elif qty is None and price != 0:
            item.quantity = _qty(total / price)
            corrected = "quantity"
        else:
            problem = True  # division by zero, can't derive
            item.warnings.append(
                _warning("MISSING_VALUES", "cannot derive missing value (division by zero)",
                         f"line_items[{index}]", "warning")
            )
    else:  # all three present
        product = _money(qty * price)
        diff = abs(product - total)
        if diff > cfg.line_total_abs_tol:
            if total != 0 and diff / abs(total) <= cfg.line_total_relative_tol:
                item.line_total = product  # single-digit misread in total
                corrected = "line_total"
            else:
                problem = True
                item.warnings.append(
                    _warning(
                        "LINE_TOTAL_MISMATCH",
                        f"qty*price {product} != line_total {total}",
                        f"line_items[{index}]",
                        "warning",
                        {"product": str(product), "line_total": str(total)},
                    )
                )

    if problem:
        item.confidence = min(item.confidence, cfg.problem_confidence)
    elif corrected:
        item.confidence = _clamp01(max(item.confidence, cfg.arithmetic_confidence))
        item.fields_confidence[corrected] = cfg.arithmetic_confidence


def _validate_totals(doc: ParsedDocument, cfg: ValidationConfig) -> None:
    line_totals = [it.line_total for it in doc.items if it.line_total is not None]
    doc.subtotal = sum(line_totals, Decimal(0)) if line_totals else None
    if doc.total is not None and doc.subtotal is not None:
        if abs(doc.subtotal - doc.total) > cfg.sum_abs_tol:
            doc.warnings.append(
                _warning(
                    "SUM_MISMATCH",
                    f"Σ line totals {doc.subtotal} != SUMA {doc.total}",
                    "totals",
                    "warning",
                    {"subtotal": str(doc.subtotal), "total": str(doc.total)},
                )
            )


def _validate_legend(doc: ParsedDocument, cfg: ValidationConfig) -> None:
    for letter, entry in doc.vat_legend.items():
        if entry.net is not None and entry.vat is not None and entry.gross is not None:
            if abs(entry.net + entry.vat - entry.gross) > cfg.legend_abs_tol:
                doc.warnings.append(
                    _warning(
                        "VAT_SUM_MISMATCH",
                        f"PTU {letter}: net {entry.net} + vat {entry.vat} != gross {entry.gross}",
                        "vat_summary",
                        "warning",
                        {"letter": letter, "net": str(entry.net), "vat": str(entry.vat),
                         "gross": str(entry.gross)},
                    )
                )


def _warning(code: str, message: str, location: str, severity: str,
             detail: dict | None = None) -> dict:
    return {"code": code, "message": message, "location": location,
            "severity": severity, "detail": detail}
