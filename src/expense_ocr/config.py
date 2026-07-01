"""Tunable pipeline knobs.

Grouped into frozen dataclasses per stage so the evaluation harness can sweep
them (e.g. DPI, thresholds, preprocessing profiles) without touching code.
A single :data:`PIPELINE_CONFIG` instance holds the active defaults; later
stages and the settings layer populate it from environment/config.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class RouterConfig:
    """Stage 1 — text-layer detection."""

    # A PDF page with fewer than this many non-space characters is treated as
    # image-only and routed to OCR. Tunable: too low misses scanned pages,
    # too high sends real text pages through OCR unnecessarily.
    min_text_chars: int = 20


@dataclass(frozen=True)
class RasterizerConfig:
    """Stage 2 — image-only page rendering."""

    # DPI for rasterizing OCR-bound pages. ~300 balances OCR accuracy and cost;
    # the eval harness sweeps this to tune. 72 ≈ PDF points (1:1).
    dpi: int = 300


@dataclass(frozen=True)
class ValidationConfig:
    """Stage 8 — arithmetic checks and self-correction tolerances."""

    line_total_abs_tol: Decimal = Decimal("0.05")  # |qty*price - line_total|
    # A line_total within this RELATIVE tolerance of qty*price is treated as a
    # single-digit OCR misread and corrected; beyond it, flagged as a real mismatch.
    line_total_relative_tol: Decimal = Decimal("0.1")
    sum_abs_tol: Decimal = Decimal("0.05")  # |Σ line_totals - SUMA|
    legend_abs_tol: Decimal = Decimal("0.05")  # |net + vat - gross|
    arithmetic_confidence: float = 0.9  # confidence assigned to self-corrected values
    problem_confidence: float = 0.5  # confidence floor for items that fail a check


@dataclass(frozen=True)
class PipelineConfig:
    router: RouterConfig = RouterConfig()
    rasterizer: RasterizerConfig = RasterizerConfig()
    validation: ValidationConfig = ValidationConfig()


# Active defaults. The settings layer (app wiring) may override these from env.
PIPELINE_CONFIG = PipelineConfig()
