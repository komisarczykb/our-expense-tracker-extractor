"""Tunable pipeline knobs.

Grouped into frozen dataclasses per stage so the evaluation harness can sweep
them (e.g. DPI, thresholds, preprocessing profiles) without touching code.
A single :data:`PIPELINE_CONFIG` instance holds the active defaults; later
stages and the settings layer populate it from environment/config.
"""

from __future__ import annotations

from dataclasses import dataclass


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
class PipelineConfig:
    router: RouterConfig = RouterConfig()
    rasterizer: RasterizerConfig = RasterizerConfig()


# Active defaults. The settings layer (app wiring) may override these from env.
PIPELINE_CONFIG = PipelineConfig()
