"""Tests for the pipeline runner — photo upscaling and confidence scoring.

The orchestrator wiring itself is covered end-to-end by the eval harness; here we
unit-test the two pure pieces that are easy to assert on directly: the small-photo
upscaler and the overall-confidence calculation.
"""

from __future__ import annotations

import numpy as np

from expense_ocr.pipeline.draft import ItemDraft, ParsedDocument
from expense_ocr.pipeline.runner import _build_response, _upscale_if_small
from expense_ocr.settings import Settings


def _settings(**kw) -> Settings:
    base = dict(ocr_min_image_dim=700, ocr_upscale_factor=3.0)
    base.update(kw)
    return Settings(**base)


def test_upscale_if_small_upscales_small_photo() -> None:
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    out = _upscale_if_small(img, _settings())
    assert out.shape[0] == 900  # 300 * 3.0
    assert out.shape[1] == 900


def test_upscale_if_small_leaves_large_photo_alone() -> None:
    img = np.zeros((1000, 1000, 3), dtype=np.uint8)
    out = _upscale_if_small(img, _settings())
    assert out.shape[:2] == (1000, 1000)


def test_upscale_if_small_uses_shorter_side() -> None:
    # 600 wide x 1200 tall: shorter side 600 < 700 -> upscale.
    img = np.zeros((1200, 600, 3), dtype=np.uint8)
    out = _upscale_if_small(img, _settings())
    assert out.shape[:2] == (3600, 1800)


def _confidence_for(doc: ParsedDocument) -> float:
    return _build_response(doc, "ocr", "rapidocr", 0, 1, [], {}).confidence


def test_confidence_zero_when_no_items_even_with_warnings() -> None:
    doc = ParsedDocument(items=[], warnings=[{"code": "X", "message": "m"}])
    assert _confidence_for(doc) == 0.0


def test_confidence_capped_at_09_with_items_and_warnings() -> None:
    doc = ParsedDocument(
        items=[ItemDraft(confidence=0.95), ItemDraft(confidence=0.97)],
        warnings=[{"code": "X", "message": "m"}],
    )
    assert _confidence_for(doc) == 0.9


def test_confidence_min_of_items_without_warnings() -> None:
    doc = ParsedDocument(
        items=[ItemDraft(confidence=0.8), ItemDraft(confidence=0.6)],
        warnings=[],
    )
    assert _confidence_for(doc) == 0.6
