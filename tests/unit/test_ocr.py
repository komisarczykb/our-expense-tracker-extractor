"""Tests for stage 4 — the OCR engine interface and RapidOCR adapter.

The real RapidOCR backend is an optional extra, so its tests are skipped when it
isn't installed. The adapter's result→fragment mapping (box/text/score unpacking
and score filtering) is tested deterministically with a stubbed engine.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from expense_ocr.pipeline.ocr import (
    OcrEngine,
    OcrNotAvailableError,
    RapidOcrEngine,
    get_engine,
)
from expense_ocr.pipeline.preprocessor import RAPID_OCR_PROFILE
from expense_ocr.pipeline.types import OcrFragment, PageImage

_RAPID_INSTALLED = importlib.util.find_spec("rapidocr_onnxruntime") is not None


class _StubBackend:
    """Mimics RapidOCR's (result, elapse) return shape."""

    def __init__(self, result):
        self._result = result

    def __call__(self, img):
        return self._result, None


def _result_row(text: str, score: float):
    return [[[0, 0], [10, 0], [10, 5], [0, 5]], text, score]


def test_rapidocr_engine_metadata() -> None:
    engine = RapidOcrEngine()
    assert engine.name == "rapidocr"
    assert engine.preprocess_profile() is RAPID_OCR_PROFILE
    assert isinstance(engine, OcrEngine)  # runtime-checkable Protocol


def test_get_engine_factory_and_unknown() -> None:
    assert isinstance(get_engine(), RapidOcrEngine)
    assert isinstance(get_engine("rapidocr"), RapidOcrEngine)
    with pytest.raises(ValueError):
        get_engine("tesseract")


def test_rapidocr_maps_result_to_fragments_and_filters_score() -> None:
    engine = RapidOcrEngine(text_score=0.5)
    engine._engine = _StubBackend([_result_row("Mleko 2%", 0.9), _result_row("?", 0.1)])

    fragments = engine.recognize(PageImage(0, np.zeros((8, 8, 3), np.uint8), 300))

    assert len(fragments) == 1  # the 0.1 row is below the 0.5 threshold
    frag = fragments[0]
    assert isinstance(frag, OcrFragment)
    assert frag.text == "Mleko 2%"
    assert frag.score == pytest.approx(0.9)
    assert len(frag.bbox.points) == 4


def test_rapidocr_keeps_all_when_threshold_zero() -> None:
    engine = RapidOcrEngine(text_score=0.0)
    engine._engine = _StubBackend([_result_row("A", 0.2), _result_row("B", 0.9)])
    assert len(engine.recognize(PageImage(0, np.zeros((8, 8, 3), np.uint8), 300))) == 2


def test_rapidocr_returns_empty_when_nothing_detected() -> None:
    engine = RapidOcrEngine()
    engine._engine = _StubBackend(None)
    assert engine.recognize(PageImage(0, np.zeros((8, 8, 3), np.uint8), 300)) == []


def test_rapidocr_raises_when_not_installed() -> None:
    if _RAPID_INSTALLED:
        pytest.skip("rapidocr is installed; the not-installed path can't be exercised")
    with pytest.raises(OcrNotAvailableError):
        RapidOcrEngine().recognize(PageImage(0, np.zeros((8, 8, 3), np.uint8), 300))


@pytest.mark.skipif(not _RAPID_INSTALLED, reason="rapidocr not installed")
def test_rapidocr_recognize_smoke() -> None:
    # When the extra is installed, the adapter must run end-to-end without error.
    engine = RapidOcrEngine()
    page = PageImage(0, np.zeros((64, 256, 3), np.uint8), 300)
    fragments = engine.recognize(page)
    assert isinstance(fragments, list)
