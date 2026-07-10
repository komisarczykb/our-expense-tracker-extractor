"""Stage 4 — OCR engine interface (the swap seam).

Both RapidOCR (ONNX, PP-OCR models) and a future PaddleOCR engine implement
:class:`OcrEngine`. The engine is imported lazily so the app boots and every
non-OCR test runs without the heavy OCR dependency installed.

RapidOCR keeps POSITIONAL output: each :class:`OcrFragment` carries its bounding
box + text + score, which the layout stage needs to reconstruct rows/columns.
"""

from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

from .preprocessor import RAPID_OCR_PROFILE, PreprocessProfile
from .types import BBox, OcrFragment, PageImage

logger = logging.getLogger(__name__)


@runtime_checkable
class OcrEngine(Protocol):
    """Interface every OCR backend implements."""

    name: str

    def preprocess_profile(self) -> PreprocessProfile:
        """The preprocessing this engine wants applied before OCR."""
        ...

    def recognize(self, page: PageImage) -> list[OcrFragment]:
        """Return positional fragments (bbox + text + score) for one page."""
        ...


class OcrNotAvailableError(RuntimeError):
    """Raised when the OCR backend is not installed."""


class RapidOcrEngine:
    """RapidOCR (ONNX Runtime) backend using PP-OCR Latin/multilingual models.

    ``params`` is forwarded to ``RapidOCR(**params)``; supply model paths / score
    thresholds there to tune for Polish. The bundled PP-OCRv4 multilingual
    recognition model handles Latin script (Polish diacritics) out of the box;
    the evaluation harness is used to pick the best model/threshold later.
    """

    name = "rapidocr"

    def __init__(self, *, params: dict | None = None, text_score: float = 0.3):
        self._params = params or {}
        self._text_score = text_score
        self._engine = None

    def _load(self):
        if self._engine is None:
            try:
                from rapidocr_onnxruntime import RapidOCR
            except ImportError as exc:  # pragma: no cover - exercised when extra absent
                raise OcrNotAvailableError(
                    "RapidOCR is not installed. Install it with: uv sync --extra cpu"
                ) from exc
            logger.info("loading RapidOCR engine (params=%s)", self._params)
            self._engine = RapidOCR(**self._params)
        return self._engine

    def preprocess_profile(self) -> PreprocessProfile:
        return RAPID_OCR_PROFILE

    def recognize(self, page: PageImage) -> list[OcrFragment]:
        engine = self._load()
        result, _elapse = engine(page.image)
        fragments: list[OcrFragment] = []
        if not result:
            return fragments
        for box, text, score in result:
            score = float(score)
            if score < self._text_score or not text:
                continue
            points = tuple((float(p[0]), float(p[1])) for p in box)
            fragments.append(OcrFragment(text=text, score=score, bbox=BBox(points=points)))
        return fragments


def get_engine(name: str = "rapidocr", **kwargs) -> OcrEngine:
    """Factory selecting an OCR engine by name (the single swap point)."""
    if name == "rapidocr":
        return RapidOcrEngine(**kwargs)
    raise ValueError(f"unknown OCR engine: {name!r}")
