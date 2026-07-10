"""Intermediate data carriers shared across pipeline stages.

The key unifying type is :class:`Token` — a piece of text with a bounding box
and a confidence score. Both the PDF text-layer route (stage 1) and the OCR
route (stages 2–4) produce ``Token`` streams, so every downstream stage
(layout → structuring → normalization → validation) runs identically no matter
where the text came from.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

Point = tuple[float, float]


@dataclass
class BBox:
    """A quadrilateral in page-pixel coordinates (4 corner points, clockwise).

    Both text-layer boxes (axis-aligned rectangles) and OCR polygons share this
    representation. :meth:`from_rect` builds one from an axis-aligned rectangle.
    """

    points: tuple[Point, ...]

    @classmethod
    def from_rect(cls, x0: float, y0: float, x1: float, y1: float) -> BBox:
        """Build an axis-aligned box from its top-left / bottom-right corners."""
        return cls(((x0, y0), (x1, y0), (x1, y1), (x0, y1)))

    @property
    def x0(self) -> float:
        return min(p[0] for p in self.points)

    @property
    def y0(self) -> float:
        return min(p[1] for p in self.points)

    @property
    def x1(self) -> float:
        return max(p[0] for p in self.points)

    @property
    def y1(self) -> float:
        return max(p[1] for p in self.points)

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0


class RouteType(StrEnum):
    """How a given page will be turned into a Token stream."""

    TEXT_LAYER = "text_layer"  # PDF had an extractable text layer
    OCR = "ocr"                # image-only page / photo -> OCR


@dataclass
class Token:
    """Unified text fragment consumed by every downstream stage.

    ``score`` is 1.0 for text-layer tokens (trusted) and the engine's OCR
    confidence (0..1) otherwise.
    """

    text: str
    score: float
    bbox: BBox
    page_index: int


@dataclass
class OcrFragment:
    """Raw output of an OCR engine, before normalization into a :class:`Token`."""

    text: str
    score: float
    bbox: BBox


@dataclass
class PageImage:
    """A rasterized page ready for preprocessing / OCR."""

    page_index: int
    image: np.ndarray  # HxWxC, uint8
    dpi: int


@dataclass
class PageRoute:
    """Per-page routing decision from stage 1."""

    page_index: int
    route: RouteType
    # Populated only when route == TEXT_LAYER; OCR pages are rasterized on demand.
    text_tokens: list[Token] | None = None


@dataclass
class RoutedDocument:
    """Full routing result: the source kind plus a per-page decision list."""

    source_type: str  # "pdf" | "image"
    pages: list[PageRoute] = field(default_factory=list)

    @property
    def needs_ocr(self) -> bool:
        return any(p.route is RouteType.OCR for p in self.pages)
