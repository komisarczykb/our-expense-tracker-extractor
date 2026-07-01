"""Tests for the internal pipeline carrier types."""

from __future__ import annotations

from expense_ocr.pipeline.types import BBox, PageRoute, RoutedDocument, RouteType


def test_bbox_from_rect_geometry() -> None:
    b = BBox.from_rect(10, 20, 110, 50)
    assert b.x0 == 10 and b.y0 == 20
    assert b.x1 == 110 and b.y1 == 50
    assert b.width == 100 and b.height == 30
    assert b.cx == 60 and b.cy == 35
    assert len(b.points) == 4


def test_routed_document_needs_ocr() -> None:
    doc = RoutedDocument(
        source_type="pdf",
        pages=[PageRoute(0, RouteType.TEXT_LAYER), PageRoute(1, RouteType.OCR)],
    )
    assert doc.needs_ocr is True
    assert RoutedDocument(source_type="image", pages=[PageRoute(0, RouteType.OCR)]).needs_ocr is True
    assert RoutedDocument(
        source_type="pdf", pages=[PageRoute(0, RouteType.TEXT_LAYER)]
    ).needs_ocr is False
