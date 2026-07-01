"""Tests for stage 1 — the text-layer vs OCR router."""

from __future__ import annotations

import io

import fitz
import pytest
from PIL import Image

from expense_ocr.pipeline.router import UnsupportedInputError, route_document
from expense_ocr.pipeline.types import RouteType


def _make_text_pdf(text: str = "Paragon fiskalny przykladowy tekst do analizy i routingu") -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=12)
    return doc.tobytes()


def _make_empty_pdf() -> bytes:
    doc = fitz.open()
    doc.new_page()
    return doc.tobytes()


def _make_mixed_pdf() -> bytes:
    doc = fitz.open()
    p0 = doc.new_page()
    p0.insert_text((72, 72), "Paragon fiskalny przykladowy tekst do analizy i routingu", fontsize=12)
    doc.new_page()  # page 2: empty / image-only
    return doc.tobytes()


def _make_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (255, 255, 255)).save(buf, "PNG")
    return buf.getvalue()


def test_text_pdf_routed_to_text_layer_with_tokens() -> None:
    data = _make_text_pdf()
    routed = route_document(data, "application/pdf")
    assert routed.source_type == "pdf"
    assert len(routed.pages) == 1
    page = routed.pages[0]
    assert page.route is RouteType.TEXT_LAYER
    assert page.text_tokens and len(page.text_tokens) > 0
    tok = page.text_tokens[0]
    assert tok.score == 1.0
    assert tok.bbox.x1 > tok.bbox.x0  # geometry carried through


def test_empty_pdf_page_routed_to_ocr() -> None:
    routed = route_document(_make_empty_pdf(), "application/pdf")
    assert routed.pages[0].route is RouteType.OCR
    assert routed.pages[0].text_tokens is None
    assert routed.needs_ocr


def test_image_routed_to_ocr() -> None:
    routed = route_document(_make_png(), "image/png")
    assert routed.source_type == "image"
    assert len(routed.pages) == 1
    assert routed.pages[0].route is RouteType.OCR
    assert routed.needs_ocr


def test_mixed_pdf_routes_per_page() -> None:
    routed = route_document(_make_mixed_pdf(), "application/pdf")
    assert [p.route for p in routed.pages] == [RouteType.TEXT_LAYER, RouteType.OCR]
    assert routed.needs_ocr is True
    # text-layer page still carries tokens; ocr page does not
    assert routed.pages[0].text_tokens is not None
    assert routed.pages[1].text_tokens is None


def test_pdf_detected_by_magic_bytes_without_mime() -> None:
    routed = route_document(_make_text_pdf(), "application/octet-stream")
    assert routed.source_type == "pdf"


def test_image_detected_by_magic_bytes_without_mime() -> None:
    routed = route_document(_make_png(), "application/octet-stream")
    assert routed.source_type == "image"


def test_unsupported_input_raises() -> None:
    with pytest.raises(UnsupportedInputError):
        route_document(b"not a real document at all", "text/plain")


def test_min_text_chars_threshold_is_tunable() -> None:
    # 30 chars of text: below 50 -> OCR, at default 20 -> text layer
    data = _make_text_pdf("a" * 30)
    assert route_document(data, "application/pdf", min_text_chars=50).pages[0].route is RouteType.OCR
    assert route_document(data, "application/pdf").pages[0].route is RouteType.TEXT_LAYER
