"""Tests for stage 2 — the PDF rasterizer."""

from __future__ import annotations

import fitz
import numpy as np

from expense_ocr.pipeline.rasterizer import rasterize


def _make_two_page_pdf() -> bytes:
    doc = fitz.open()
    for _ in range(2):
        doc.new_page()
    return doc.tobytes()


def test_rasterize_default_dpi_shape_and_dtype() -> None:
    data = _make_two_page_pdf()
    images = rasterize(data, [0], dpi=300)
    assert len(images) == 1
    page = images[0]
    assert page.page_index == 0
    assert page.dpi == 300
    assert page.image.dtype == np.uint8
    assert page.image.ndim == 3 and page.image.shape[2] == 3
    # A4 @ 300dpi ≈ 2479 x 3508; allow rounding slack
    assert 2400 <= page.image.shape[1] <= 2520
    assert 3400 <= page.image.shape[0] <= 3600


def test_dpi_scales_pixel_dimensions() -> None:
    data = _make_two_page_pdf()
    img72 = rasterize(data, [0], dpi=72)[0]
    # A4 in points is 595 x 842; at 72 dpi it's ~1:1
    assert abs(img72.image.shape[1] - 595) <= 2
    assert abs(img72.image.shape[0] - 842) <= 2


def test_only_requested_pages_returned_in_order() -> None:
    data = _make_two_page_pdf()
    images = rasterize(data, [1])
    assert len(images) == 1
    assert images[0].page_index == 1


def test_default_dpi_from_config_is_300() -> None:
    data = _make_two_page_pdf()
    assert rasterize(data, [0])[0].dpi == 300
