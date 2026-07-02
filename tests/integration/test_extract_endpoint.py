"""Integration tests for POST /extract and the runner end-to-end.

The text-PDF path exercises the full pipeline without OCR (the OCR extra isn't
installed in the dev env). The image path asserts the 503 returned when OCR is
absent, and the key path uses an injected fetcher.
"""

from __future__ import annotations

import importlib.util
import io

import fitz
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from expense_ocr.app import create_app

_RAPID_INSTALLED = importlib.util.find_spec("rapidocr_onnxruntime") is not None


def _receipt_text_pdf() -> bytes:
    """A multi-line, column-aligned receipt as a born-digital PDF (no OCR needed)."""
    doc = fitz.open()
    page = doc.new_page()
    rows = [
        (60, [("Sklep Testowy", 40)]),
        (80, [("NIP 1234563224", 40)]),
        (100, [("01.07.2026", 40)]),
        (130, [("Nazwa", 40), ("Ilosc", 200), ("Cena", 280), ("Wartosc", 360), ("PTU", 450)]),
        (155, [("Mleko", 40), ("2", 205), ("3,50", 280), ("7,00", 360), ("A", 455)]),
        (180, [("Chleb", 40), ("1", 205), ("4,20", 280), ("4,20", 360), ("A", 455)]),
        (215, [("SUMA", 360), ("11,20", 430)]),
        (245, [("PTU", 40), ("Stawka", 120), ("Netto", 230), ("VAT", 330), ("Brutto", 430)]),
        (263, [("A", 40), ("23%", 120), ("9,11", 230), ("2,09", 330), ("11,20", 430)]),
    ]
    for y, cells in rows:
        for text, x in cells:
            page.insert_text((x, y), text, fontsize=10)
    return doc.tobytes()


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (255, 255, 255)).save(buf, "PNG")
    return buf.getvalue()


def test_health() -> None:
    client = TestClient(create_app())
    assert client.get("/health").status_code == 200


def test_extract_text_pdf_parses_items_and_totals() -> None:
    client = TestClient(create_app())
    resp = client.post("/extract", files={"file": ("receipt.pdf", _receipt_text_pdf(), "application/pdf")})
    assert resp.status_code == 200, resp.text
    body = resp.json()

    assert body["processing"]["route"] == "pdf_text_layer"
    assert body["processing"]["engine"] == "text_layer"
    assert body["seller"]["nip"] == "1234563224"
    assert body["seller"]["name"] == "Sklep Testowy"
    assert body["totals"]["total"] == "11.20"
    assert body["document"]["document_type"] == "receipt"
    assert body["document"]["issue_date"] == "2026-07-01"

    items = body["line_items"]
    assert len(items) == 2
    assert items[0]["name"] == "Mleko"
    assert items[0]["quantity"] == "2"
    assert items[0]["unit_price"] == "3.50"
    assert items[0]["line_total"] == "7.00"
    assert items[0]["vat_rate"] == "23"
    assert items[1]["name"] == "Chleb"


def test_extract_image_returns_503_without_ocr() -> None:
    if _RAPID_INSTALLED:
        pytest.skip("rapidocr is installed; the 503 (OCR-absent) path can't be exercised")
    client = TestClient(create_app())
    resp = client.post("/extract", files={"file": ("r.png", _png_bytes(), "image/png")})
    assert resp.status_code == 503


def test_extract_requires_file_or_key() -> None:
    client = TestClient(create_app())
    resp = client.post("/extract")
    assert resp.status_code == 400


def test_key_path_with_injected_fetcher() -> None:
    pdf = _receipt_text_pdf()

    class _FakeFetcher:
        def fetch(self, key):
            assert key == "receipts/2026/01.pdf"
            return pdf, "application/pdf"

    client = TestClient(create_app(storage_fetcher=_FakeFetcher()))
    resp = client.post("/extract", data={"key": "receipts/2026/01.pdf"})
    assert resp.status_code == 200, resp.text
    assert resp.json()["seller"]["nip"] == "1234563224"
