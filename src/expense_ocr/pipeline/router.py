"""Stage 1 — Router.

Decides, per page, whether text can be lifted directly from the PDF's text
layer (fast, exact) or whether the page must be rasterized and OCR'd. Both
outcomes eventually become a :class:`~expense_ocr.pipeline.types.Token` stream;
a text-layer page is converted to tokens here, an OCR page is flagged for
stages 2–4.

Images (photos) are always OCR. PDFs are inspected page by page so mixed
documents (some pages born-digital, some scanned) are handled correctly.
"""

from __future__ import annotations

import fitz  # PyMuPDF

from ..config import PIPELINE_CONFIG
from .types import BBox, PageRoute, RoutedDocument, RouteType, Token

_PDF_MIMES = {"application/pdf"}
_IMAGE_MIMES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/tiff",
    "image/webp",
    "image/bmp",
    "image/gif",
}


class UnsupportedInputError(ValueError):
    """Raised when the input type cannot be routed (maps to HTTP 415)."""


def route_document(
    data: bytes,
    mime_type: str,
    *,
    min_text_chars: int = PIPELINE_CONFIG.router.min_text_chars,
) -> RoutedDocument:
    """Route ``data`` to text-layer or OCR per page.

    Raises :class:`UnsupportedInputError` if the input is neither a PDF nor a
    recognized image.
    """
    mime = (mime_type or "").lower().split(";")[0].strip()
    kind = _detect_kind(data, mime)
    if kind == "pdf":
        return _route_pdf(data, min_text_chars)
    if kind == "image":
        return RoutedDocument(source_type="image", pages=[PageRoute(0, RouteType.OCR)])
    raise UnsupportedInputError(f"unsupported input (mime={mime_type!r})")


def _detect_kind(data: bytes, mime: str) -> str | None:
    """pdf / image / None, preferring the declared mime and falling back to magic bytes."""
    if mime in _PDF_MIMES or data[:5] == b"%PDF-":
        return "pdf"
    if mime in _IMAGE_MIMES:
        return "image"
    # Sniff by magic bytes when the mime is missing or generic (e.g. octet-stream).
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image"
    if data[:2] == b"\xff\xd8":  # JPEG
        return "image"
    if data[:4] in (b"II*\x00", b"MM\x00*"):  # TIFF
        return "image"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":  # WEBP
        return "image"
    if data[:2] == b"BM":  # BMP
        return "image"
    return None


def _route_pdf(data: bytes, min_text_chars: int) -> RoutedDocument:
    pages: list[PageRoute] = []
    with fitz.open(stream=data, filetype="pdf") as doc:
        for index, page in enumerate(doc):
            words = page.get_text("words")  # (x0, y0, x1, y1, word, block, line, word_no)
            joined = " ".join(w[4] for w in words).strip()
            if len(joined) >= min_text_chars:
                tokens = [
                    Token(
                        text=w[4],
                        score=1.0,
                        bbox=BBox.from_rect(w[0], w[1], w[2], w[3]),
                        page_index=index,
                    )
                    for w in words
                    if w[4].strip()
                ]
                pages.append(PageRoute(index, RouteType.TEXT_LAYER, text_tokens=tokens))
            else:
                pages.append(PageRoute(index, RouteType.OCR))
    return RoutedDocument(source_type="pdf", pages=pages)
