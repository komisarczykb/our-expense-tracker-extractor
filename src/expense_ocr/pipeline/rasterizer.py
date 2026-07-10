"""Stage 2 — Rasterizer.

Renders the OCR-bound pages of a PDF to numpy images at a configurable DPI.
Only pages the router flagged for OCR are rasterized; born-digital pages skip
this stage entirely and never touch OCR.
"""

from __future__ import annotations

import fitz  # PyMuPDF
import numpy as np

from ..config import PIPELINE_CONFIG
from .types import PageImage


def rasterize(
    data: bytes,
    page_indices: list[int],
    *,
    dpi: int = PIPELINE_CONFIG.rasterizer.dpi,
) -> list[PageImage]:
    """Render the given PDF page indices to RGB uint8 images at ``dpi``.

    Pages are returned in the order requested; each carries its original page
    index so downstream stages can recombine multi-page documents.
    """
    scale = dpi / 72.0
    matrix = fitz.Matrix(scale, scale)
    out: list[PageImage] = []
    with fitz.open(stream=data, filetype="pdf") as doc:
        for index in page_indices:
            page = doc[index]
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            out.append(PageImage(page_index=index, image=_pixmap_to_array(pix), dpi=dpi))
    return out


def _pixmap_to_array(pix: fitz.Pixmap) -> np.ndarray:
    """Convert a PyMuPDF Pixmap to an HxWx3 uint8 RGB array (stride-safe)."""
    stride = pix.stride  # bytes per row, may exceed width * n if padded
    buf = np.frombuffer(pix.samples, dtype=np.uint8, count=stride * pix.height)
    rows = buf.reshape(pix.height, stride)[:, : pix.width * pix.n].reshape(pix.height, pix.width, pix.n)
    rgb = rows[:, :, :3] if pix.n >= 3 else np.repeat(rows[:, :, :1], 3, axis=2)
    return np.ascontiguousarray(rgb)
