"""Pipeline orchestrator — wires stages 1-8 into an :class:`ExtractResponse`.

This is the only place the stages are composed; each stage remains independently
testable. The runner also records processing provenance (route, engine, DPI,
timings) so the evaluation harness can compare configurations.
"""

from __future__ import annotations

import io
import time

import cv2
import numpy as np

from ..schema.response import (
    DocumentMeta,
    DocumentTotals,
    ExtractResponse,
    LineItem,
    ProcessingInfo,
    Seller,
    VatSummaryEntry,
    Warning,
)
from ..settings import SETTINGS, Settings
from .layout import reconstruct_layout
from .normalization import normalize_document
from .ocr import get_engine
from .preprocessor import PHOTO_OCR_PROFILE, preprocess
from .rasterizer import rasterize
from .router import route_document
from .structuring import structure
from .types import BBox as TypesBBox
from .types import PageImage, RouteType, Token
from .validation import validate


def run_extraction(
    data: bytes, mime_type: str, *, settings: Settings = SETTINGS
) -> ExtractResponse:
    timings: dict[str, float] = {}

    # Stage 1 — route
    t0 = time.perf_counter()
    routed = route_document(data, mime_type)
    timings["router"] = round((time.perf_counter() - t0) * 1000, 2)

    text_pages = {p.page_index: p.text_tokens for p in routed.pages if p.route is RouteType.TEXT_LAYER}
    ocr_indices = [p.page_index for p in routed.pages if p.route is RouteType.OCR]

    # Stages 2-4 — rasterize + preprocess + OCR (only for image-only pages)
    ocr_tokens: dict[int, list[Token]] = {}
    engine_label = "text_layer"
    dpi = None
    preprocessing: list[str] = []
    if ocr_indices:
        engine = get_engine(settings.ocr_engine_name)
        engine_label = engine.name
        # Photos are already tightly framed (no warp/crop); PDFs keep the engine
        # default. Override BEFORE building the preprocessing flag list so the
        # reported `processing.preprocessing` reflects what actually ran.
        base = engine.preprocess_profile()
        profile = PHOTO_OCR_PROFILE if routed.source_type == "image" else base
        preprocessing = [
            k for k, on in {
                "crop": profile.crop_to_contour, "deskew": profile.deskew,
                "perspective_warp": profile.perspective_warp,
                "denoise": profile.denoise > 0, "binarize": profile.binarize,
            }.items() if on
        ]
        if routed.source_type == "image":
            # Photo input: decode the image directly (no PDF rasterization).
            dpi = None
            t0 = time.perf_counter()
            images = _decode_image(data, settings=settings)
            timings["decode"] = round((time.perf_counter() - t0) * 1000, 2)
        else:
            dpi = settings.ocr_dpi
            t0 = time.perf_counter()
            images = rasterize(data, ocr_indices, dpi=dpi)
            timings["rasterize"] = round((time.perf_counter() - t0) * 1000, 2)
        for img in images:
            t0 = time.perf_counter()
            pre = preprocess(img, profile)
            frags = engine.recognize(pre)
            timings.setdefault("ocr", 0.0)
            timings["ocr"] = round(timings["ocr"] + (time.perf_counter() - t0) * 1000, 2)
            ocr_tokens[img.page_index] = [
                Token(text=f.text, score=f.score, bbox=f.bbox, page_index=img.page_index)
                for f in frags
            ]

    # Assemble per-page token streams in page order (text-layer OR ocr)
    pages_tokens = [
        text_pages.get(p.page_index) or ocr_tokens.get(p.page_index) or []
        for p in routed.pages
    ]

    # Stages 5-8 — layout, structuring, normalization, validation
    t0 = time.perf_counter()
    layout = reconstruct_layout(pages_tokens)
    doc = structure(layout)
    doc = normalize_document(doc)
    doc = validate(doc)
    timings["post"] = round((time.perf_counter() - t0) * 1000, 2)

    if ocr_indices and text_pages:
        route_kind = "mixed"
    elif ocr_indices:
        route_kind = "ocr"
    else:
        route_kind = "pdf_text_layer"

    return _build_response(doc, route_kind, engine_label, dpi, len(routed.pages), preprocessing, timings)


def _decode_image(data: bytes, *, settings: Settings = SETTINGS) -> list[PageImage]:
    """Decode raw image bytes (photo input) into a single-page PageImage."""
    from PIL import Image

    img = np.array(Image.open(io.BytesIO(data)).convert("RGB"))
    img = _upscale_if_small(img, settings)
    return [PageImage(page_index=0, image=img, dpi=0)]


def _upscale_if_small(img: np.ndarray, settings: Settings) -> np.ndarray:
    """Upscale small photos so the OCR text detector sees usable resolution.

    No-op above ``ocr_min_image_dim``; uses cubic interpolation. Pure/testable:
    operates on a bare ndarray and returns the (possibly resized) ndarray.
    """
    if min(img.shape[:2]) < settings.ocr_min_image_dim:
        img = cv2.resize(
            img,
            None,
            fx=settings.ocr_upscale_factor,
            fy=settings.ocr_upscale_factor,
            interpolation=cv2.INTER_CUBIC,
        )
    return img


def _build_response(doc, route_kind, engine, dpi, page_count, preprocessing, timings) -> ExtractResponse:
    line_items = [_to_line_item(i, it) for i, it in enumerate(doc.items)]
    item_confidences = [it.confidence for it in doc.items]
    if item_confidences:
        overall = min(item_confidences)
        if doc.warnings:
            overall = min(overall, 0.9)
    else:
        # Nothing extracted: not high-confidence regardless of doc-level warnings.
        overall = 0.0

    return ExtractResponse(
        document=DocumentMeta(
            document_type=doc.document_type,
            doc_number=doc.doc_number,
            issue_date=doc.issue_date,
            currency=doc.currency,
            price_basis=doc.price_basis,
        ),
        seller=Seller(name=doc.seller_name, nip=doc.seller_nip_raw, address=doc.seller_address),
        totals=DocumentTotals(
            total=doc.total,
            subtotal=doc.subtotal,
            total_net=doc.total_net,
            total_vat=doc.total_vat,
            currency=doc.currency,
        ),
        vat_summary=[
            VatSummaryEntry(rate=e.rate, letter=e.letter, net=e.net, vat=e.vat, gross=e.gross)
            for e in doc.vat_legend.values()
        ],
        line_items=line_items,
        confidence=round(overall, 3),
        warnings=[_to_warning(w) for w in doc.warnings],
        processing=ProcessingInfo(
            route=route_kind,
            engine=engine,
            dpi=dpi,
            page_count=page_count,
            preprocessing=preprocessing,
            stage_timings_ms=timings,
        ),
    )


def _to_line_item(index: int, item) -> LineItem:
    return LineItem(
        name=item.name or "",
        quantity=item.quantity,
        unit=item.unit,
        unit_price=item.unit_price,
        line_total=item.line_total,
        vat_rate=item.vat_rate,
        vat_letter=item.vat_letter,
        confidence=round(item.confidence, 3),
        bbox=_to_schema_bbox(item.bbox),
        fields_confidence=item.fields_confidence or None,
        warnings=[_to_warning(w) for w in item.warnings],
    )


def _to_schema_bbox(bbox: TypesBBox | None):
    if bbox is None:
        return None
    from ..schema.common import BBox

    return BBox(points=[[float(x), float(y)] for x, y in bbox.points])


def _to_warning(w) -> Warning:
    return Warning(
        code=w.get("code", "UNKNOWN"),
        message=w.get("message", ""),
        severity=w.get("severity", "warning"),
        location=w.get("location"),
        detail=w.get("detail"),
    )
