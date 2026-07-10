"""Tests for stage 3 — the OpenCV preprocessor.

CV heuristics are validated on controlled synthetic images (deterministic); real
receipt quality is measured later through the eval harness.
"""

from __future__ import annotations

import cv2
import numpy as np

from expense_ocr.pipeline.preprocessor import (
    PHOTO_OCR_PROFILE,
    RAPID_OCR_PROFILE,
    PreprocessProfile,
    _binarize,
    _deskew,
    _ensure_three_channels,
    _order_points,
    _warp_quad,
    preprocess,
)
from expense_ocr.pipeline.types import PageImage


def _page(img: np.ndarray, idx: int = 0) -> PageImage:
    return PageImage(page_index=idx, image=np.ascontiguousarray(img.astype(np.uint8)), dpi=300)


def test_noop_profile_returns_unchanged_pixels() -> None:
    img = np.random.randint(0, 255, (60, 80, 3), dtype=np.uint8)
    profile = PreprocessProfile(
        crop_to_contour=False, deskew=False, perspective_warp=False, denoise=0.0, binarize=False
    )
    out = preprocess(_page(img), profile)
    assert np.array_equal(out.image, img)


def test_rapid_ocr_profile_is_light() -> None:
    assert RAPID_OCR_PROFILE.binarize is False
    assert RAPID_OCR_PROFILE.denoise == 0.0
    assert RAPID_OCR_PROFILE.crop_to_contour is True
    assert RAPID_OCR_PROFILE.deskew is True
    assert RAPID_OCR_PROFILE.perspective_warp is True


def test_photo_ocr_profile_is_light_and_unchanged() -> None:
    # Photos are already tightly framed: no warp/crop, deskew only.
    assert PHOTO_OCR_PROFILE.perspective_warp is False
    assert PHOTO_OCR_PROFILE.crop_to_contour is False
    assert PHOTO_OCR_PROFILE.deskew is True
    assert PHOTO_OCR_PROFILE.binarize is False
    assert PHOTO_OCR_PROFILE.denoise == 0.0


def test_crop_isolates_the_receipt_rectangle() -> None:
    bg = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.rectangle(bg, (50, 60), (150, 140), (255, 255, 255), -1)  # 100x80 white block
    profile = PreprocessProfile(
        crop_to_contour=True, deskew=False, perspective_warp=False, denoise=0.0, binarize=False
    )
    out = preprocess(_page(bg), profile)
    assert 95 <= out.image.shape[1] <= 105  # ~100 wide
    assert 75 <= out.image.shape[0] <= 85   # ~80 tall


def test_order_points_orders_corners_tl_tr_br_bl() -> None:
    pts = np.array([[149, 141], [49, 59], [149, 59], [49, 141]], dtype=np.float32)  # shuffled
    tl, tr, br, bl = _order_points(pts)
    assert tuple(tl) == (49, 59)
    assert tuple(tr) == (149, 59)
    assert tuple(br) == (149, 141)
    assert tuple(bl) == (49, 141)


def test_warp_quad_on_full_frame_preserves_size() -> None:
    img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    quad = _order_points(np.array([[0, 0], [99, 0], [99, 99], [0, 99]], dtype=np.float32))
    out = _warp_quad(img, quad)
    assert out.shape[:2] == (99, 99)


def test_binarize_returns_three_channels() -> None:
    img = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
    out = _binarize(img)
    assert out.ndim == 3 and out.shape[2] == 3


def test_ensure_three_channels_promotes_grayscale() -> None:
    gray = np.zeros((10, 10), dtype=np.uint8)
    assert _ensure_three_channels(gray).shape == (10, 10, 3)


def test_deskew_runs_on_rotated_image_without_crash() -> None:
    bg = np.zeros((300, 300, 3), dtype=np.uint8)
    cv2.rectangle(bg, (60, 120), (240, 180), (255, 255, 255), -1)
    h, w = bg.shape[:2]
    rot = cv2.warpAffine(
        bg, cv2.getRotationMatrix2D((w / 2, h / 2), 8, 1.0), (w, h), borderValue=(0, 0, 0)
    )
    out = _deskew(rot, RAPID_OCR_PROFILE)
    assert out.shape[:2] == (h, w)


def test_preprocess_never_crashes_on_uniform_image() -> None:
    blank = np.zeros((50, 50, 3), dtype=np.uint8)
    out = preprocess(_page(blank), RAPID_OCR_PROFILE)
    assert out.image.ndim == 3 and out.image.dtype == np.uint8
