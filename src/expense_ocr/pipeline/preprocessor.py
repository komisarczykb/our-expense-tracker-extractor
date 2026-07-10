"""Stage 3 — Preprocessor (OpenCV).

Cleans up photos of receipts before OCR: crop to the receipt, deskew, and
flatten perspective-warped shots. Tunable per OCR engine via
:class:`PreprocessProfile` — deep-learning OCR (RapidOCR/PaddleOCR) wants light
cleanup, not heavy binarization, so the default profile leaves binarization off.

Every step is defensive: if a feature (contour, quad) can't be detected the step
is a no-op, so the function never crashes on an atypical image. Image quality is
measured and tuned later through the evaluation harness.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .types import PageImage


@dataclass(frozen=True)
class PreprocessProfile:
    crop_to_contour: bool = True
    deskew: bool = True
    perspective_warp: bool = True
    denoise: float = 0.0  # luminance strength; 0 disables
    binarize: bool = False
    # Ignore deskew angles larger than this (likely a misdetection, not skew).
    deskew_max_angle: float = 15.0


# Deep-learning OCR: light cleanup, no binarization.
RAPID_OCR_PROFILE = PreprocessProfile(
    crop_to_contour=True,
    deskew=True,
    perspective_warp=True,
    denoise=0.0,
    binarize=False,
)

# Phone photo of a receipt: already tightly framed, so crop-to-contour and
# perspective-warp do more harm than good (they may clip/crush columns). Deskew
# only; binarization stays off (deep-learning OCR prefers the raw luminance).
PHOTO_OCR_PROFILE = PreprocessProfile(
    crop_to_contour=False,
    deskew=True,
    perspective_warp=False,
    denoise=0.0,
    binarize=False,
)


def preprocess(page: PageImage, profile: PreprocessProfile) -> PageImage:
    """Apply ``profile`` to ``page`` and return a new :class:`PageImage`."""
    img = page.image
    if profile.denoise > 0:
        img = _denoise(img, profile.denoise)
    if profile.perspective_warp:
        quad = _detect_quad(img)
        if quad is not None:
            img = _warp_quad(img, quad)
        elif profile.crop_to_contour:
            img = _crop_to_largest(img)
    elif profile.crop_to_contour:
        img = _crop_to_largest(img)
    if profile.deskew:
        img = _deskew(img, profile)
    if profile.binarize:
        img = _binarize(img)
    img = np.ascontiguousarray(_ensure_three_channels(img).astype(np.uint8))
    return PageImage(page_index=page.page_index, image=img, dpi=page.dpi)


# ---- individual steps ---------------------------------------------------------


def _to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img


def _edges(gray: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.Canny(blur, 50, 150)


def _largest_contour(mask: np.ndarray, min_area_frac: float = 0.0) -> np.ndarray | None:
    h, w = mask.shape[:2]
    min_area = min_area_frac * h * w
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def _crop_to_largest(img: np.ndarray) -> np.ndarray:
    cnt = _largest_contour(_edges(_to_gray(img)))
    if cnt is None:
        return img
    x, y, w, h = cv2.boundingRect(cnt)
    if w < 10 or h < 10:
        return img
    return img[y : y + h, x : x + w]


def _detect_quad(img: np.ndarray) -> np.ndarray | None:
    """Return an ordered 4-point quad of the document, or None."""
    cnt = _largest_contour(_edges(_to_gray(img)), min_area_frac=0.05)
    if cnt is None or len(cnt) < 4:
        return None
    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
    if len(approx) != 4:
        return None
    return _order_points(approx.reshape(4, 2).astype(np.float32))


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1)  # y - x
    rect[0] = pts[np.argmin(s)]   # TL: min x+y
    rect[2] = pts[np.argmax(s)]   # BR: max x+y
    rect[1] = pts[np.argmin(d)]   # TR: min y-x
    rect[3] = pts[np.argmax(d)]   # BL: max y-x
    return rect


def _warp_quad(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    tl, tr, br, bl = quad
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if width <= 0 or height <= 0:
        return img
    dst = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32
    )
    matrix = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(img, matrix, (width, height))


def _deskew(img: np.ndarray, profile: PreprocessProfile) -> np.ndarray:
    cnt = _largest_contour(_edges(_to_gray(img)))
    if cnt is None or len(cnt) < 5:
        return img
    angle = cv2.minAreaRect(cnt)[-1]
    # Normalize minAreaRect's [-90, 0) angle to a signed correction.
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    if abs(angle) < 0.5 or abs(angle) > profile.deskew_max_angle:
        return img
    h, w = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _denoise(img: np.ndarray, strength: float) -> np.ndarray:
    if img.ndim == 2:
        img = _ensure_three_channels(img)
    return cv2.fastNlMeansDenoisingColored(img, None, strength, strength, 7, 21)


def _binarize(img: np.ndarray) -> np.ndarray:
    gray = _to_gray(img)
    th = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 31, 15
    )
    return _ensure_three_channels(th)


def _ensure_three_channels(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.shape[2] == 1:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return img[:, :, :3] if img.shape[2] >= 3 else img
