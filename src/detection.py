from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import logging

import cv2
import numpy as np

from .crop import expand_quad, order_points, warp_perspective

LOGGER = logging.getLogger(__name__)


@dataclass
class DetectionResult:
    source_path: Path
    corners: list[list[float]]
    confidence: float
    method: str
    cropped_bgr: np.ndarray
    debug_bgr: np.ndarray
    warning: str = ""


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def write_image(path: Path, image_bgr: np.ndarray, quality: int = 94) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    elif suffix == ".png":
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 3]
    else:
        params = []
    ok, data = cv2.imencode(suffix, image_bgr, params)
    if not ok:
        raise ValueError(f"Could not encode image: {path}")
    data.tofile(str(path))


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def _resize_for_detection(image: np.ndarray, max_side: int = 1500) -> tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale == 1.0:
        return image.copy(), 1.0
    return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA), scale


def _quad_from_contour(contour: np.ndarray) -> np.ndarray:
    perimeter = cv2.arcLength(contour, True)
    for epsilon in (0.015, 0.02, 0.03, 0.04, 0.055, 0.075):
        approx = cv2.approxPolyDP(contour, epsilon * perimeter, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype("float32")
    box = cv2.boxPoints(cv2.minAreaRect(contour))
    return box.astype("float32")


def _score_quad(quad: np.ndarray, image_shape: tuple[int, int, int], contour_area: float) -> float:
    h, w = image_shape[:2]
    image_area = float(h * w)
    rect = order_points(quad)
    side_w = max(np.linalg.norm(rect[1] - rect[0]), np.linalg.norm(rect[2] - rect[3]))
    side_h = max(np.linalg.norm(rect[3] - rect[0]), np.linalg.norm(rect[2] - rect[1]))
    if side_w <= 1 or side_h <= 1:
        return 0.0
    fill = min(1.0, contour_area / max(1.0, side_w * side_h))
    area_ratio = contour_area / image_area
    aspect = max(side_w, side_h) / max(1.0, min(side_w, side_h))
    aspect_score = max(0.0, 1.0 - abs(aspect - 1.48) / 0.65)
    size_score = min(1.0, area_ratio / 0.35) if area_ratio < 0.35 else max(0.35, 1.0 - (area_ratio - 0.72))
    border_margin = min(h, w) * 0.025
    touches_border = (
        np.any(rect[:, 0] <= border_margin)
        or np.any(rect[:, 0] >= w - border_margin)
        or np.any(rect[:, 1] <= border_margin)
        or np.any(rect[:, 1] >= h - border_margin)
    )
    border_penalty = 0.22 if touches_border and area_ratio < 0.82 else 0.0
    return float(np.clip(0.45 * fill + 0.35 * aspect_score + 0.20 * size_score - border_penalty, 0.0, 1.0))


def _find_by_edges(small: np.ndarray) -> tuple[np.ndarray | None, float, str]:
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 130)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8), iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return _best_contour_quad(contours, small, "edge")


def _find_by_background_difference(small: np.ndarray) -> tuple[np.ndarray | None, float, str]:
    # Estimate the background from image borders. This works well for future solid backgrounds
    # and is still helpful on carpet because the comic usually differs strongly in saturation/value.
    h, w = small.shape[:2]
    border = max(12, int(min(h, w) * 0.04))
    border_pixels = np.concatenate(
        [
            small[:border, :, :].reshape(-1, 3),
            small[-border:, :, :].reshape(-1, 3),
            small[:, :border, :].reshape(-1, 3),
            small[:, -border:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_color = np.median(border_pixels, axis=0).astype(np.uint8)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    bg_lab = cv2.cvtColor(bg_color.reshape(1, 1, 3), cv2.COLOR_BGR2LAB).reshape(3).astype(np.float32)
    delta = np.linalg.norm(lab.astype(np.float32) - bg_lab, axis=2)
    delta = cv2.GaussianBlur(delta.astype(np.uint8), (7, 7), 0)
    _, mask = cv2.threshold(delta, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8), iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return _best_contour_quad(contours, small, "background")


def _best_contour_quad(contours: list[np.ndarray], image: np.ndarray, method: str) -> tuple[np.ndarray | None, float, str]:
    h, w = image.shape[:2]
    min_area = h * w * 0.08
    max_area = h * w * 0.90
    candidates: list[tuple[float, np.ndarray]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue
        hull = cv2.convexHull(contour)
        quad = _quad_from_contour(hull)
        score = _score_quad(quad, image.shape, area)
        if score > 0:
            candidates.append((score, quad))
    if not candidates:
        return None, 0.0, method
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1], candidates[0][0], method


def _background_lab(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    border = max(12, int(min(h, w) * 0.04))
    border_pixels = np.concatenate(
        [
            image[:border, :, :].reshape(-1, 3),
            image[-border:, :, :].reshape(-1, 3),
            image[:, :border, :].reshape(-1, 3),
            image[:, -border:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_color = np.median(border_pixels, axis=0).astype(np.uint8)
    return cv2.cvtColor(bg_color.reshape(1, 1, 3), cv2.COLOR_BGR2LAB).reshape(3).astype(np.float32)


def _extend_bottom_for_attached_strip(image: np.ndarray, quad: np.ndarray) -> np.ndarray:
    rect = order_points(quad)
    tl, tr, br, bl = rect
    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)
    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)
    if min(width_top, width_bottom, height_left, height_right) <= 1:
        return rect
    # Only apply this conservative fix to almost upright rectangles. It catches
    # backing boards with a coloured comic strip below without disturbing skewed crops.
    top_slope = abs(tr[1] - tl[1]) / width_top
    bottom_slope = abs(br[1] - bl[1]) / width_bottom
    side_slope = max(abs(bl[0] - tl[0]), abs(br[0] - tr[0])) / max(height_left, height_right)
    if max(top_slope, bottom_slope, side_slope) > 0.08:
        return rect
    h, w = image.shape[:2]
    x1 = int(max(0, min(bl[0], tl[0]) + 0.08 * min(width_top, width_bottom)))
    x2 = int(min(w - 1, max(br[0], tr[0]) - 0.08 * min(width_top, width_bottom)))
    y_start = int(min(h - 1, max(bl[1], br[1]) + 1))
    max_extra = int(min(h - y_start - 1, max(height_left, height_right) * 0.28))
    if max_extra < 12 or x2 <= x1:
        return rect
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_lab = _background_lab(image)
    last_object_y = y_start - 1
    quiet_rows = 0
    for y in range(y_start, y_start + max_extra):
        row = lab[y, x1:x2]
        delta = np.linalg.norm(row - bg_lab, axis=1)
        # Median colour difference ignores carpet speckles and small shadows.
        if float(np.median(delta)) > 16.0:
            last_object_y = y
            quiet_rows = 0
        else:
            quiet_rows += 1
            if quiet_rows >= 10:
                break
    extra = last_object_y - y_start + 1
    if extra > max(18, 0.035 * max(height_left, height_right)):
        rect[2, 1] = min(h - 1, rect[2, 1] + extra)
        rect[3, 1] = min(h - 1, rect[3, 1] + extra)
    return order_points(rect)


def detect_and_crop(path: Path, padding_percent: float = 1.5, manual_corners: list[list[float]] | None = None) -> DetectionResult:
    image = read_image(path)
    small, scale = _resize_for_detection(image)
    if manual_corners:
        quad = np.array(manual_corners, dtype="float32")
        confidence = 1.0
        method = "manual"
    else:
        edge_quad, edge_score, edge_method = _find_by_edges(small)
        bg_quad, bg_score, bg_method = _find_by_background_difference(small)
        quad, confidence, method = (edge_quad, edge_score, edge_method) if edge_score >= bg_score else (bg_quad, bg_score, bg_method)
        if quad is None:
            h, w = image.shape[:2]
            margin = int(min(h, w) * 0.08)
            quad = np.array([[margin, margin], [w - margin, margin], [w - margin, h - margin], [margin, h - margin]], dtype="float32")
            scale = 1.0
            confidence = 0.0
            method = "fallback"
    # Manual corners are already recorded in full-size source-image pixels.
    # Auto-detected corners are found on the resized detection image and must
    # be scaled back up. Mixing those paths was causing manual crops to jump
    # far down/right on high-resolution photos.
    full_quad = order_points(quad if manual_corners else quad / scale)
    if not manual_corners:
        full_quad = _extend_bottom_for_attached_strip(image, full_quad)
    padded_quad = full_quad if manual_corners else expand_quad(full_quad, padding_percent, image.shape)
    cropped = warp_perspective(image, padded_quad)
    debug = image.copy()
    color = (0, 220, 0) if confidence >= 0.65 else (0, 180, 255)
    cv2.polylines(debug, [padded_quad.astype(np.int32)], True, color, 8)
    label = f"{method} {confidence:.2f}"
    cv2.putText(debug, label, (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 2.0, color, 5, cv2.LINE_AA)
    warning = "" if confidence >= 0.55 else "Low-confidence crop: review corners."
    LOGGER.info("Detected %s with %s confidence %.2f", path.name, method, confidence)
    return DetectionResult(path, padded_quad.tolist(), confidence, method, cropped, debug, warning)
