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


def _resize_for_detection(image: np.ndarray, max_side: int = 850) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale == 1.0:
        return image
    return cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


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


def _background_candidates(small: np.ndarray):
    # Smoothing suppresses carpet texture. Scale each LAB channel by its
    # observed variation so shadows on the same backdrop stay connected.
    lab = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2LAB), (9, 9), 0).astype(np.float32)
    band = max(1, round(min(lab.shape[:2]) * 0.025))
    border = np.concatenate([strip.reshape(-1, 3) for strip in
                             (lab[:band], lab[-band:], lab[:, :band], lab[:, -band:])])
    center = np.median(border, axis=0)
    spread = np.maximum([7, 3, 3], 1.48 * np.median(np.abs(border - center), axis=0))
    distance = np.linalg.norm((lab - center) / spread, axis=2)
    mask = np.uint8(distance > 3.2) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    yield _best_contour_quad(contours, small, "background")

    # Tape, sleeve flaps and shadows can extend beyond a cover. Estimate the
    # main rectangle from rows and columns with sustained foreground coverage.
    def central_span(mask, axis):
        counts = np.count_nonzero(mask, axis=axis)
        indices = np.flatnonzero(counts > 0.64 * np.percentile(counts, 90))
        return (indices[0], indices[-1]) if indices.size else (0, 0)

    for foreground in (mask, distance > 6.0):
        left, right = central_span(foreground, 0)
        top, bottom = central_span(foreground, 1)
        quad = np.float32([[left, top], [right, top], [right, bottom], [left, bottom]])
        area = cv2.contourArea(quad)
        if 0.10 * mask.size < area < 0.92 * mask.size:
            yield quad, _score_quad(quad, small.shape, area), "background"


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


def _refine_edges(lab: np.ndarray, quad: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit each side to a consistent colour transition in a narrow strip."""
    quad = order_points(quad)
    lines = []
    support = []
    h, w = lab.shape[:2]
    radius = max(4, round(min(h, w) * 0.036))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    for a, b in zip(quad, np.roll(quad, -1, axis=0)):
        side = b - a
        normal = np.array([-side[1], side[0]]) / max(1, np.linalg.norm(side))
        samples = a + np.linspace(0.06, 0.94, 90, dtype=np.float32)[:, None] * side
        strip = samples[:, None, :] + offsets[None, :, None] * normal
        colors = cv2.remap(lab, strip.astype(np.float32), None, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        gradient = np.linalg.norm(colors[:, 4:] - colors[:, :-4], axis=2)
        # Prefer an equally strong transition near the estimated perimeter.
        peaks = np.argmax(gradient / (1 + abs(offsets[2:-2]) / radius), axis=1)
        positions = strip[np.arange(len(samples)), peaks + 2]
        strong = gradient[np.arange(len(samples)), peaks] > 10
        if strong.sum() < 12:
            return quad, 0.0
        vx, vy, x, y = cv2.fitLine(positions[strong], cv2.DIST_WELSCH, 0, 0.01, 0.01).ravel()
        line = np.array([-vy, vx, vy * x - vx * y])
        residuals = abs(positions @ line[:2] + line[2])
        support.append(float(np.mean(strong & (residuals < max(2, radius * 0.16)))))
        lines.append(line)
    intersections = np.cross(np.roll(lines, 1, axis=0), lines)
    if np.any(abs(intersections[:, 2]) < 0.1):
        return quad, 0.0
    corners = intersections[:, :2] / intersections[:, 2:]
    if np.max(np.linalg.norm(corners - quad, axis=1)) > 2.5 * radius:
        return quad, 0.0
    corners = np.clip(corners, [0, 0], [w - 1, h - 1]).astype(np.float32)
    return corners, float(0.6 * min(support) + 0.4 * np.mean(support))


def suggest_corners(image: np.ndarray) -> tuple[np.ndarray | None, float, str]:
    if min(image.shape[:2]) < 8:
        return None, 0.0, "undetected"
    small = _resize_for_detection(image)
    to_source = np.float32(image.shape[1::-1]) / small.shape[1::-1]
    lab = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2LAB), (5, 5), 0)
    best, confidence, method = None, 0.0, "undetected"
    for quad, shape_score, source in (*_background_candidates(small), _find_by_edges(small)):
        if quad is None or shape_score < 0.52:
            continue
        refined, support = _refine_edges(lab, quad)
        score = 0.35 * shape_score + 0.65 * support
        if support >= 0.42 and score >= 0.60 and score > confidence:
            best, confidence, method = (refined * to_source).astype(np.float32), score, source
    return best, confidence, method


def detect_and_crop(path: Path, padding_percent: float = 1.5, manual_corners: list[list[float]] | None = None) -> DetectionResult:
    image = read_image(path)
    if manual_corners is not None:
        padded_quad = order_points(np.array(manual_corners, dtype="float32"))
        confidence, method = 1.0, "manual"
    else:
        quad, confidence, method = suggest_corners(image)
        if quad is None:
            h, w = image.shape[:2]
            quad = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        padded_quad = expand_quad(quad, padding_percent, image.shape)
    cropped = warp_perspective(image, padded_quad)
    debug = image.copy()
    color = (0, 220, 0) if confidence >= 0.65 else (0, 180, 255)
    cv2.polylines(debug, [padded_quad.astype(np.int32)], True, color, 8)
    label = f"{method} {confidence:.2f}"
    cv2.putText(debug, label, (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 2.0, color, 5, cv2.LINE_AA)
    warning = "" if confidence >= 0.55 else "Low-confidence crop: review corners."
    LOGGER.info("Detected %s with %s confidence %.2f", path.name, method, confidence)
    return DetectionResult(path, padded_quad.tolist(), confidence, method, cropped, debug, warning)
