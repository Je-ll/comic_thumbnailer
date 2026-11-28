from __future__ import annotations

from pathlib import Path
import json

from PIL import Image

from .config import AppSettings
from .detection import DetectionResult, write_image


def save_cleaned(results: list[DetectionResult], output_dir: Path, quality: int = 94) -> list[Path]:
    cleaned_dir = output_dir / "cleaned"
    paths: list[Path] = []
    for result in results:
        target = cleaned_dir / f"{result.source_path.stem}_cleaned.jpg"
        write_image(target, result.cropped_bgr, quality=quality)
        paths.append(target)
    return paths


def save_debug(results: list[DetectionResult], output_dir: Path, quality: int = 92) -> list[Path]:
    debug_dir = output_dir / "debug"
    paths: list[Path] = []
    for result in results:
        target = debug_dir / f"{result.source_path.stem}_debug.jpg"
        write_image(target, result.debug_bgr, quality=quality)
        paths.append(target)
    return paths


def save_thumbnail(image: Image.Image, output_dir: Path, name: str = "listing_thumbnail.jpg", quality: int = 94) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / name
    image.convert("RGB").save(path, "JPEG", quality=quality, optimize=True, subsampling=0)
    return path


def manifest_entry(result: DetectionResult) -> dict:
    return {
        "source": str(result.source_path),
        "confidence": result.confidence,
        "method": result.method,
        "corners": result.corners,
        "warning": result.warning,
    }


def write_manifest(images: list[dict], settings: AppSettings, output_dir: Path) -> Path:
    path = output_dir / "run_manifest.json"
    payload = {"settings": settings.__dict__, "images": images}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def save_manifest(results: list[DetectionResult], settings: AppSettings, output_dir: Path) -> Path:
    return write_manifest([manifest_entry(result) for result in results], settings, output_dir)
