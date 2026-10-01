from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class AppSettings:
    canvas_size: int = 1600
    padding: int = 110
    gap: int = 34
    horizontal_gap: int | None = None
    max_comics: int = 100
    thumbnail_group_size: int = 0
    layout: str = "auto"
    crop_padding_percent: float = 1.5
    output_quality: int = 94
    shadow: bool = False
    border: bool = False
    save_cleaned: bool = True
    save_contact_sheet: bool = True
    save_debug: bool = False

    @classmethod
    def load(cls, path: Path) -> "AppSettings":
        data = json.loads(path.read_text(encoding="utf-8"))
        known = {field: data[field] for field in cls.__dataclass_fields__ if field in data}
        return cls(**known)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def image_files(folder: Path) -> list[Path]:
    return sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
