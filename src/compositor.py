from __future__ import annotations

from collections.abc import Iterable, Sized
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps
import numpy as np

from .layout import make_slots


def cv_to_pil_rgb(image_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(image_bgr[:, :, ::-1]).convert("RGB")


def fit_background(path: Path, size: int) -> Image.Image:
    image = Image.open(path).convert("RGB")
    return ImageOps.fit(image, (size, size), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))


def _fit_comic(image: Image.Image, box: tuple[int, int]) -> Image.Image:
    copy = image.convert("RGBA")
    copy.thumbnail(box, Image.Resampling.LANCZOS)
    return copy


def compose_thumbnail(
    comics: Iterable[Image.Image],
    background_path: Path,
    canvas_size: int = 1600,
    padding: int = 110,
    gap: int = 34,
    layout: str = "auto",
    horizontal_gap: int | None = None,
    shadow: bool = False,
    border: bool = False,
    comic_count: int | None = None,
) -> Image.Image:
    canvas = fit_background(background_path, canvas_size).convert("RGBA")
    if comic_count is None:
        if not isinstance(comics, Sized):
            raise ValueError("Supply comic_count for a stream of comics.")
        comic_count = len(comics)
    slots = make_slots(comic_count, canvas_size, padding, gap, layout, horizontal_gap)
    for comic, slot in zip(comics, slots):
        fitted = _fit_comic(comic, (slot.width, slot.height))
        x = slot.x + (slot.width - fitted.width) // 2
        y = slot.y + (slot.height - fitted.height) // 2
        if shadow:
            alpha = fitted.getchannel("A")
            shadow_img = Image.new("RGBA", fitted.size, (0, 0, 0, 125))
            shadow_img.putalpha(alpha.filter(ImageFilter.GaussianBlur(8)))
            canvas.alpha_composite(shadow_img, (x + 12, y + 14))
        if border:
            bordered = ImageOps.expand(fitted, border=5, fill=(255, 255, 255, 235))
            canvas.alpha_composite(bordered, (x - 5, y - 5))
        else:
            canvas.alpha_composite(fitted, (x, y))
    return canvas.convert("RGB")


def make_contact_sheet(items: list[tuple[str, Image.Image, float]], thumb_size: int = 280, gap: int = 18) -> Image.Image:
    if not items:
        return Image.new("RGB", (thumb_size, thumb_size), "white")
    cols = min(4, len(items))
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_size + (cols + 1) * gap, rows * (thumb_size + 42) + gap), "white")
    for index, (name, image, confidence) in enumerate(items):
        row, col = divmod(index, cols)
        preview = ImageOps.contain(image.convert("RGB"), (thumb_size, thumb_size), Image.Resampling.LANCZOS)
        x = gap + col * (thumb_size + gap) + (thumb_size - preview.width) // 2
        y = gap + row * (thumb_size + 42 + gap)
        sheet.paste(preview, (x, y))
        label = f"{name}  conf {confidence:.2f}"
        # Pillow's default font keeps this dependency-free.
        from PIL import ImageDraw

        draw = ImageDraw.Draw(sheet)
        draw.text((gap + col * (thumb_size + gap), y + thumb_size + 8), label[:38], fill=(20, 20, 20))
    return sheet
