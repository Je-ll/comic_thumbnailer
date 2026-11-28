from __future__ import annotations

import argparse
import base64
from dataclasses import fields
from io import BytesIO
import json
import logging
import sqlite3
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import streamlit as st
import streamlit.components.v1 as components

from src.config import AppSettings, image_files
from src.compositor import compose_thumbnail, cv_to_pil_rgb, make_contact_sheet
from src.crop import warp_perspective
from src.detection import DetectionResult, bgr_to_rgb, detect_and_crop, read_image, suggest_corners
from src.export import manifest_entry, save_cleaned, save_manifest, save_thumbnail, write_manifest
from src.session import Photo, Selection, last_photo, load_selection, open_session, remember_photo, save_selection


logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
LOGGER = logging.getLogger("comic_thumbnailer")

POINT_LABELS = ["top-left", "top-right", "bottom-right", "bottom-left"]
UI_STATE_PATH = Path(__file__).with_name("ui_state.json")
SESSION_PATH = UI_STATE_PATH.with_name("crop_session.sqlite3")
CORNER_PICKER = None


def _corner_picker_component():
    global CORNER_PICKER
    if CORNER_PICKER is None:
        CORNER_PICKER = components.declare_component(
            "corner_picker",
            path=str(Path(__file__).parent / "components" / "corner_picker"),
        )
    return CORNER_PICKER


def _chunks(items: list, size: int) -> list[list]:
    if size <= 0:
        return [items]
    return [items[index:index + size] for index in range(0, len(items), size)]


def _settings_with_group_size(group_size: int, **kwargs) -> AppSettings:
    field_names = {field.name for field in fields(AppSettings)}
    init_values = {key: value for key, value in kwargs.items() if key in field_names}
    settings = AppSettings(**init_values)
    settings.thumbnail_group_size = int(group_size)
    settings.shadow = False
    settings.border = False
    settings.save_debug = False
    return settings


def _load_ui_state() -> dict:
    if not UI_STATE_PATH.exists():
        return {}
    try:
        return json.loads(UI_STATE_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        LOGGER.warning("Could not read UI state: %s", exc)
        return {}


def _save_ui_state(payload: dict) -> None:
    try:
        UI_STATE_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception as exc:
        LOGGER.warning("Could not save UI state: %s", exc)


def _compose_thumbnail_groups(results: list[DetectionResult], background: Path, settings: AppSettings) -> list[Image.Image]:
    thumbnails: list[Image.Image] = []
    for group in _chunks(results, int(getattr(settings, "thumbnail_group_size", 0))):
        comics = [cv_to_pil_rgb(result.cropped_bgr) for result in group]
        thumbnails.append(
            compose_thumbnail(
                comics,
                background,
                settings.canvas_size,
                settings.padding,
                settings.gap,
                settings.layout,
                horizontal_gap=settings.horizontal_gap,
                shadow=False,
                border=False,
            )
        )
    return thumbnails


def _save_thumbnail_groups(thumbnails: list[Image.Image], output_dir: Path, quality: int) -> list[Path]:
    if len(thumbnails) == 1:
        return [save_thumbnail(thumbnails[0], output_dir, quality=quality)]
    return [
        save_thumbnail(thumbnail, output_dir, name=f"listing_thumbnail_{index:02d}.jpg", quality=quality)
        for index, thumbnail in enumerate(thumbnails, start=1)
    ]


def _clamp_points(points: list[list[float]], image_size: tuple[int, int]) -> list[list[float]]:
    width, height = image_size
    return [
        [
            min(max(float(point[0]), 0.0), width - 1.0),
            min(max(float(point[1]), 0.0), height - 1.0),
        ]
        for point in points
    ]


def _parse_corner_text(text: str) -> list[list[float]]:
    rows = json.loads(text)
    if not isinstance(rows, list) or len(rows) != 4:
        raise ValueError("Corners must be four [x, y] points.")
    parsed: list[list[float]] = []
    for row in rows:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError("Each corner must be [x, y].")
        parsed.append([float(row[0]), float(row[1])])
    return parsed


@st.cache_data(max_entries=4, show_spinner=False)
def _editor_image(photo: Photo, width: int) -> tuple[Image.Image, tuple[int, int], str]:
    image = Image.fromarray(bgr_to_rgb(read_image(Path(photo.path))))
    source_size = image.size
    if image.width > width:
        image = image.resize((width, max(1, round(image.height * width / image.width))), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    image.save(buffer, "JPEG", quality=90)
    url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    return image, source_size, url


@st.cache_data(max_entries=128, show_spinner=False)
def _auto_points(photo: Photo) -> list[list[float]] | None:
    corners, _, _ = suggest_corners(read_image(Path(photo.path)))
    return corners.tolist() if corners is not None else None


def _valid_quad(points: list[list[float]]) -> bool:
    quad = np.asarray(points, dtype=np.float32)
    return (quad.shape == (4, 2) and np.isfinite(quad).all()
            and cv2.isContourConvex(quad) and cv2.contourArea(quad) >= 4)


def _manual_crop_editor(db, files: list[Path], photos: dict[Path, Photo],
                        selections: dict[Path, Selection], auto: bool) -> None:
    folder = str(files[0].resolve().parent)
    names = [path.name for path in files]
    nav_key = f"current_photo_{folder}"
    previous = last_photo(db, folder)
    pending = st.session_state.pop("next_photo", None)
    if pending in names:
        st.session_state[nav_key] = pending
    if st.session_state.get(nav_key) not in names:
        st.session_state[nav_key] = previous if previous in names else names[0]
    name = st.session_state[nav_key]
    current = names.index(name)
    path = files[current]
    photo = photos[path]
    selection = selections[path]
    if name != previous:
        remember_photo(db, folder, name)

    done = sum(item.approved is not None for item in selections.values())
    st.progress(done / len(files), text=f"{done}/{len(files)} images cropped")
    back, jump, forward, unfinished = st.columns([1, 3, 1, 1])

    def go(index):
        st.session_state[nav_key] = names[index]

    back.button("Previous", disabled=current == 0, on_click=go, args=(current - 1,))
    jump.selectbox("Image", names, key=nav_key)
    forward.button("Next", disabled=current == len(files) - 1, on_click=go, args=(current + 1,))
    remaining = [i for i, file in enumerate(files) if selections[file].approved is None]
    next_index = next((i for i in remaining if i > current), remaining[0] if remaining else current)
    unfinished.button("Next uncropped", disabled=not remaining, on_click=go, args=(next_index,))

    editor_width = st.slider("Editor image max width", 700, 1900, 1300, 50)
    viewport_height = st.slider("Editor viewport height", 450, 1000, 760, 50)
    display, source_size, url = _editor_image(photo, editor_width)
    scale = np.array(display.size) / source_size
    points = selection.draft
    if points is None and auto:
        points = _auto_points(photo)
        if points is not None:
            save_selection(db, photo, points)
        else:
            st.info("No clear cover outline found. Click the four corners to crop this photo.")
    points = points or []
    revision = st.session_state.get("picker_revision", 0)
    picker_key = f"picker_{photo}_{display.size}_{revision}"
    left, right = st.columns([3, 1])
    with left:
        st.caption("Click corners clockwise from the top left. Drag any point to adjust it.")
        initial = [dict(x=x, y=y) for x, y in np.asarray(points).reshape(-1, 2) * scale]
        event = _corner_picker_component()(
            imageData=url, imageId=picker_key, imageWidth=display.width, imageHeight=display.height,
            viewportHeight=viewport_height, initialPoints=initial, key=picker_key, default=None,
        )
        if event and "eventId" in event and (picker_key, event["eventId"]) != st.session_state.get("last_picker_event"):
            points = _clamp_points([(p["x"] / scale[0], p["y"] / scale[1]) for p in event["points"]], source_size)
            save_selection(db, photo, points)
            st.session_state.last_picker_event = (picker_key, event["eventId"])

        valid = _valid_quad(points)
        if len(points) < 4:
            st.info(f"Selected {len(points)}/4. Next corner is {POINT_LABELS[len(points)]}.")
        elif not valid:
            st.warning("Place four distinct corners clockwise around the cover.")
        else:
            st.caption("All four corners are saved. Apply the crop to include it in the export.")

        suggest, apply, advance, skip = st.columns(4)
        if suggest.button("Try auto corners", key=f"suggest_{picker_key}"):
            suggestion = _auto_points(photo)
            if suggestion is None:
                st.warning("No clear cover outline found. Adjust the corners by hand.")
            else:
                save_selection(db, photo, suggestion)
                st.session_state.picker_revision = revision + 1
                st.rerun()

        apply_here = apply.button("Apply crop", key=f"apply_{picker_key}", disabled=not valid)
        apply_next = advance.button("Apply and next", key=f"advance_{picker_key}", disabled=not valid)
        if valid and (apply_here or apply_next):
            save_selection(db, photo, points, approve=True)
            if apply_next and current + 1 < len(files):
                st.session_state.next_photo = names[current + 1]
            st.rerun()
        skip.button("Skip for now", disabled=current == len(files) - 1, on_click=go, args=(current + 1,))

    with right:
        st.metric("Export status", "Crop applied" if selection.approved is not None else "Awaiting approval")
        if valid:
            preview = warp_perspective(np.asarray(display), np.float32(points) * scale)
            st.image(preview, caption="Selected crop preview", width="stretch")
        if selection.approved is not None and points != selection.approved:
            st.caption("Export uses your last applied corners until you apply these edits.")
        with st.expander("Paste/edit corners"):
            corner_text = st.text_area("Corners JSON", value=json.dumps(points), height=150,
                                       key=f"json_{picker_key}_{points}")
            if st.button("Apply JSON corners", key=f"apply_json_{picker_key}"):
                try:
                    edited = _parse_corner_text(corner_text)
                    if not _valid_quad(edited):
                        raise ValueError("Enter four distinct corners in clockwise order around the cover.")
                    edited = _clamp_points(edited, source_size)
                    if not _valid_quad(edited):
                        raise ValueError("Corners must form a quadrilateral within the image.")
                    save_selection(db, photo, edited, approve=True)
                    st.session_state.picker_revision = revision + 1
                    st.rerun()
                except (ValueError, TypeError) as exc:
                    st.error(str(exc))


def _thumbnail_panel(selections: dict[Path, Selection], settings: AppSettings, background: Path, output_dir: Path) -> None:
    approved = [path for path, selection in selections.items() if selection.approved is not None]
    if not approved:
        st.info("Apply at least one crop before creating thumbnails.")
        return
    if not background.is_file():
        st.warning("Choose a background image to preview and export thumbnails.")
        return

    groups = _chunks(approved, settings.thumbnail_group_size)
    thumbnail_count = f"{len(groups)} thumbnail" + ("s" if len(groups) > 1 else "")
    st.caption(f"Approved images: {len(approved)}. Export size: {thumbnail_count}.")
    index = st.slider("Preview thumbnail number", 1, len(groups), 1) - 1 if len(groups) > 1 else 0
    manifest = []
    sheet_items = []

    def compose_group(group, exporting=False):
        def comics():
            for path in group:
                result = detect_and_crop(path, 0, selections[path].approved)
                image = cv_to_pil_rgb(result.cropped_bgr)
                if exporting:
                    manifest.append(manifest_entry(result))
                    if settings.save_cleaned:
                        save_cleaned([result], output_dir, settings.output_quality)
                    if settings.save_contact_sheet:
                        sample = image.copy()
                        sample.thumbnail((280, 280))
                        sheet_items.append((path.name, sample, 1.0))
                yield image
        return compose_thumbnail(comics(), background, settings.canvas_size, settings.padding, settings.gap,
                                 settings.layout, horizontal_gap=settings.horizontal_gap, comic_count=len(group))

    st.image(compose_group(groups[index]), caption="Thumbnail preview", width=min(850, settings.canvas_size))
    if st.button("Export thumbnails and cleaned comics", type="primary"):
        for number, group in enumerate(groups, start=1):
            name = "listing_thumbnail.jpg" if len(groups) == 1 else f"listing_thumbnail_{number:02d}.jpg"
            save_thumbnail(compose_group(group, exporting=True), output_dir, name, settings.output_quality)
        if sheet_items:
            make_contact_sheet(sheet_items).save(output_dir / "contact_sheet.jpg", "JPEG", quality=92, optimize=True)
        settings.save(output_dir / "settings.json")
        write_manifest(manifest, settings, output_dir)
        st.success(f"Exported {thumbnail_count} to {output_dir}")


def streamlit_app() -> None:
    st.set_page_config(page_title="Comic Thumbnailer", layout="wide")
    st.title("Comic Thumbnailer")
    saved_ui = _load_ui_state()
    saved_settings = saved_ui.get("settings", {})

    with st.sidebar:
        st.header("Folders")
        input_dir = Path(st.text_input("Listing folder", value=saved_ui.get("input_dir", "C:/Users/isa/Desktop/comics/listing")))
        background = Path(st.text_input("Background/template image", value=saved_ui.get("background", str(Path.cwd() / "examples" / "backgrounds" / "pink_empty.jpg"))))
        output_dir = Path(st.text_input("Output folder", value=saved_ui.get("output_dir", "C:/Users/isa/Desktop/comics/done")))

        auto = st.checkbox("Suggest corners on new photos", saved_ui.get("auto_corners", True))

        st.header("Export")
        export_options = ["One thumbnail from cropped images", "Split into groups"]
        export_mode = st.radio(
            "Thumbnail output",
            export_options,
            index=1 if int(saved_settings.get("thumbnail_group_size", 0) or 0) > 0 else 0,
        )
        thumbnail_group_size = 0
        if export_mode == "Split into groups":
            thumbnail_group_size = st.number_input(
                "Comics per thumbnail",
                1,
                30,
                int(saved_settings.get("thumbnail_group_size", 3) or 3),
                1,
            )

        available_count = len(image_files(input_dir)) if input_dir.is_dir() else 1
        layout_options = ["auto", "1x1", "2x1", "3x1", "2x2", "3x2", "4x2", "3x3", "4x3", "5x3", "5x4", "5x5", "5x6"]
        saved_layout = saved_settings.get("layout", "auto")
        layout_index = layout_options.index(saved_layout) if saved_layout in layout_options else 0
        vertical_gap = st.number_input(
            "Vertical gap (px)", 0, 120, int(saved_settings.get("gap", 34)), 2,
            help="Set to 0 for no vertical space between rows. Use the stepper or type a value.",
            key="vertical_gap",
        )
        horizontal_gap_default = int(saved_settings.get("horizontal_gap", vertical_gap) if saved_settings.get("horizontal_gap") is not None else vertical_gap)
        settings = _settings_with_group_size(
            group_size=int(thumbnail_group_size),
            canvas_size=st.number_input("Canvas size", 800, 3000, int(saved_settings.get("canvas_size", 1600)), 100),
            padding=st.slider("Outer padding", 0, 300, int(saved_settings.get("padding", 110))),
            gap=vertical_gap,
            horizontal_gap=st.slider("Horizontal gap", 0, 200, horizontal_gap_default),
            max_comics=st.slider("Images to load", 1, 100, min(100, max(1, int(saved_settings.get("max_comics", available_count) or available_count)))),
            layout=st.selectbox("Layout", layout_options, index=layout_index),
            crop_padding_percent=0.0,
            output_quality=st.slider("JPEG quality", 75, 100, int(saved_settings.get("output_quality", 94))),
            save_cleaned=st.checkbox("Save cleaned comics", bool(saved_settings.get("save_cleaned", True))),
            save_contact_sheet=st.checkbox("Save contact sheet", bool(saved_settings.get("save_contact_sheet", True))),
        )
        _save_ui_state(
            {
                "input_dir": str(input_dir),
                "auto_corners": auto,
                "background": str(background),
                "output_dir": str(output_dir),
                "settings": {
                    "canvas_size": settings.canvas_size,
                    "padding": settings.padding,
                    "gap": settings.gap,
                    "horizontal_gap": settings.horizontal_gap,
                    "max_comics": settings.max_comics,
                    "thumbnail_group_size": settings.thumbnail_group_size,
                    "layout": settings.layout,
                    "output_quality": settings.output_quality,
                    "save_cleaned": settings.save_cleaned,
                    "save_contact_sheet": settings.save_contact_sheet,
                },
            }
        )

    if not input_dir.is_dir():
        st.warning("Choose an existing listing folder.")
        return
    files = image_files(input_dir)[: settings.max_comics]
    if not files:
        st.warning("No supported images found in the listing folder.")
        return

    panel = st.radio("Workspace", ["1. Crop Images", "2. Create Thumbnails"], horizontal=True, label_visibility="collapsed")
    try:
        photos = {path: Photo.identify(path) for path in files}
        with open_session(SESSION_PATH) as db:
            selections = {path: load_selection(db, photo) for path, photo in photos.items()}
            if panel == "1. Crop Images":
                _manual_crop_editor(db, files, photos, selections, auto)
            else:
                _thumbnail_panel(selections, settings, background, output_dir)
    except sqlite3.Error as exc:
        st.error(f"Cannot access saved corners in {SESSION_PATH}. Check the file permissions and available disk space. {exc}")
    except FileNotFoundError:
        st.info("The folder contents changed. Refresh to update the photo list.")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create eBay comic listing thumbnails.")
    parser.add_argument("--input", type=Path, help="Folder containing raw comic photos.")
    parser.add_argument("--background", type=Path, help="Background/template image.")
    parser.add_argument("--output", type=Path, default=Path("output"), help="Output folder.")
    parser.add_argument("--size", type=int, default=1600, help="Square output size.")
    parser.add_argument("--count", type=int, default=100, help="Number of comics to include.")
    parser.add_argument("--group-size", type=int, default=0, help="Split output into thumbnails with this many comics each. Use 0 for one thumbnail.")
    parser.add_argument("--layout", default="auto", help="auto, 2x2, 3x2, 4x3, etc.")
    parser.add_argument("--gap", type=int, default=34, help="Vertical gap between comics.")
    parser.add_argument("--horizontal-gap", type=int, help="Horizontal gap between comics. Defaults to --gap.")
    parser.add_argument("--no-ui", action="store_true", help="Run once from the command line.")
    parser.add_argument("--manual-corners", type=Path, help="JSON mapping of filename to four corner points.")
    return parser.parse_args(argv)


def run_pipeline(
    input_dir: Path,
    background: Path,
    output_dir: Path,
    settings: AppSettings,
    manual_corners: dict[str, list[list[float]]],
) -> tuple[Path, list[Path]]:
    files = image_files(input_dir)[: settings.max_comics]
    results = [
        detect_and_crop(path, 0.0, manual_corners[path.name])
        for path in files
        if path.name in manual_corners
    ]
    if not results:
        raise ValueError("No matching manual corner entries found.")
    thumbnails = _compose_thumbnail_groups(results, background, settings)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = _save_thumbnail_groups(thumbnails, output_dir, settings.output_quality)
    if settings.save_cleaned:
        saved.extend(save_cleaned(results, output_dir, settings.output_quality))
    settings.save(output_dir / "settings.json")
    saved.append(save_manifest(results, settings, output_dir))
    return saved[0], saved


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv or sys.argv[1:])
    if args.no_ui:
        if not args.input or not args.background or not args.manual_corners:
            raise SystemExit("--input, --background and --manual-corners are required with --no-ui")
        settings = _settings_with_group_size(
            group_size=args.group_size,
            canvas_size=args.size,
            gap=args.gap,
            horizontal_gap=args.horizontal_gap if args.horizontal_gap is not None else args.gap,
            max_comics=args.count,
            layout=args.layout,
        )
        manual_corners = json.loads(args.manual_corners.read_text(encoding="utf-8"))
        thumbnail_path, _ = run_pipeline(args.input, args.background, args.output, settings, manual_corners)
        print(f"Saved {thumbnail_path}")
    else:
        streamlit_app()


if __name__ == "__main__":
    main()
