from __future__ import annotations

import argparse
import base64
from dataclasses import fields
from io import BytesIO
import json
import logging
from pathlib import Path
import sys

from PIL import Image
import streamlit as st
import streamlit.components.v1 as components

from src.config import AppSettings, image_files
from src.compositor import compose_thumbnail, cv_to_pil_rgb, make_contact_sheet
from src.detection import DetectionResult, bgr_to_rgb, detect_and_crop, read_image
from src.export import save_cleaned, save_manifest, save_thumbnail


logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
LOGGER = logging.getLogger("comic_thumbnailer")

POINT_LABELS = ["top-left", "top-right", "bottom-right", "bottom-left"]
UI_STATE_PATH = Path(__file__).with_name("ui_state.json")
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


def _canvas_background(path: Path, width: int) -> tuple[Image.Image, float]:
    image_bgr = read_image(path)
    image = Image.fromarray(bgr_to_rgb(image_bgr)).convert("RGB")
    scale = min(1.0, width / image.width)
    display = image.resize((int(image.width * scale), int(image.height * scale)), Image.Resampling.LANCZOS)
    return display, scale


def _image_data_url(image: Image.Image, quality: int = 90) -> str:
    buffer = BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=quality, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _blank_result(path: Path) -> DetectionResult:
    image = read_image(path)
    h, w = image.shape[:2]
    corners = [[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]]
    return DetectionResult(path, corners, 0.0, "uncropped", image, image.copy(), "Needs manual crop.")


def _apply_manual_crop(path: Path, index: int, settings: AppSettings, points: list[list[float]]) -> None:
    image_bgr = read_image(path)
    clamped = _clamp_points(points, (image_bgr.shape[1], image_bgr.shape[0]))
    st.session_state.crop_results[index] = detect_and_crop(path, settings.crop_padding_percent, clamped)


def _try_auto_crop(path: Path, index: int, settings: AppSettings) -> None:
    auto_result = detect_and_crop(path, settings.crop_padding_percent)
    st.session_state.crop_results[index] = detect_and_crop(path, settings.crop_padding_percent, auto_result.corners)


def _manual_crop_editor(files: list[Path], settings: AppSettings) -> None:
    if "manual_index" not in st.session_state:
        st.session_state.manual_index = 0
    st.session_state.manual_index = max(0, min(int(st.session_state.manual_index), len(files) - 1))

    done = sum(1 for result in st.session_state.crop_results if result.method == "manual")
    total = len(files)
    current = st.session_state.manual_index

    st.subheader("Manual Cropping")
    st.progress(done / total if total else 0, text=f"{done}/{total} images cropped")

    nav_prev, nav_jump, nav_next, nav_uncropped = st.columns([1, 3, 1, 1])
    with nav_prev:
        if st.button("Previous", disabled=current == 0):
            st.session_state.manual_index = current - 1
            st.rerun()
    with nav_jump:
        chosen = st.selectbox(
            "Image",
            [path.name for path in files],
            index=current,
            key=f"manual_image_select_{current}",
        )
        selected_index = [path.name for path in files].index(chosen)
        if selected_index != current:
            st.session_state.manual_index = selected_index
            st.rerun()
    with nav_next:
        if st.button("Next", disabled=current >= total - 1):
            st.session_state.manual_index = current + 1
            st.rerun()
    with nav_uncropped:
        remaining = [idx for idx, result in enumerate(st.session_state.crop_results) if result.method != "manual"]
        next_remaining = next((idx for idx in remaining if idx > current), remaining[0] if remaining else None)
        if st.button("Next uncropped", disabled=next_remaining is None):
            st.session_state.manual_index = next_remaining
            st.rerun()

    path = files[current]
    result = st.session_state.crop_results[current]
    next_name = files[current + 1].name if current + 1 < total else None

    editor_width = st.slider("Editor image max width", 700, 1900, 1300, 50)
    viewport_height = st.slider("Editor viewport height", 450, 1000, 760, 50)
    display, scale = _canvas_background(path, editor_width)

    left, right = st.columns([3, 1])
    with left:
        st.caption("The editor starts fitted to the viewport. Use + / - to zoom, then scroll inside the editor to pan.")
        initial_points = []
        if result.method == "manual":
            initial_points = [{"x": point[0] * scale, "y": point[1] * scale} for point in result.corners]
        picker_value = _corner_picker_component()(
            imageData=_image_data_url(display),
            imageId=f"{path.name}-{display.width}x{display.height}",
            imageWidth=display.width,
            imageHeight=display.height,
            viewportHeight=viewport_height,
            initialPoints=initial_points,
            key=f"corner_picker_{path.name}_{result.method}",
            default={"points": initial_points, "count": len(initial_points), "complete": len(initial_points) == 4},
        )
        image_bgr = read_image(path)
        display_points = picker_value.get("points", []) if isinstance(picker_value, dict) else []
        points = _clamp_points([[point["x"] / scale, point["y"] / scale] for point in display_points], (image_bgr.shape[1], image_bgr.shape[0]))
        selected = len(points)
        if selected < 4:
            st.info(f"Selected {selected}/4 points. Next: {POINT_LABELS[selected]}.")
        elif selected == 4:
            st.success("Selected 4/4 points. Apply when ready.")
        else:
            st.warning(f"Selected {selected} points. Clear the picker and click exactly four.")

        auto_col, apply_col, apply_next_col, skip_col = st.columns(4)
        with auto_col:
            if st.button("Try auto corners"):
                _try_auto_crop(path, current, settings)
                st.rerun()
        with apply_col:
            if st.button("Apply crop", disabled=selected != 4):
                _apply_manual_crop(path, current, settings, points[:4])
                st.rerun()
        with apply_next_col:
            if st.button("Apply and next", disabled=selected != 4):
                _apply_manual_crop(path, current, settings, points[:4])
                if next_name is not None:
                    st.session_state.manual_index = current + 1
                st.rerun()
        with skip_col:
            if st.button("Skip for now", disabled=current >= total - 1):
                st.session_state.manual_index = current + 1
                st.rerun()

    with right:
        status = "Done" if result.method == "manual" else "Needs crop"
        st.metric("Status", status, f"{current + 1} of {total}")
        st.image(bgr_to_rgb(result.cropped_bgr), caption="Current crop", width="stretch")
        if result.method == "manual":
            st.caption("Current saved corners")
            st.code(json.dumps(result.corners, indent=2), language="json")
        with st.expander("Paste/edit corners"):
            corner_text = st.text_area(
                "Corners JSON",
                value=json.dumps(result.corners, indent=2),
                height=150,
                key=f"json_corners_{path.name}",
            )
            if st.button("Apply JSON corners", key=f"apply_json_{path.name}"):
                try:
                    _apply_manual_crop(path, current, settings, _parse_corner_text(corner_text))
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))


def _thumbnail_panel(settings: AppSettings, background: Path, output_dir: Path) -> None:
    manual_results = [result for result in st.session_state.crop_results if result.method == "manual"]
    if not manual_results:
        st.info("Crop at least one image before creating thumbnails.")
        return

    st.subheader("Thumbnail Export")
    st.caption(f"{len(manual_results)} manually cropped images ready.")
    previews = _compose_thumbnail_groups(manual_results, background, settings)
    if len(previews) > 1:
        preview_index = st.slider("Preview thumbnail number", 1, len(previews), 1)
        st.caption(f"Export will create {len(previews)} thumbnail JPGs.")
    else:
        preview_index = 1
    st.image(previews[preview_index - 1], caption="Thumbnail preview", width=min(850, settings.canvas_size))

    if st.button("Export thumbnails and cleaned comics", type="primary"):
        output_dir.mkdir(parents=True, exist_ok=True)
        saved_paths = _save_thumbnail_groups(previews, output_dir, settings.output_quality)
        if settings.save_cleaned:
            saved_paths.extend(save_cleaned(manual_results, output_dir, settings.output_quality))
        if settings.save_contact_sheet:
            sheet = make_contact_sheet([(r.source_path.name, cv_to_pil_rgb(r.cropped_bgr), 1.0) for r in manual_results])
            sheet_path = output_dir / "contact_sheet.jpg"
            sheet.save(sheet_path, "JPEG", quality=92, optimize=True)
            saved_paths.append(sheet_path)
        settings.save(output_dir / "settings.json")
        saved_paths.append(save_manifest(manual_results, settings, output_dir))
        st.success(f"Exported {len(saved_paths)} files to {output_dir}")


def streamlit_app() -> None:
    st.set_page_config(page_title="Comic Thumbnailer", layout="wide")
    st.title("Comic Thumbnailer")
    st.caption("Manual comic corner selection first, clean thumbnail export at the end.")
    saved_ui = _load_ui_state()
    saved_settings = saved_ui.get("settings", {})

    with st.sidebar:
        st.header("Folders")
        input_dir = Path(st.text_input("Listing folder", value=saved_ui.get("input_dir", "C:/Users/isa/Desktop/comics/listing")))
        background = Path(st.text_input("Background/template image", value=saved_ui.get("background", str(Path.cwd() / "examples" / "backgrounds" / "pink_empty.jpg"))))
        output_dir = Path(st.text_input("Output folder", value=saved_ui.get("output_dir", "C:/Users/isa/Desktop/comics/done")))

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

        available_count = len(image_files(input_dir)) if input_dir.exists() else 1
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

    if not input_dir.exists():
        st.warning("Choose an existing listing folder.")
        return
    if not background.exists():
        st.warning("Choose an existing background image.")
        return

    files = image_files(input_dir)[: settings.max_comics]
    if not files:
        st.warning("No supported images found in the listing folder.")
        return

    folder_key = "|".join(str(path) for path in files)
    if st.session_state.get("loaded_folder_key") != folder_key:
        st.session_state.loaded_folder_key = folder_key
        st.session_state.crop_results = [_blank_result(path) for path in files]
        st.session_state.manual_index = 0

    tabs = st.tabs(["1. Crop Images", "2. Create Thumbnails"])
    with tabs[0]:
        _manual_crop_editor(files, settings)
    with tabs[1]:
        _thumbnail_panel(settings, background, output_dir)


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
