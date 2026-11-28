# Comic Thumbnailer

A desktop-friendly Python app for turning raw comic photos into eBay-ready listing thumbnails.

The editor suggests four corners when it finds a comic cover. Review the outline, drag any corner into place, and apply the crop. OpenCV straightens each approved comic and Pillow composes the thumbnail on your chosen background.

## Install

Windows 11:

```powershell
cd comic_thumbnailer
py -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

If `py` is not available, install Python 3.11+ from python.org and enable "Add Python to PATH".

## Run The UI

```powershell
streamlit run app.py
```

In the sidebar, choose:

- a listing folder containing raw comic photos
- a background/template image
- an output folder

Use **1. Crop Images** to review each photo and **Apply and next** to approve it. Use **2. Create Thumbnails** when the listing crops are ready.

## CLI

```powershell
python app.py --no-ui --input C:\path\to\raw --background C:\path\to\background.jpg --output C:\path\to\output --manual-corners manual_corners.json --size 1600 --count 54 --group-size 3
```

Use `--group-size 0` to export one thumbnail containing all selected comics. Use `--group-size 3` for collection thumbnails with three comics each; 54 selected photos will produce `listing_thumbnail_01.jpg` through `listing_thumbnail_18.jpg`.

Use layout `5x3` for a 15-comic thumbnail, or `5x6` for up to 30 comics. The UI also lets you set vertical and horizontal gaps separately; set vertical gap to `0` for the tightest row spacing.

CLI mode requires a manual-corners JSON file:

```json
{
  "20260628_112155.jpg": [[214, 329], [1248, 312], [1260, 1810], [248, 1815]]
}
```

```powershell
python app.py --no-ui --input C:\path\to\raw --background C:\path\to\background.jpg --manual-corners manual_corners.json
```

## Outputs

- `listing_thumbnail.jpg`: final eBay-ready square JPEG when exporting one thumbnail
- `listing_thumbnail_01.jpg`, `listing_thumbnail_02.jpg`, etc.: final JPEGs when exporting split groups
- `cleaned/`: straightened individual comic images
- `contact_sheet.jpg`: preview sheet of cleaned crops
- `settings.json`: settings used for the run
- `run_manifest.json`: source filenames and manual corner coordinates

## Cropping and resuming a listing

1. Choose a listing folder, background image, and output folder.
2. In **1. Crop Images**, choose the current image.
3. Review the suggested outline. Drag a numbered point to adjust it. For manual selection, use **Clear** and click top-left, top-right, bottom-right, then bottom-left. **Suggest corners on new photos** controls automatic suggestions. **Try auto corners** reruns the suggestion for the current photo.
4. Press **Apply and next** to approve the crop and move on. If you edit an approved outline, the last applied version stays in the export until you apply the edits.
5. Use **Next uncropped** to jump through unfinished images.
6. In **2. Create Thumbnails**, preview and export.

Comics are exported without added shadows or white borders so the thumbnail remains an accurate listing image.

Each click, drag, undo, clear, and applied crop is saved locally in `crop_session.sqlite3` beside `app.py`. You can remove an unwanted photo, refresh the browser, or restart the app and resume on the last viewed photo if it is still in the listing. Changing **Images to load** also preserves your selections. The app matches photos by full path, file size, and modification time. Renaming or editing a source photo starts a fresh selection for that file.

The UI remembers the selected folders, background image, and settings in `ui_state.json`. Back up the SQLite file to keep a copy of your corner selections.
