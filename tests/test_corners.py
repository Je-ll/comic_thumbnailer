import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.detection import suggest_corners
from src.session import Photo, Selection, last_photo, load_selection, open_session, remember_photo, save_selection


class CornerSessionTests(unittest.TestCase):
    def test_reopen_after_listing_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            db_path = folder / "session.sqlite3"
            photo = folder / "comic.jpg"
            photo.write_bytes(b"original")
            unwanted = folder / "extra.jpg"
            unwanted.touch()
            identity = Photo.identify(photo)
            approved = [[10, 20], [80, 20], [80, 90], [10, 90]]
            with open_session(db_path) as db:
                save_selection(db, identity, approved, approve=True)
                save_selection(db, identity, [[11, 22]])
                remember_photo(db, str(folder), photo.name)
            unwanted.unlink()
            with open_session(db_path) as db:
                self.assertEqual(last_photo(db, str(folder)), photo.name)
                self.assertEqual(load_selection(db, Photo.identify(photo)), Selection([[11, 22]], approved))
                save_selection(db, identity, [])
                self.assertEqual(load_selection(db, identity), Selection([], approved))
                photo.write_bytes(b"replacement photo")
                self.assertEqual(load_selection(db, Photo.identify(photo)), Selection())
                other = folder / "other" / photo.name
                other.parent.mkdir()
                other.write_bytes(b"original")
                self.assertEqual(load_selection(db, Photo.identify(other)), Selection())


class CornerDetectionTests(unittest.TestCase):
    def test_perspective_cover_on_textured_background(self):
        noise = np.random.default_rng(12).integers(-16, 17, (1200, 900, 1))
        image = np.uint8(np.array([91, 98, 165]) + noise)
        expected = np.float32([[170, 163], [712, 145], [735, 1020], [154, 1042]])
        cv2.fillConvexPoly(image, expected.astype(np.int32), (40, 183, 215))
        cv2.rectangle(image, (260, 290), (630, 810), (90, 25, 20), 12)
        corners, _, _ = suggest_corners(image)
        self.assertIsNotNone(corners)
        self.assertLess(np.linalg.norm(corners - expected, axis=1).max(), 12)

    def test_no_outline_on_empty_background(self):
        corners, _, _ = suggest_corners(np.full((480, 360, 3), 120, dtype=np.uint8))
        self.assertIsNone(corners)


if __name__ == "__main__":
    unittest.main()
