"""Local corner selections in full-resolution, EXIF-oriented image coordinates."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sqlite3
from typing import NamedTuple


class Photo(NamedTuple):
    path: str
    size: int
    modified_ns: int

    @classmethod
    def identify(cls, path: Path) -> Photo:
        stat = path.stat()
        return cls(os.path.normcase(str(path.resolve())), stat.st_size, stat.st_mtime_ns)


Points = list[list[float]]


@dataclass
class Selection:
    draft: Points | None = None
    approved: Points | None = None


@contextmanager
def open_session(path: Path):
    db = sqlite3.connect(path)
    try:
        with db:
            db.execute("""CREATE TABLE IF NOT EXISTS crops (
                path TEXT, size INTEGER, modified_ns INTEGER, draft TEXT, approved TEXT,
                PRIMARY KEY (path, size, modified_ns))""")
            db.execute("CREATE TABLE IF NOT EXISTS position (folder TEXT PRIMARY KEY, filename TEXT)")
        yield db
    finally:
        db.close()


def load_selection(db: sqlite3.Connection, photo: Photo) -> Selection:
    row = db.execute("SELECT draft, approved FROM crops WHERE path=? AND size=? AND modified_ns=?",
                     photo).fetchone()
    if row is None:
        return Selection()
    return Selection(*(json.loads(value) if value is not None else None for value in row))


def save_selection(db: sqlite3.Connection, photo: Photo, points: Points, *, approve: bool = False) -> None:
    value = json.dumps(points, allow_nan=False)
    with db:
        db.execute("""INSERT INTO crops (path, size, modified_ns, draft, approved) VALUES (?, ?, ?, ?, ?)
                      ON CONFLICT (path, size, modified_ns) DO UPDATE SET draft=excluded.draft,
                      approved=COALESCE(excluded.approved, crops.approved)""",
                   (*photo, value, value if approve else None))


def last_photo(db: sqlite3.Connection, folder: str) -> str | None:
    row = db.execute("SELECT filename FROM position WHERE folder=?", (folder,)).fetchone()
    return row[0] if row else None


def remember_photo(db: sqlite3.Connection, folder: str, name: str) -> None:
    with db:
        db.execute("INSERT OR REPLACE INTO position VALUES (?, ?)", (folder, name))
