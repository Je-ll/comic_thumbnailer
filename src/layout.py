from __future__ import annotations

from dataclasses import dataclass
from math import ceil


@dataclass(frozen=True)
class Slot:
    x: int
    y: int
    width: int
    height: int


LAYOUTS: dict[int, tuple[int, int]] = {
    1: (1, 1),
    2: (2, 1),
    3: (3, 1),
    4: (2, 2),
    5: (3, 2),
    6: (3, 2),
    7: (4, 2),
    8: (4, 2),
    9: (3, 3),
    10: (4, 3),
    11: (4, 3),
    12: (4, 3),
    13: (5, 3),
    14: (5, 3),
    15: (5, 3),
}


def resolve_grid(count: int, layout: str = "auto") -> tuple[int, int]:
    if layout and layout != "auto":
        cols, rows = layout.lower().split("x", 1)
        return max(1, int(cols)), max(1, int(rows))
    if count in LAYOUTS:
        return LAYOUTS[count]
    cols = min(5, max(1, ceil(count ** 0.5)))
    rows = ceil(count / cols)
    return cols, rows


def make_slots(
    count: int,
    canvas_size: int,
    padding: int,
    gap: int,
    layout: str = "auto",
    horizontal_gap: int | None = None,
) -> list[Slot]:
    cols, rows = resolve_grid(count, layout)
    gap_x = gap if horizontal_gap is None else horizontal_gap
    gap_y = gap
    usable_w = canvas_size - 2 * padding - gap_x * (cols - 1)
    usable_h = canvas_size - 2 * padding - gap * (rows - 1)
    cell_w = usable_w // cols
    cell_h = usable_h // rows
    total_w = cell_w * cols + gap_x * (cols - 1)
    total_h = cell_h * rows + gap_y * (rows - 1)
    start_x = (canvas_size - total_w) // 2
    start_y = (canvas_size - total_h) // 2
    slots: list[Slot] = []
    for index in range(count):
        row = index // cols
        col = index % cols
        if row >= rows:
            break
        row_count = cols if row < rows - 1 else count - row * cols
        row_count = max(1, min(cols, row_count))
        row_w = cell_w * row_count + gap_x * (row_count - 1)
        row_start_x = (canvas_size - row_w) // 2
        x = row_start_x + col * (cell_w + gap_x)
        y = start_y + row * (cell_h + gap_y)
        slots.append(Slot(x, y, cell_w, cell_h))
    return slots
