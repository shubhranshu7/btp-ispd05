from __future__ import annotations

from pathlib import Path

from .types import BookshelfRow, BookshelfSubrow
from .util import iter_bookshelf_lines


def parse_scl(path: Path) -> list[BookshelfRow]:
    rows: list[BookshelfRow] = []
    current: dict[str, object] | None = None

    def flush() -> None:
        nonlocal current
        if current is None:
            return
        subrows = current.get("subrows")
        if not isinstance(subrows, list):
            subrows = []
        rows.append(
            BookshelfRow(
                coordinate_y=int(current["Coordinate"]),
                height=int(current["Height"]),
                site_width=int(current["Sitewidth"]),
                site_spacing=int(current.get("Sitespacing", current["Sitewidth"])),
                subrows=subrows,
            )
        )
        current = None

    for line in iter_bookshelf_lines(path):
        if line.startswith("UCLA"):
            continue
        if line.startswith("NumRows"):
            continue
        if line.startswith("CoreRow"):
            flush()
            current = {"subrows": []}
            continue
        if line == "End":
            flush()
            continue
        if current is None:
            continue

        if line.startswith("SubrowOrigin"):
            _, rest = line.split(":", 1)
            parts = rest.split()
            origin_x = int(float(parts[0]))
            if len(parts) >= 4 and parts[1] == "NumSites" and parts[2].isdigit():
                num_sites = int(float(parts[2]))
            else:
                num_sites = int(float(parts[-1]))
            subrow = BookshelfSubrow(origin_x=origin_x, num_sites=num_sites)
            subrow_list = current["subrows"]
            assert isinstance(subrow_list, list)
            subrow_list.append(subrow)
            continue

        if ":" in line:
            k, v = [p.strip() for p in line.split(":", 1)]
            key = k
            val = v.split()[0] if v else ""
            if key in {"Coordinate", "Height", "Sitewidth", "Sitespacing"}:
                current[key] = int(float(val))
            else:
                current[key] = val

    flush()
    if not rows:
        raise ValueError(f"Parsed 0 rows from {path}")
    return rows


def compute_core_bbox(rows: list[BookshelfRow]) -> tuple[int, int, int, int]:
    x_min: int | None = None
    x_max: int | None = None
    y_min: int | None = None
    y_max: int | None = None
    for row in rows:
        if y_min is None or row.coordinate_y < y_min:
            y_min = row.coordinate_y
        y_top = row.coordinate_y + row.height
        if y_max is None or y_top > y_max:
            y_max = y_top
        for sr in row.subrows:
            lx = sr.origin_x
            ux = sr.origin_x + sr.num_sites * row.site_width
            if x_min is None or lx < x_min:
                x_min = lx
            if x_max is None or ux > x_max:
                x_max = ux
    if x_min is None or x_max is None or y_min is None or y_max is None:
        raise ValueError("Could not compute core bbox")
    return x_min, y_min, x_max, y_max
