from __future__ import annotations

from pathlib import Path

from .types import BookshelfPlacement, Orient
from .util import iter_bookshelf_lines


def _parse_orient(token: str) -> Orient:
    token = token.strip()
    if token not in {"N", "S", "E", "W", "FN", "FS", "FE", "FW"}:
        return "N"
    return token  # type: ignore[return-value]


def parse_pl(path: Path) -> dict[str, BookshelfPlacement]:
    placements: dict[str, BookshelfPlacement] = {}
    for line in iter_bookshelf_lines(path):
        if line.startswith("UCLA"):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        name = parts[0]
        x = int(float(parts[1]))
        y = int(float(parts[2]))
        orient: Orient = "N"
        fixed_type = None
        is_fixed = False
        if ":" in parts:
            idx = parts.index(":")
            if idx + 1 < len(parts):
                orient = _parse_orient(parts[idx + 1])
            if idx + 2 < len(parts):
                fixed_type = parts[idx + 2]
                is_fixed = fixed_type.startswith("/FIXED")
        else:
            orient = _parse_orient(parts[3])
            if len(parts) >= 5:
                fixed_type = parts[4]
                is_fixed = fixed_type.startswith("/FIXED")
        placements[name] = BookshelfPlacement(
            name=name,
            x=x,
            y=y,
            orient=orient,
            is_fixed=is_fixed,
            fixed_type=fixed_type,
        )
    if not placements:
        raise ValueError(f"Parsed 0 placements from {path}")
    return placements
