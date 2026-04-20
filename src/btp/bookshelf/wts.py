from __future__ import annotations

from pathlib import Path

from .util import iter_bookshelf_lines


def parse_wts(path: Path) -> dict[str, float]:
    weights: dict[str, float] = {}
    for line in iter_bookshelf_lines(path):
        if line.startswith("UCLA"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        weights[parts[0]] = float(parts[1])
    return weights
