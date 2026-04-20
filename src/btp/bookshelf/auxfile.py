from __future__ import annotations

from pathlib import Path

from .util import iter_bookshelf_lines


def parse_aux(path: Path) -> list[str]:
    lines = list(iter_bookshelf_lines(path))
    if not lines:
        raise ValueError(f"Empty aux file: {path}")

    first = lines[0]
    if ":" not in first:
        raise ValueError(f"Unexpected aux header: {first}")
    _, rest = first.split(":", 1)
    files = [tok.strip() for tok in rest.split() if tok.strip()]
    return files
