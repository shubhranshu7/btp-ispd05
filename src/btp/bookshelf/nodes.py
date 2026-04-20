from __future__ import annotations

from pathlib import Path

from .types import BookshelfNode
from .util import iter_bookshelf_lines


def parse_nodes(path: Path) -> list[BookshelfNode]:
    nodes: list[BookshelfNode] = []
    for line in iter_bookshelf_lines(path):
        if line.startswith("UCLA"):
            continue
        if line.startswith("NumNodes") or line.startswith("NumTerminals"):
            continue
        parts = line.split()
        if len(parts) < 3:
            continue
        name = parts[0]
        width = int(float(parts[1]))
        height = int(float(parts[2]))
        terminal_type = None
        is_terminal = False
        if len(parts) >= 4:
            terminal_type = parts[3]
            is_terminal = terminal_type.startswith("terminal")
        nodes.append(
            BookshelfNode(
                name=name,
                width=width,
                height=height,
                is_terminal=is_terminal,
                terminal_type=terminal_type,
            )
        )
    if not nodes:
        raise ValueError(f"Parsed 0 nodes from {path}")
    return nodes
