from __future__ import annotations

from pathlib import Path

from .types import BookshelfNet, BookshelfPin
from .util import iter_bookshelf_lines


def parse_nets(path: Path) -> list[BookshelfNet]:
    nets: list[BookshelfNet] = []
    current_name: str | None = None
    current_degree: int | None = None
    current_pins: list[BookshelfPin] = []

    def flush() -> None:
        nonlocal current_name, current_degree, current_pins
        if current_name is None:
            return
        if current_degree is not None and len(current_pins) != current_degree:
            raise ValueError(
                f"Net {current_name} expected degree {current_degree} but got {len(current_pins)}"
            )
        nets.append(BookshelfNet(name=current_name, pins=current_pins))
        current_name = None
        current_degree = None
        current_pins = []

    for line in iter_bookshelf_lines(path):
        if line.startswith("UCLA"):
            continue
        if line.startswith("NumNets") or line.startswith("NumPins"):
            continue
        if line.startswith("NetDegree"):
            flush()
            _, rest = line.split(":", 1)
            parts = rest.split()
            if not parts:
                raise ValueError(f"Bad NetDegree line: {line}")
            current_degree = int(parts[0])
            current_name = parts[1] if len(parts) >= 2 else f"net_{len(nets)}"
            continue

        if current_name is None:
            continue

        left, right = line, ""
        if ":" in line:
            left, right = [p.strip() for p in line.split(":", 1)]
        left_parts = left.split()
        if len(left_parts) < 2:
            raise ValueError(f"Bad pin line: {line}")
        node_name = left_parts[0]
        direction = left_parts[1]
        offx = 0
        offy = 0
        if right:
            r = right.split()
            if len(r) >= 2:
                offx = int(float(r[0]))
                offy = int(float(r[1]))
        current_pins.append(
            BookshelfPin(
                node_name=node_name,
                direction=direction,
                offset_x=offx,
                offset_y=offy,
            )
        )

    flush()
    if not nets:
        raise ValueError(f"Parsed 0 nets from {path}")
    return nets
