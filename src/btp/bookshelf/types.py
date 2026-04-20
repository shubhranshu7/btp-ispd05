from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


Orient = Literal["N", "S", "E", "W", "FN", "FS", "FE", "FW"]


@dataclass(frozen=True)
class BookshelfNode:
    name: str
    width: int
    height: int
    is_terminal: bool
    terminal_type: str | None = None


@dataclass(frozen=True)
class BookshelfPlacement:
    name: str
    x: int
    y: int
    orient: Orient
    is_fixed: bool
    fixed_type: str | None = None


@dataclass(frozen=True)
class BookshelfPin:
    node_name: str
    direction: str
    offset_x: int
    offset_y: int


@dataclass(frozen=True)
class BookshelfNet:
    name: str
    pins: list[BookshelfPin]
    weight: float | None = None


@dataclass(frozen=True)
class BookshelfSubrow:
    origin_x: int
    num_sites: int


@dataclass(frozen=True)
class BookshelfRow:
    coordinate_y: int
    height: int
    site_width: int
    site_spacing: int
    subrows: list[BookshelfSubrow]


@dataclass(frozen=True)
class BookshelfBenchmark:
    root: Path
    name: str
    nodes: list[BookshelfNode]
    nets: list[BookshelfNet]
    placements: dict[str, BookshelfPlacement]
    rows: list[BookshelfRow]
    aux_files: list[str]
