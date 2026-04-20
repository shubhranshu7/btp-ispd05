from __future__ import annotations

from pathlib import Path

from .auxfile import parse_aux
from .nets import parse_nets
from .nodes import parse_nodes
from .pl import parse_pl
from .scl import parse_scl
from .types import BookshelfBenchmark, BookshelfNet
from .wts import parse_wts


def load_bookshelf_benchmark(root: Path) -> BookshelfBenchmark:
    root = root.resolve()
    aux_files = list(root.glob("*.aux"))
    if not aux_files:
        raise FileNotFoundError(f"No .aux found under {root}")
    aux_path = aux_files[0]
    name = aux_path.stem
    aux_list = parse_aux(aux_path)

    def find(ext: str) -> Path:
        matches = list(root.glob(f"*.{ext}"))
        if matches:
            return matches[0]
        raise FileNotFoundError(f"Missing .{ext} in {root}")

    nodes_path = find("nodes")
    nets_path = find("nets")
    pl_path = find("pl")
    scl_path = find("scl")
    wts_path = None
    try:
        wts_path = find("wts")
    except FileNotFoundError:
        wts_path = None

    nodes = parse_nodes(nodes_path)
    nets = parse_nets(nets_path)
    placements = parse_pl(pl_path)
    rows = parse_scl(scl_path)

    if wts_path is not None:
        weights = parse_wts(wts_path)
        nets = [BookshelfNet(name=n.name, pins=n.pins, weight=weights.get(n.name)) for n in nets]

    return BookshelfBenchmark(
        root=root,
        name=name,
        nodes=nodes,
        nets=nets,
        placements=placements,
        rows=rows,
        aux_files=aux_list,
    )
