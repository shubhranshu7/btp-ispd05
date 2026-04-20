from __future__ import annotations

from btp.bookshelf.types import BookshelfBenchmark
from btp.graph.to_pyg import detect_macros


def _rect_intersection_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


def macro_overlap_area(bs: BookshelfBenchmark, placements_xy: dict[str, tuple[float, float]] | None = None) -> float:
    macros = detect_macros(bs)
    node_wh = {n.name: (float(n.width), float(n.height)) for n in bs.nodes}
    rects: list[tuple[float, float, float, float]] = []
    for name in macros:
        if placements_xy is not None and name in placements_xy:
            x, y = placements_xy[name]
        else:
            pl = bs.placements.get(name)
            if pl is None:
                continue
            x, y = float(pl.x), float(pl.y)
        w, h = node_wh.get(name, (0.0, 0.0))
        rects.append((x, y, x + w, y + h))

    area = 0.0
    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            area += _rect_intersection_area(rects[i], rects[j])
    return float(area)
