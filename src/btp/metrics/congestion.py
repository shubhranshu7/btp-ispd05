from __future__ import annotations

import math

import numpy as np

from btp.bookshelf.scl import compute_core_bbox
from btp.bookshelf.types import BookshelfBenchmark


def congestion_rudy(
    bs: BookshelfBenchmark,
    placements_xy: dict[str, tuple[float, float]] | None = None,
    grid: tuple[int, int] = (64, 64),
) -> tuple[float, float]:
    x0, y0, x1, y1 = compute_core_bbox(bs.rows)
    w = max(1.0, float(x1 - x0))
    h = max(1.0, float(y1 - y0))
    gx, gy = grid
    demand = np.zeros((gy, gx), dtype=np.float64)

    node_wh = {n.name: (float(n.width), float(n.height)) for n in bs.nodes}

    def node_xy(name: str) -> tuple[float, float]:
        if placements_xy is not None and name in placements_xy:
            return placements_xy[name]
        pl = bs.placements.get(name)
        if pl is None:
            return 0.0, 0.0
        return float(pl.x), float(pl.y)

    for net in bs.nets:
        xs: list[float] = []
        ys: list[float] = []
        for pin in net.pins:
            nx, ny = node_xy(pin.node_name)
            pw, ph = node_wh.get(pin.node_name, (0.0, 0.0))
            cx = nx + 0.5 * pw + float(pin.offset_x)
            cy = ny + 0.5 * ph + float(pin.offset_y)
            xs.append(cx)
            ys.append(cy)
        if not xs:
            continue
        bbx0 = min(xs)
        bby0 = min(ys)
        bbx1 = max(xs)
        bby1 = max(ys)
        wgt = float(net.weight) if net.weight is not None else 1.0

        lx = int(math.floor((bbx0 - x0) / w * gx))
        ux = int(math.ceil((bbx1 - x0) / w * gx))
        ly = int(math.floor((bby0 - y0) / h * gy))
        uy = int(math.ceil((bby1 - y0) / h * gy))
        lx = max(0, min(gx - 1, lx))
        ux = max(0, min(gx, ux))
        ly = max(0, min(gy - 1, ly))
        uy = max(0, min(gy, uy))

        if ux <= lx or uy <= ly:
            continue

        bbox_area = float((ux - lx) * (uy - ly))
        demand[ly:uy, lx:ux] += wgt / bbox_area

    peak = float(np.max(demand))
    avg = float(np.mean(demand))
    return peak, avg
