from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from btp.bookshelf.scl import compute_core_bbox
from btp.bookshelf.types import BookshelfBenchmark
from btp.graph.to_pyg import MacroSelection, detect_macros


@dataclass(frozen=True)
class MaskingConfig:
    grid: tuple[int, int] = (64, 64)
    hotspot_density_threshold: float = 0.6
    hotspot_overlap_fraction_max: float = 0.1


def compute_macro_density(
    bs: BookshelfBenchmark,
    placements_xy: dict[str, tuple[float, float]],
    macro_cfg: MacroSelection | None = None,
    grid: tuple[int, int] = (64, 64),
) -> np.ndarray:
    macro_cfg = macro_cfg or MacroSelection()
    macros = detect_macros(bs, cfg=macro_cfg)

    x0, y0, x1, y1 = compute_core_bbox(bs.rows)
    w = max(1.0, float(x1 - x0))
    h = max(1.0, float(y1 - y0))
    gx, gy = grid
    bin_w = w / gx
    bin_h = h / gy
    bin_area = max(1e-9, bin_w * bin_h)

    wh = {n.name: (float(n.width), float(n.height)) for n in bs.nodes}
    area = np.zeros((gy, gx), dtype=np.float64)

    for m in macros:
        mx, my = placements_xy.get(m, (0.0, 0.0))
        mw, mh = wh.get(m, (0.0, 0.0))
        lx = int(np.floor((mx - x0) / w * gx))
        ux = int(np.ceil(((mx + mw) - x0) / w * gx))
        ly = int(np.floor((my - y0) / h * gy))
        uy = int(np.ceil(((my + mh) - y0) / h * gy))
        lx = max(0, min(gx - 1, lx))
        ux = max(0, min(gx, ux))
        ly = max(0, min(gy - 1, ly))
        uy = max(0, min(gy, uy))
        if ux <= lx or uy <= ly:
            continue

        per_bin = (mw * mh) / float((ux - lx) * (uy - ly))
        area[ly:uy, lx:ux] += per_bin

    density = area / bin_area
    return density


def compute_macro_overlap_flags(
    bs: BookshelfBenchmark,
    placements_xy: dict[str, tuple[float, float]],
    macro_cfg: MacroSelection | None = None,
) -> dict[str, bool]:
    macro_cfg = macro_cfg or MacroSelection()
    macros = sorted(detect_macros(bs, cfg=macro_cfg))
    wh = {n.name: (float(n.width), float(n.height)) for n in bs.nodes}

    rects = {}
    for m in macros:
        x, y = placements_xy.get(m, (0.0, 0.0))
        w, h = wh.get(m, (0.0, 0.0))
        rects[m] = (x, y, x + w, y + h)

    def intersects(a, b) -> bool:
        ax0, ay0, ax1, ay1 = a
        bx0, by0, bx1, by1 = b
        return not (ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0)

    overlaps = {m: False for m in macros}
    for i, mi in enumerate(macros):
        for mj in macros[i + 1 :]:
            if intersects(rects[mi], rects[mj]):
                overlaps[mi] = True
                overlaps[mj] = True
    return overlaps


def compute_freeze_mask(
    bs: BookshelfBenchmark,
    placements_xy: dict[str, tuple[float, float]],
    macro_cfg: MacroSelection | None = None,
    cfg: MaskingConfig | None = None,
) -> dict[str, bool]:
    macro_cfg = macro_cfg or MacroSelection()
    cfg = cfg or MaskingConfig()
    macros = detect_macros(bs, cfg=macro_cfg)
    density = compute_macro_density(bs, placements_xy, macro_cfg=macro_cfg, grid=cfg.grid)
    hotspots = density >= float(cfg.hotspot_density_threshold)

    x0, y0, x1, y1 = compute_core_bbox(bs.rows)
    w = max(1.0, float(x1 - x0))
    h = max(1.0, float(y1 - y0))
    gx, gy = cfg.grid

    overlaps = compute_macro_overlap_flags(bs, placements_xy, macro_cfg=macro_cfg)
    wh = {n.name: (float(n.width), float(n.height)) for n in bs.nodes}

    mask: dict[str, bool] = {}
    for m in macros:
        if overlaps.get(m, False):
            mask[m] = False
            continue
        mx, my = placements_xy.get(m, (0.0, 0.0))
        mw, mh = wh.get(m, (0.0, 0.0))
        lx = int(np.floor((mx - x0) / w * gx))
        ux = int(np.ceil(((mx + mw) - x0) / w * gx))
        ly = int(np.floor((my - y0) / h * gy))
        uy = int(np.ceil(((my + mh) - y0) / h * gy))
        lx = max(0, min(gx - 1, lx))
        ux = max(0, min(gx, ux))
        ly = max(0, min(gy - 1, ly))
        uy = max(0, min(gy, uy))
        if ux <= lx or uy <= ly:
            mask[m] = True
            continue
        frac = float(np.mean(hotspots[ly:uy, lx:ux]))
        mask[m] = frac <= float(cfg.hotspot_overlap_fraction_max)
    return mask
