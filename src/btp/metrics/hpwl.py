from __future__ import annotations

from dataclasses import dataclass

from btp.bookshelf.types import BookshelfBenchmark


@dataclass(frozen=True)
class HpwlConfig:
    pin_offset_reference: str = "center"  # "center" | "lower_left"


def hpwl(
    bs: BookshelfBenchmark,
    placements_xy: dict[str, tuple[float, float]] | None = None,
    cfg: HpwlConfig | None = None,
) -> float:
    cfg = cfg or HpwlConfig()
    node_wh = {n.name: (float(n.width), float(n.height)) for n in bs.nodes}

    def node_xy(name: str) -> tuple[float, float]:
        if placements_xy is not None and name in placements_xy:
            return placements_xy[name]
        pl = bs.placements.get(name)
        if pl is None:
            return 0.0, 0.0
        return float(pl.x), float(pl.y)

    total = 0.0
    for net in bs.nets:
        xs: list[float] = []
        ys: list[float] = []
        for pin in net.pins:
            x0, y0 = node_xy(pin.node_name)
            w, h = node_wh.get(pin.node_name, (0.0, 0.0))
            if cfg.pin_offset_reference == "center":
                base_x = x0 + 0.5 * w
                base_y = y0 + 0.5 * h
            else:
                base_x = x0
                base_y = y0
            xs.append(base_x + float(pin.offset_x))
            ys.append(base_y + float(pin.offset_y))
        if not xs:
            continue
        wgt = float(net.weight) if net.weight is not None else 1.0
        total += wgt * ((max(xs) - min(xs)) + (max(ys) - min(ys)))
    return float(total)
