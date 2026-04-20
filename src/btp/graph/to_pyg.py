from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import torch
from torch_geometric.data import Data

from btp.bookshelf.scl import compute_core_bbox
from btp.bookshelf.types import BookshelfBenchmark


@dataclass(frozen=True)
class MacroSelection:
    min_height_in_rows: int = 10
    min_width_in_sites: int = 10


def detect_macros(bs: BookshelfBenchmark, cfg: MacroSelection | None = None) -> set[str]:
    cfg = cfg or MacroSelection()
    row_height = bs.rows[0].height
    site_width = bs.rows[0].site_width
    macros: set[str] = set()
    for n in bs.nodes:
        if n.is_terminal:
            continue
        if n.height >= cfg.min_height_in_rows * row_height or n.width >= cfg.min_width_in_sites * site_width:
            macros.add(n.name)
    return macros


def bookshelf_to_networkx(bs: BookshelfBenchmark) -> nx.Graph:
    g = nx.Graph()
    for node in bs.nodes:
        g.add_node(
            f"inst:{node.name}",
            bipartite=0,
            width=node.width,
            height=node.height,
            terminal=node.is_terminal,
        )
    for net in bs.nets:
        g.add_node(
            f"net:{net.name}",
            bipartite=1,
            weight=net.weight if net.weight is not None else 1.0,
        )
        for pin in net.pins:
            g.add_edge(
                f"inst:{pin.node_name}",
                f"net:{net.name}",
                direction=pin.direction,
                offset_x=pin.offset_x,
                offset_y=pin.offset_y,
            )
    return g


def bookshelf_to_pyg_data(bs: BookshelfBenchmark, macro_cfg: MacroSelection | None = None) -> Data:
    g = bookshelf_to_networkx(bs)
    macros = detect_macros(bs, cfg=macro_cfg)
    name_to_idx: dict[str, int] = {n.name: i for i, n in enumerate(bs.nodes)}
    idx_to_name: list[str] = [n.name for n in bs.nodes]

    x_list = []
    pos_list = []
    for n in bs.nodes:
        pl = bs.placements.get(n.name)
        px = pl.x if pl is not None else 0
        py = pl.y if pl is not None else 0
        x_list.append(
            [
                float(n.width),
                float(n.height),
                float(n.width * n.height),
                1.0 if n.is_terminal else 0.0,
                1.0 if n.name in macros else 0.0,
            ]
        )
        pos_list.append([float(px), float(py)])

    x = torch.tensor(x_list, dtype=torch.float)
    pos = torch.tensor(pos_list, dtype=torch.float)

    hyper_node = []
    hyper_edge = []
    pin_off = []
    for e_idx, net in enumerate(bs.nets):
        for pin in net.pins:
            n_idx = name_to_idx.get(pin.node_name)
            if n_idx is None:
                continue
            hyper_node.append(n_idx)
            hyper_edge.append(e_idx)
            pin_off.append([float(pin.offset_x), float(pin.offset_y)])

    hyperedge_index = torch.tensor([hyper_node, hyper_edge], dtype=torch.long)
    pin_offset = torch.tensor(pin_off, dtype=torch.float) if pin_off else torch.zeros((0, 2), dtype=torch.float)

    x_min, y_min, x_max, y_max = compute_core_bbox(bs.rows)
    core_bbox = torch.tensor([x_min, y_min, x_max, y_max], dtype=torch.float)

    data = Data(
        x=x,
        pos=pos,
        hyperedge_index=hyperedge_index,
        pin_offset=pin_offset,
        core_bbox=core_bbox,
    )
    data.node_names = idx_to_name
    data.net_names = [n.name for n in bs.nets]
    data.macro_mask = torch.tensor([name in macros for name in idx_to_name], dtype=torch.bool)
    data.terminal_mask = torch.tensor([n.is_terminal for n in bs.nodes], dtype=torch.bool)
    data.net_weight = torch.tensor(
        [float(n.weight) if n.weight is not None else 1.0 for n in bs.nets],
        dtype=torch.float,
    )
    data.nx_graph = g
    return data
