from __future__ import annotations

import argparse
from pathlib import Path

import torch

from btp.bookshelf.load import load_bookshelf_benchmark
from btp.graph.to_pyg import bookshelf_to_pyg_data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--circuits",
        nargs="+",
        default=["adaptec1", "adaptec2", "bigblue1", "adaptec4", "bigblue3"],
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("data/raw/ispd2005"),
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("data/processed"),
    )
    args = parser.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)

    for circuit in args.circuits:
        bench_dir = args.raw_root / circuit
        bs = load_bookshelf_benchmark(bench_dir)
        data = bookshelf_to_pyg_data(bs)
        out_path = args.out_root / f"{circuit}.pt"
        torch.save(data, out_path)
        print(f"Saved {circuit} -> {out_path}")


if __name__ == "__main__":
    main()
