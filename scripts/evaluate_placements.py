from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from btp.bookshelf.load import load_bookshelf_benchmark
from btp.bookshelf.pl import parse_pl
from btp.metrics.congestion import congestion_rudy
from btp.metrics.hpwl import hpwl
from btp.metrics.overlap import macro_overlap_area


def load_xy_from_pl(pl_path: Path) -> dict[str, tuple[float, float]]:
    pl = parse_pl(pl_path)
    return {name: (float(p.x), float(p.y)) for name, p in pl.items()}


def evaluate_one(bs_root: Path, stage_pl: Path | None) -> dict[str, float]:
    bs = load_bookshelf_benchmark(bs_root)
    placements_xy = {name: (float(p.x), float(p.y)) for name, p in bs.placements.items()}
    if stage_pl is not None:
        placements_xy.update(load_xy_from_pl(stage_pl))

    h = hpwl(bs, placements_xy=placements_xy)
    ov = macro_overlap_area(bs, placements_xy=placements_xy)
    cong_peak, cong_avg = congestion_rudy(bs, placements_xy=placements_xy, grid=(64, 64))
    return {
        "hpwl": float(h),
        "overlap": float(ov),
        "cong_peak": float(cong_peak),
        "cong_avg": float(cong_avg),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--circuits",
        nargs="+",
        default=["adaptec1", "adaptec2", "bigblue1", "adaptec4", "bigblue3"],
    )
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw/ispd2005"))
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("results/results_summary.csv"))
    args = parser.parse_args()

    rows = []
    for circuit in args.circuits:
        bs_root = args.raw_root / circuit
        stage2 = args.runs_root / circuit / "stage2_rough.pl"
        stage3 = args.runs_root / circuit / "stage3_output.pl"
        stage4 = args.runs_root / circuit / "openroad" / "stage4_legalized.pl"
        r0 = evaluate_one(bs_root, None)
        r2 = evaluate_one(bs_root, stage2 if stage2.exists() else None)
        r3 = evaluate_one(bs_root, stage3 if stage3.exists() else None)
        r4 = evaluate_one(bs_root, stage4 if stage4.exists() else None)

        row = {
            "circuit": circuit,
            "baseline_hpwl": r0["hpwl"],
            "baseline_overlap": r0["overlap"],
            "baseline_cong_peak": r0["cong_peak"],
            "baseline_cong_avg": r0["cong_avg"],
            "stage2_hpwl": r2["hpwl"],
            "stage2_overlap": r2["overlap"],
            "stage2_cong_peak": r2["cong_peak"],
            "stage2_cong_avg": r2["cong_avg"],
            "stage3_hpwl": r3["hpwl"],
            "stage3_overlap": r3["overlap"],
            "stage3_cong_peak": r3["cong_peak"],
            "stage3_cong_avg": r3["cong_avg"],
            "stage4_hpwl": r4["hpwl"],
            "stage4_overlap": r4["overlap"],
            "stage4_cong_peak": r4["cong_peak"],
            "stage4_cong_avg": r4["cong_avg"],
        }
        rows.append(row)

        print(
            f"METRIC circuit={circuit} "
            f"baseline_hpwl={row['baseline_hpwl']:.3f} stage2_hpwl={row['stage2_hpwl']:.3f} stage3_hpwl={row['stage3_hpwl']:.3f} "
            f"baseline_ov={row['baseline_overlap']:.3f} stage2_ov={row['stage2_overlap']:.3f} stage3_ov={row['stage3_overlap']:.3f}"
        )

    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
