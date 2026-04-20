from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

from btp.bookshelf.load import load_bookshelf_benchmark
from btp.bookshelf.pl import parse_pl
from btp.bookshelf.scl import compute_core_bbox
from btp.bookshelf.types import BookshelfBenchmark
from btp.bookshelf.write_pl import write_pl
from btp.graph.to_pyg import MacroSelection, detect_macros


def load_xy_from_pl(pl_path: Path) -> dict[str, tuple[float, float]]:
    pl = parse_pl(pl_path)
    return {name: (float(p.x), float(p.y)) for name, p in pl.items()}


def write_macro_only_lef(bs: BookshelfBenchmark, macros: list[str], out_path: Path) -> None:
    row0 = bs.rows[0]
    site_w = int(row0.site_width)
    site_h = int(row0.height)

    wh = {n.name: (int(n.width), int(n.height)) for n in bs.nodes}
    lines: list[str] = []
    lines += [
        "VERSION 5.8 ;",
        'BUSBITCHARS "[]" ;',
        'DIVIDERCHAR "/" ;',
        "UNITS",
        "  DATABASE MICRONS 1 ;",
        "END UNITS",
        "SITE CoreSite",
        f"  SIZE {site_w} BY {site_h} ;",
        "  CLASS CORE ;",
        "END CoreSite",
        "LAYER metal1",
        "  TYPE ROUTING ;",
        "  DIRECTION HORIZONTAL ;",
        f"  PITCH {max(1, site_w)} ;",
        "  WIDTH 1 ;",
        "END metal1",
    ]
    for m in macros:
        w, h = wh.get(m, (1, 1))
        lines += [
            f"MACRO {m}",
            "  CLASS BLOCK ;",
            "  ORIGIN 0 0 ;",
            f"  SIZE {w} BY {h} ;",
            "  SYMMETRY X Y ;",
            "  SITE CoreSite ;",
            "  PIN DUMMY",
            "    DIRECTION INOUT ;",
            "    USE SIGNAL ;",
            "    PORT",
            "      LAYER metal1 ;",
            "      RECT 0 0 1 1 ;",
            "    END",
            "  END DUMMY",
            f"END {m}",
        ]
    lines.append("END LIBRARY")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_macro_only_def(bs: BookshelfBenchmark, macros: list[str], out_path: Path) -> None:
    x0, y0, x1, y1 = compute_core_bbox(bs.rows)
    lines: list[str] = []
    lines += [
        "VERSION 5.8 ;",
        'DIVIDERCHAR "/" ;',
        'BUSBITCHARS "[]" ;',
        f"DESIGN {bs.name} ;",
        "UNITS DISTANCE MICRONS 1 ;",
        f"DIEAREA ( {x0} {y0} ) ( {x1} {y1} ) ;",
        f"COMPONENTS {len(macros)} ;",
    ]
    for m in macros:
        # Start UNPLACED to avoid pre-existing overlaps.
        lines.append(f"- {m} {m} + UNPLACED ;")
    lines += ["END COMPONENTS", "END DESIGN"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_offsets(step_x: int, step_y: int, max_steps: int) -> list[tuple[int, int]]:
    offsets = []
    for i in range(-max_steps, max_steps + 1):
        for j in range(-max_steps, max_steps + 1):
            offsets.append((i * step_x, j * step_y))
    offsets.sort(key=lambda d: (abs(d[0]) + abs(d[1]), abs(d[0]), abs(d[1])))
    seen = set()
    uniq = []
    for o in offsets:
        if o in seen:
            continue
        seen.add(o)
        uniq.append(o)
    return uniq


def write_legalize_tcl(
    macros: list[str],
    desired_xy: dict[str, tuple[float, float]],
    lef_path: Path,
    def_path: Path,
    out_def_path: Path,
    step_x: int,
    step_y: int,
    max_steps: int,
    out_path: Path,
) -> None:
    offsets = make_offsets(step_x, step_y, max_steps=max_steps)
    offsets_tcl = " ".join([f"{{{dx} {dy}}}" for dx, dy in offsets])
    lines: list[str] = []
    lines += [
        f"read_lef {lef_path.as_posix()}",
        f"read_def {def_path.as_posix()}",
        "make_tracks",
        "set offsets {" + offsets_tcl + "}",
        "proc try_place {name x y} {",
        "  if {[catch {place_macro -macro_name $name -location [list $x $y]} msg]} {",
        "    return 0",
        "  }",
        "  return 1",
        "}",
    ]
    for m in macros:
        x, y = desired_xy.get(m, (0.0, 0.0))
        lines += [
            f"set name {m}",
            f"set x0 {int(round(x))}",
            f"set y0 {int(round(y))}",
            "set placed 0",
            "foreach off $offsets {",
            "  lassign $off dx dy",
            "  set x [expr {$x0 + $dx}]",
            "  set y [expr {$y0 + $dy}]",
            "  if {[try_place $name $x $y]} {",
            "    set placed 1",
            "    break",
            "  }",
            "}",
            "if {!$placed} {",
            '  puts "ERROR: failed to legalize $name"',
            "  exit 2",
            "}",
        ]
    lines += [
        "check_placement",
        f"write_def {out_def_path.as_posix()}",
        "exit 0",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_macro_xy_from_def(def_path: Path, macro_set: set[str]) -> dict[str, tuple[float, float]]:
    xy: dict[str, tuple[float, float]] = {}
    for raw in def_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line.startswith("-"):
            continue
        # Example: - inst master + PLACED ( x y ) N ;
        parts = line.split()
        if len(parts) < 10:
            continue
        inst = parts[1]
        if inst not in macro_set:
            continue
        if "+" not in parts:
            continue
        try:
            plus_idx = parts.index("+")
        except ValueError:
            continue
        if plus_idx + 1 >= len(parts):
            continue
        status = parts[plus_idx + 1]
        if status not in {"PLACED", "FIXED"}:
            continue
        try:
            paren_idx = parts.index("(")
        except ValueError:
            continue
        if paren_idx + 3 >= len(parts):
            continue
        try:
            x = float(parts[paren_idx + 1])
            y = float(parts[paren_idx + 2])
        except ValueError:
            continue
        xy[inst] = (x, y)
    return xy


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--circuit", required=True)
    p.add_argument("--raw-root", type=Path, default=Path("data/raw/ispd2005"))
    p.add_argument("--runs-root", type=Path, default=Path("runs"))
    p.add_argument("--in-pl", type=Path, default=None)
    p.add_argument("--openroad-bin", type=str, default="openroad")
    p.add_argument("--max-steps", type=int, default=20)
    args = p.parse_args()

    bench_dir = args.raw_root / args.circuit
    bs = load_bookshelf_benchmark(bench_dir)
    macros = sorted(detect_macros(bs, cfg=MacroSelection()))
    desired_xy = {name: (float(p.x), float(p.y)) for name, p in bs.placements.items()}
    if args.in_pl is not None:
        desired_xy.update(load_xy_from_pl(args.in_pl))

    out_dir = args.runs_root / args.circuit / "openroad"
    lef_path = out_dir / "macros.lef"
    def_path = out_dir / "macros_unplaced.def"
    tcl_path = out_dir / "legalize.tcl"
    legalized_def = out_dir / "legalized.def"
    legalized_pl = out_dir / "stage4_legalized.pl"

    write_macro_only_lef(bs, macros, lef_path)
    write_macro_only_def(bs, macros, def_path)

    row0 = bs.rows[0]
    step_x = int(max(1, row0.site_width))
    step_y = int(max(1, row0.height))
    write_legalize_tcl(
        macros=macros,
        desired_xy=desired_xy,
        lef_path=lef_path,
        def_path=def_path,
        out_def_path=legalized_def,
        step_x=step_x,
        step_y=step_y,
        max_steps=args.max_steps,
        out_path=tcl_path,
    )

    openroad = shutil.which(args.openroad_bin)
    if openroad is None:
        raise FileNotFoundError(
            f"OpenROAD binary not found: {args.openroad_bin}. "
            "Install OpenROAD (preferably in WSL) and re-run with --openroad-bin."
        )

    cmd = [openroad, "-exit", str(tcl_path)]
    subprocess.run(cmd, check=True)

    legal_xy = parse_macro_xy_from_def(legalized_def, macro_set=set(macros))
    # Only update macros; keep other nodes from desired placement.
    desired_xy.update(legal_xy)
    write_pl(bs, legalized_pl, updated_xy=desired_xy)
    print(f"Wrote {legalized_pl}")


if __name__ == "__main__":
    main()
