from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_metric_line(line: str) -> dict[str, str] | None:
    line = line.strip()
    if not line.startswith("METRIC"):
        return None
    parts = line.split()
    out: dict[str, str] = {}
    for p in parts[1:]:
        if "=" not in p:
            continue
        k, v = p.split("=", 1)
        out[k.strip()] = v.strip()
    return out if out else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("results/results_summary.csv"))
    args = ap.parse_args()

    rows: list[dict[str, str]] = []
    for log_path in args.log:
        for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            row = parse_metric_line(line)
            if row is not None:
                row.setdefault("source", str(log_path))
                rows.append(row)

    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
