from __future__ import annotations

import argparse
import gzip
import shutil
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import requests
from tqdm import tqdm


@dataclass(frozen=True)
class Benchmark:
    name: str
    url: str


BENCHMARKS: dict[str, Benchmark] = {
    "adaptec1": Benchmark(
        name="adaptec1",
        url="http://www.ispd.cc/contests/05/ispd05-contest/adaptec1.tar.gz",
    ),
    "adaptec2": Benchmark(
        name="adaptec2",
        url="http://www.ispd.cc/contests/05/ispd05-contest/benchmarks/adaptec2.tar.gz",
    ),
    "adaptec4": Benchmark(
        name="adaptec4",
        url="http://www.ispd.cc/contests/05/ispd05-contest/benchmarks/adaptec4.tar.gz",
    ),
    "bigblue1": Benchmark(
        name="bigblue1",
        url="http://www.ispd.cc/contests/05/ispd05-contest/benchmarks/bigblue1.tar.gz",
    ),
    "bigblue3": Benchmark(
        name="bigblue3",
        url="http://www.ispd.cc/contests/05/ispd05-contest/benchmarks/bigblue3.tar.gz",
    ),
}


def _download(url: str, dst: Path, chunk_size: int = 1 << 20) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        with tqdm(total=total, unit="B", unit_scale=True, desc=dst.name) as pbar:
            with open(dst, "wb") as f:
                for chunk in r.iter_content(chunk_size=chunk_size):
                    if not chunk:
                        continue
                    f.write(chunk)
                    pbar.update(len(chunk))


def _safe_extract_tar_gz(archive_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, mode="r:gz") as tf:
        for member in tf.getmembers():
            member_path = out_dir / member.name
            if not str(member_path.resolve()).startswith(str(out_dir.resolve())):
                raise RuntimeError(f"Blocked path traversal in tar: {member.name}")
        tf.extractall(out_dir)


def _find_benchmark_root(extract_dir: Path, circuit: str) -> Path:
    candidates = [p for p in extract_dir.rglob(f"{circuit}.aux")]
    if not candidates:
        candidates = [p for p in extract_dir.rglob(f"{circuit}.aux.gz")]
    if not candidates:
        raise FileNotFoundError(f"Could not find {circuit}.aux under {extract_dir}")
    return candidates[0].parent


def _copy_or_decompress(src: Path, dst: Path) -> None:
    if src.suffix == ".gz":
        with gzip.open(src, "rb") as fin:
            with open(dst, "wb") as fout:
                shutil.copyfileobj(fin, fout)
        return
    dst.write_bytes(src.read_bytes())


def _rmtree(path: Path) -> None:
    if not path.exists():
        return
    for p in sorted(path.rglob("*"), reverse=True):
        if p.is_file():
            p.unlink()
        else:
            p.rmdir()
    path.rmdir()


def download_and_extract(circuits: Iterable[str], out_root: Path, cache_root: Path) -> None:
    for circuit in circuits:
        if circuit not in BENCHMARKS:
            raise ValueError(f"Unknown circuit '{circuit}'. Known: {sorted(BENCHMARKS)}")
        bench = BENCHMARKS[circuit]

        circuit_out = out_root / circuit
        circuit_out.mkdir(parents=True, exist_ok=True)

        archive_path = cache_root / f"{circuit}.tar.gz"
        if not archive_path.exists():
            _download(bench.url, archive_path)

        marker = circuit_out / ".extracted"
        if marker.exists():
            continue

        tmp_extract = circuit_out / "_extract_tmp"
        _rmtree(tmp_extract)
        tmp_extract.mkdir(parents=True, exist_ok=True)
        _safe_extract_tar_gz(archive_path, tmp_extract)

        root = _find_benchmark_root(tmp_extract, circuit)
        for src in root.iterdir():
            if src.is_dir():
                continue
            dst_name = src.name[:-3] if src.suffix == ".gz" else src.name
            dst = circuit_out / dst_name
            if dst.exists():
                continue
            _copy_or_decompress(src, dst)

        _rmtree(tmp_extract)
        marker.write_text("ok\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--circuits",
        nargs="+",
        default=["adaptec1", "adaptec2", "bigblue1", "adaptec4", "bigblue3"],
        help="Circuit names to download",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/raw/ispd2005"),
        help="Output root for extracted benchmarks",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path(".cache/ispd2005"),
        help="Cache directory for downloaded tarballs",
    )
    args = parser.parse_args()

    download_and_extract(args.circuits, out_root=args.out, cache_root=args.cache)


if __name__ == "__main__":
    main()
