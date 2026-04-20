# Handoff: ISPD 2005 Macro Placement RL (BTP)

This repo implements a research-grade **macro placement** pipeline for the **ISPD 2005 placement contest** benchmarks using **graph embeddings + RL (Ray RLlib PPO)**.

## What it does (high level)

- **Input**: ISPD'05 benchmarks in **Bookshelf** format (`*.aux`, `*.nodes`, `*.nets`, `*.pl`, ...).
- **Graph**: converts Bookshelf to a PyTorch Geometric `Data` object and embeds it with a small **hypergraph GNN**.
- **RL**:
  - **Stage 2**: global macro placement with PPO → writes `stage2_rough.pl`.
  - **Stage 3**: masking + local refinement PPO → writes `stage3_output.pl`.
- **Optional Stage 4**: OpenROAD macro snapping/legalization → writes `stage4_legalized.pl`.
- **Report (Stage 5)**: evaluates baseline / stage2 / stage3 / stage4 metrics and writes `results/results_summary.csv`.

## Repo map

- `scripts/` — runnable entrypoints:
  - `download_ispd2005.py` — download + extract benchmarks
  - `build_pyg_dataset.py` — Bookshelf → PyG `.pt` dataset
  - `train_stage2.py` — PPO global placement
  - `train_stage3.py` — PPO local refine with masking
  - `openroad_legalize.py` — optional OpenROAD legalization
  - `evaluate_placements.py` — produce the final CSV report
- `src/btp/` — library code:
  - `bookshelf/` parsing/writing
  - `graph/` conversion to PyG
  - `models/gnn_encoder.py` — HypergraphConv encoder
  - `rl/envs/` — Gymnasium envs used by RLlib
  - `metrics/` — HPWL, overlap, congestion (RUDY)

## End-to-end: from zero to report (WSL/Linux)

These commands are intended for **Ubuntu (WSL2 or native Linux)**.

### 0) System dependencies

```bash
sudo apt-get update
sudo apt-get install -y python3.10 python3.10-venv python3-pip git build-essential
```

### 1) Create and activate a venv

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
```

### 2) Install PyTorch (GPU/CUDA)

Install the **CUDA-enabled** PyTorch wheel that matches the machine’s NVIDIA driver/CUDA support:

- https://pytorch.org/get-started/locally/

Then sanity-check:

```bash
python - <<'PY'
import torch
print('torch:', torch.__version__)
print('cuda available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('gpu:', torch.cuda.get_device_name(0))
PY
```

### 3) Install PyTorch Geometric (PyG)

Follow the official wheel matrix (must match your exact `torch` + CUDA build):

- https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html

### 4) Install remaining Python deps + the package

```bash
pip install -r requirements.txt
pip install -e .
```

### 5) Download ISPD'05 benchmarks (Stage 1)

```bash
python scripts/download_ispd2005.py --circuits adaptec1 adaptec2 bigblue1 adaptec4 bigblue3
```

Outputs:
- `data/raw/ispd2005/<circuit>/...`

### 6) Build PyG dataset (Stage 1b)

```bash
python scripts/build_pyg_dataset.py --circuits adaptec1 adaptec2 bigblue1 adaptec4 bigblue3
```

Outputs:
- `data/processed/<circuit>.pt`

### 7) Train Stage 2 (global PPO) and write `stage2_rough.pl`

```bash
python scripts/train_stage2.py \
  --train-circuits adaptec1 adaptec2 bigblue1 \
  --eval-circuits adaptec1 adaptec2 bigblue1 adaptec4 bigblue3 \
  --iters 5 \
  --device cuda \
  --num-gpus 1
```

Outputs:
- `runs/<circuit>/stage2_rough.pl`
- `runs/checkpoints/stage2/<circuit>/...`

Notes:
- `--device` controls the **GNN embedding device** used inside the env (`cpu`, `cuda`, `cuda:0`, ...).
- `--num-gpus` controls RLlib’s GPU allocation for PPO (set `0` for CPU-only).

### 8) Train Stage 3 (masked local refine PPO) and write `stage3_output.pl`

```bash
python scripts/train_stage3.py \
  --circuits adaptec1 adaptec2 bigblue1 adaptec4 bigblue3 \
  --iters 3 \
  --device cuda \
  --num-gpus 1
```

Outputs:
- `runs/<circuit>/stage3_output.pl`
- `runs/checkpoints/stage3/<circuit>/...`

### 9) (Optional) Stage 4: OpenROAD legalization → `stage4_legalized.pl`

Requires an OpenROAD binary available as `openroad`.

```bash
python scripts/openroad_legalize.py --circuit adaptec1 --in-pl runs/adaptec1/stage3_output.pl
```

Outputs:
- `runs/<circuit>/openroad/macros.lef`
- `runs/<circuit>/openroad/macros_unplaced.def`
- `runs/<circuit>/openroad/legalize.tcl`
- `runs/<circuit>/openroad/stage4_legalized.pl`

### 10) Stage 5: Evaluate and generate the report CSV

```bash
python scripts/evaluate_placements.py --circuits adaptec1 adaptec2 bigblue1 adaptec4 bigblue3
```

Outputs:
- `results/results_summary.csv`

The CSV always includes baseline + stage2 + stage3 columns; stage4 columns are meaningful only if `runs/<circuit>/openroad/stage4_legalized.pl` exists.

## Copy/paste context for a new chat

If you’re starting a new chat with an assistant, paste this:

- Repo: ISPD 2005 macro placement RL (Bookshelf → PyG graph → RLlib PPO)
- Primary entrypoints: `scripts/download_ispd2005.py`, `scripts/build_pyg_dataset.py`, `scripts/train_stage2.py`, `scripts/train_stage3.py`, optional `scripts/openroad_legalize.py`, and `scripts/evaluate_placements.py`
- Goal: run the full pipeline through `results/results_summary.csv`
- Environment: Ubuntu/WSL2, Python 3.10 venv, CUDA PyTorch + matching PyG wheels
- Outputs to look for: `runs/*/stage2_rough.pl`, `runs/*/stage3_output.pl`, optional `runs/*/openroad/stage4_legalized.pl`, and final `results/results_summary.csv`
