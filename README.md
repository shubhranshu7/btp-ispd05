# ISPD 2005 Macro Placement RL (BTP)

This workspace implements a research-grade pipeline to optimize **macro placement** on the **ISPD 2005 placement contest** benchmarks using **graph + RL**.

Execution model:

- Run everything in **WSL (Ubuntu)** inside a **single Python venv**
- CUDA-enabled PyTorch
- OpenROAD used only for macro snapping/legalization (metrics computed from Bookshelf in Python)

## Quickstart (WSL)

1. Open this folder in VS Code Remote - WSL.

2. Install system packages:

```bash
sudo apt-get update
sudo apt-get install -y python3.10 python3.10-venv python3-pip git build-essential
```

3. Create and activate a venv:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
```

4. Install PyTorch CUDA wheels (choose the correct command for your system):

- https://pytorch.org/get-started/locally/

5. Install PyTorch Geometric (PyG):

- https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html

6. Install Python deps:

```bash
pip install -r requirements.txt
pip install -e .
```

## Phase 1: Download ISPD'05

```bash
python scripts/download_ispd2005.py --circuits adaptec1 adaptec2 bigblue1 adaptec4 bigblue3
```

Outputs: `data/raw/ispd2005/<circuit>/`.

## Phase 1: Parse Bookshelf → PyG

```bash
python scripts/build_pyg_dataset.py --circuits adaptec1 adaptec2 bigblue1 adaptec4 bigblue3
```

Outputs: `data/processed/<circuit>.pt`.

## Phase 2: Stage 2 (Global RL) → stage2_rough.pl

Trains a PPO policy per circuit (sequential warm-start) and writes `runs/<circuit>/stage2_rough.pl`.

```bash
python scripts/train_stage2.py --train-circuits adaptec1 adaptec2 bigblue1 --eval-circuits adaptec1 adaptec2 bigblue1 adaptec4 bigblue3 --iters 5 --device cuda --num-gpus 1
```

## Phase 3: Stage 3 (Mask + Local RL refine) → stage3_output.pl

Computes density hotspots from `stage2_rough.pl`, freezes macros in uncrowded/legal zones, then refines only the remaining macros.

```bash
python scripts/train_stage3.py --circuits adaptec1 adaptec2 bigblue1 adaptec4 bigblue3 --iters 3 --device cuda --num-gpus 1
```

Outputs: `runs/<circuit>/stage3_output.pl`.

## Phase 5: Evaluate placements → results_summary.csv

```bash
python scripts/evaluate_placements.py --circuits adaptec1 adaptec2 bigblue1 adaptec4 bigblue3
```

Outputs: `results/results_summary.csv`.

If `runs/<circuit>/openroad/stage4_legalized.pl` exists, the CSV will also include `stage4_*` columns.

## OpenROAD: Macro snapping/legalization (Stage 4)

This step requires an OpenROAD installation available as `openroad` (recommended in WSL).

```bash
python scripts/openroad_legalize.py --circuit adaptec1 --in-pl runs/adaptec1/stage3_output.pl
```

Outputs:

- `runs/<circuit>/openroad/macros.lef`
- `runs/<circuit>/openroad/macros_unplaced.def`
- `runs/<circuit>/openroad/legalize.tcl`
- `runs/<circuit>/openroad/stage4_legalized.pl`
