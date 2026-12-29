# EnvMolSpec

[![IJCAI-ECAI 2026](https://img.shields.io/badge/IJCAI--ECAI-2026-blue.svg)](https://github.com/ironlossli/EnvMolSpec)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/ironlossli/EnvMolSpec/actions/workflows/ci.yml/badge.svg)](https://github.com/ironlossli/EnvMolSpec/actions/workflows/ci.yml)

Official implementation of **Environment-Aware Multiscale Geometric Interaction for Equivariant Molecular Spectral Prediction** (IJCAI-ECAI 2026).

Haoran Li, Weiran Cui, Minghui Li — *University of Chinese Academy of Sciences*

## Method

EnvMolSpec predicts peak absorption ($\lambda_{\text{abs}}$) and emission ($\lambda_{\text{em}}$) wavelengths in solution using two backbone-agnostic modules compatible with **EGNN, PaiNN, SchNet, LEFTNet, Equiformer V1, and Equiformer V2**:

- **MGIL (Multiscale Geometric Interaction Layer)**: adds $O(|E|)$ SE(3)-invariant radial basis features, directional moment invariants, centroid-referenced global anchors, and a virtual node.
- **SFM (Solvent Field Modulator)**: encodes solvent SMILES via a 2D MPNN and injects per-atom solvent context into solute representations through cross-attention and FiLM gating.

Details are documented in [docs/method_overview.md](docs/method_overview.md).

## Installation

Requires Python 3.10+ and PyTorch 2.0+.

```bash
conda create -n envmolspec python=3.10 -y
conda activate envmolspec

# Install PyTorch (match your CUDA version) and PyG
pip install torch torchvision torchaudio
pip install torch_geometric torch_scatter

# Install package and dependencies
pip install -r requirements.txt
pip install -e .

# Optional: required only for Equiformer V1 / V2 backbones
pip install -e ".[equiformer]"
```

## Usage

### 1. Data Preparation

Place the raw CSV (`SMILES`, `Solvent`, `Absorption_max_nm`, `Emission_max_nm`, optional `NUM`/`xyz_file`) and 3D `.xyz` files according to `configs/data.yaml`, then run:

```bash
python src/spectra/data/build_dataset.py --config configs/data.yaml
```

### 2. Training & Evaluation

```bash
# Absorption / Emission with EGNN + MGIL + SFM (configs/model/benchmark_vegnn.yaml)
bash scripts/train_absorption.sh
bash scripts/train_emission.sh

# Custom backbone, target, or seed
TARGET=abs MODEL_CFG=configs/model/ehc_painn.yaml SEED=42 bash scripts/train.sh

# Evaluate a trained run or checkpoint
bash scripts/evaluate.sh --run_dir checkpoints/train/<run_dir> --device auto
```

### 3. Inference & Screening

```bash
python scripts/run_prediction.py \
    --checkpoint checkpoints/train/<run_dir>/best.pt \
    --input examples/input.csv \
    --output predictions.csv \
    --target abs

# Or via installed CLI (single / batch / ensemble)
envmolspec predict --checkpoint <best.pt> --xyz examples/xyz_files/benzene.xyz --solvent "C1CCOC1" --target abs
```

See [examples/README.md](examples/README.md) and [src/spectra/visualization/README.md](src/spectra/visualization/README.md) for inference examples and interpretability scripts.

## Reproducing Paper Tables

Full multi-seed commands and hyperparameters are listed in [docs/reproduce_results.md](docs/reproduce_results.md):

```bash
TARGET=abs SEEDS=41,42,43 bash tools/run_all_paper_ablations.sh
python tools/summarize_ablation.py --root checkpoints/
```

## Citation

```bibtex
@inproceedings{li2026envmolspec,
  title     = {Environment-Aware Multiscale Geometric Interaction for Equivariant Molecular Spectral Prediction},
  author    = {Li, Haoran and Cui, Weiran and Li, Minghui},
  booktitle = {Proceedings of the International Joint Conference on Artificial Intelligence (IJCAI-ECAI)},
  year      = {2026}
}
```

## License

MIT License (see [LICENSE](LICENSE)). Third-party code in `src/spectra/models/backbones/equiformer_v2/` (CC-BY-NC) and `src/spectra/models/schnetpack/` (MIT) retains its original license.
