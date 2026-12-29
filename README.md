<div align="center">

# EnvMolSpec

**Environment-Aware Multiscale Geometric Interaction for Equivariant Molecular Spectral Prediction**

[![Conference](https://img.shields.io/badge/IJCAI--ECAI-2026-1f6feb.svg)](https://github.com/ironlossli/EnvMolSpec)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2da44e.svg)](LICENSE)
[![CI](https://github.com/ironlossli/EnvMolSpec/actions/workflows/ci.yml/badge.svg)](https://github.com/ironlossli/EnvMolSpec/actions/workflows/ci.yml)

*Official implementation of the **IJCAI-ECAI 2026** paper by Haoran Li, Weiran Cui, and Minghui Li (University of Chinese Academy of Sciences).*

[Overview](#overview) • [Architecture](#architecture) • [Installation](#installation) • [Quick Start](#quick-start) • [Reproducing Paper Tables](#reproducing-paper-tables) • [Visualization](#visualization--interpretability) • [Citation](#citation)

</div>

---

## Overview

Accurate prediction of peak **absorption ($\lambda_{\text{abs}}$)** and **emission ($\lambda_{\text{em}}$)** wavelengths of organic fluorophores in solution requires capturing both **long-range 3D molecular geometry** and **site-specific solute–solvent interactions** (solvatochromism).

**EnvMolSpec** introduces a **backbone-agnostic, SE(3)-equivariant conditioning framework** combining two lightweight plug-in modules:

- **MGIL (Multiscale Geometric Interaction Layer)** — enriches message passing with $O(|E|)$, strictly SE(3)-invariant multiscale geometric descriptors:
  - **Centroid-Referenced Global Anchors**: encodes each atom's radial scale and edge alignment relative to the molecular centroid, breaking local geometric ambiguity.
  - **Moment Invariants**: captures local neighborhood anisotropy via permutation-agnostic directional moments without $O(N^3)$ angle/dihedral enumeration.
  - **Virtual Node**: provides $O(N)$ global message exchange across delocalized $\pi$-conjugated chromophores.
  - **Soft-Cutoff Radial Basis Functions (RBF)**: smooth distance embeddings in exponential space.
- **SFM (Solvent Field Modulator)** — replaces coarse late-concatenation with atom-level environment conditioning:
  - **2D Solvent MPNN**: encodes arbitrary solvent SMILES into both graph-level ($z_s$) and per-atom ($h_{\text{solv}}$) chemical embeddings.
  - **Site-Selective Cross-Attention**: each solute atom queries solvent atoms to obtain a localized microenvironment context $z_{s,i}$.
  - **Equivariance-Preserving FiLM & Vector Gating**: applies affine modulation $(\gamma_i, \beta_i)$ to scalar channels and multiplicative scalar gating to vector channels.

For mathematical formulations and design details, see [docs/method_overview.md](docs/method_overview.md).

---

## Architecture

```mermaid
flowchart LR
    A["Solute 3D Geometry (XYZ)"] --> B["MGIL Edge & Global Cache<br/>RBF · Moments · Global Anchors · Virtual Node"]
    C["Solvent Graph (SMILES)"] --> D["2D Solvent MPNN<br/>Graph z_s & Atom Embeddings"]
    B --> E["Equivariant 3D Backbone<br/>EGNN / PaiNN / SchNet / LEFTNet / Equiformer V1 & V2"]
    D --> F["SFM Cross-Attention<br/>Solute Q × Solvent K,V"]
    E <-->|"Per-Atom FiLM Modulation"| F
    E --> G["Readout & Prediction Head<br/>λ_abs / λ_em (nm)"]
```

### Supported Backbones & Configurations

All six equivariant/invariant 3D GNN backbones share a unified `ConditionContext` and adapter interface:

| Backbone | Symmetry | Default Config | Cutoff (Å) |
| :--- | :--- | :--- | :---: |
| **EGNN + MGIL + SFM** | E(3) | `configs/model/ehc_egnn_cross_attn.yaml` | 5.0 |
| **PaiNN + MGIL + SFM** | SE(3) | `configs/model/ehc_painn.yaml` | 5.0 |
| **SchNet + MGIL + SFM** | E(3)-invariant | `configs/model/ehc_schnet.yaml` | 5.0 |
| **LEFTNet + MGIL + SFM** | SE(3) | `configs/model/ehc_leftnet.yaml` | 5.0 |
| **Equiformer V1 + MGIL + SFM** | SE(3) | `configs/model/ehc_equiformer.yaml` | 5.0 |
| **Equiformer V2 + MGIL + SFM** | SO(3) / SE(3) | `configs/model/ehc_equiformer_v2.yaml` | 5.0 |

---

## Installation

**Requirements:** Python 3.10+, PyTorch 2.0+, CUDA 11.8+ (optional for GPU training).

```bash
# 1. Clone repository
git clone https://github.com/ironlossli/EnvMolSpec.git
cd EnvMolSpec

# 2. Create conda environment
conda create -n envmolspec python=3.10 -y
conda activate envmolspec

# 3. Install PyTorch (match your CUDA version) and PyTorch Geometric
pip install torch torchvision torchaudio
pip install torch_geometric torch_scatter

# 4. Install dependencies and package in editable mode
pip install -r requirements.txt
pip install -e .

# Optional: Equiformer V1 / V2 support
pip install -e ".[equiformer]"
```

Verify your installation without needing a GPU or dataset:

```bash
pytest -v tests/test_repo_integrity.py
```

---

## Quick Start

### 1. Data Preparation

Prepare a CSV with columns `SMILES`, `Solvent`, `NUM` (optional), `Absorption_max_nm`, `Emission_max_nm` and a directory of 3D solute `.xyz` files, update paths in `configs/data.yaml`, and generate the processed Parquet splits:

```bash
python src/spectra/data/build_dataset.py --config configs/data.yaml
```

### 2. Training

```bash
# Train EGNN + MGIL + SFM on Absorption (lambda_abs)
bash scripts/train_absorption.sh

# Train EGNN + MGIL + SFM on Emission (lambda_em)
bash scripts/train_emission.sh

# Train any backbone with custom target, seed, epochs, or overrides
TARGET=abs MODEL_CFG=configs/model/ehc_painn.yaml SEED=42 EPOCHS=200 bash scripts/train.sh
```

### 3. Evaluation

```bash
# Evaluate a training run directory (automatically locates best.pt and saved configs)
bash scripts/evaluate.sh --run_dir checkpoints/train/<run_dir> --device auto

# Or pass a checkpoint file directly
bash scripts/evaluate.sh --checkpoint checkpoints/train/<run_dir>/best.pt
```

### 4. Inference & Virtual Screening

Single-molecule, batch CSV, and multi-checkpoint ensemble predictions are supported through `scripts/run_prediction.py` and the installed `envmolspec` CLI (see [examples/README.md](examples/README.md)):

```bash
# Batch prediction on the included toy example
python scripts/run_prediction.py \
    --checkpoint checkpoints/train/<run_dir>/best.pt \
    --input examples/input.csv \
    --output predictions.csv \
    --target abs \
    --device cpu

# CLI: single molecule, batch CSV, or ensemble with uncertainty (mean ± std)
envmolspec predict --checkpoint <best.pt> --xyz examples/xyz_files/benzene.xyz --solvent "C1CCOC1" --target abs
envmolspec ensemble --checkpoints fold1.pt fold2.pt fold3.pt --input examples/input.csv --output ensemble.csv

# End-to-end virtual screening pipeline
python scripts/run_screening.py --config configs/screening.yaml
```

---

## Reproducing Paper Tables

Full multi-seed experimental commands and hyperparameters are documented in [docs/reproduce_results.md](docs/reproduce_results.md).

| Paper Table | Description | Command |
| :--- | :--- | :--- |
| **Table 1** | 6 backbones (Full vs. Off) on Abs & EM | `TARGET=abs SEEDS=41,42,43 bash tools/run_main_full_off.sh` |
| **Table 2 & 3** | MGIL component ablations (Anchors / Moments / Virtual Node) | `TARGET=abs SEEDS=41,42,43 bash tools/run_egnn_component_table2.sh` |
| **Table 4** | Solvent conditioning comparison (Concat / FiLM / Cross-Attn) | `TARGET=abs SEEDS=41,42,43 bash tools/run_conditioning_ablations.sh` |
| **All Suites** | Run complete paper ablation matrix | `TARGET=abs SEEDS=41,42,43 bash tools/run_all_paper_ablations.sh` |

Aggregate metrics across checkpoints:

```bash
python tools/summarize_ablation.py --root checkpoints/
```

---

## Visualization & Interpretability

The `src/spectra/visualization/` toolkit provides diagnostic and interpretability utilities (see [src/spectra/visualization/README.md](src/spectra/visualization/README.md)):

- `vis_attention_3d.py` — exports 3D atomic saliency maps as `.pdb` B-factors for PyMOL inspection.
- `vis_solvent_attention_2d.py` — highlights solvent atom saliency on 2D RDKit depictions.
- `vis_cross_attention_heatmap.py` — visualizes solute-atom × solvent-atom cross-attention matrices.
- `vis_e3_invariance.py` — verifies rotational invariance across 3D SO(3) sweeps.
- `vis_latent_space.py` & `vis_uncertainty.py` — t-SNE embedding visualization and ensemble parity/uncertainty plots.

---

## Repository Structure

```text
EnvMolSpec/
├── .github/workflows/       # Automated repository integrity CI
├── configs/                 # Data, training, screening, and 12 backbone/ablation YAML configs
├── docs/                    # Method overview and paper reproduction guide
├── examples/                # Toy CSV input and XYZ geometry for quick verification
├── scripts/                 # Unified train, evaluate, prediction, and screening entrypoints
├── src/
│   ├── predictor/           # High-level inference API (SpectraPredictor, EnsemblePredictor, CLI)
│   └── spectra/
│       ├── data/            # Dataset builder and train/val/test splitting
│       ├── engine/          # Training loop, evaluation, featurization, and datamodule
│       ├── models/          # MGIL, SFM, EHCModel, adapters, and 6 equivariant backbones
│       └── visualization/   # 3D/2D saliency, cross-attention, t-SNE, E(3) invariance tools
├── tests/                   # Integrity tests and symmetry/switch verification suites
├── tools/                   # Multi-seed ablation suites and result summarization utilities
└── pyproject.toml           # Editable package definition and CLI registration
```

---

## Citation

If you find **EnvMolSpec** useful in your research, please cite our IJCAI-ECAI 2026 paper:

```bibtex
@inproceedings{li2026envmolspec,
  title     = {Environment-Aware Multiscale Geometric Interaction for Equivariant Molecular Spectral Prediction},
  author    = {Li, Haoran and Cui, Weiran and Li, Minghui},
  booktitle = {Proceedings of the International Joint Conference on Artificial Intelligence (IJCAI-ECAI)},
  year      = {2026}
}
```

## License & Acknowledgments

This project is released under the **MIT License** — see [LICENSE](LICENSE) for details.

Third-party code notices:
- `src/spectra/models/backbones/equiformer_v2/` adapts components from Meta FAIR's [EquiformerV2](https://github.com/atomicarchitects/equiformer_v2) (CC-BY-NC).
- `src/spectra/models/schnetpack/` includes minimal vendored utilities from [SchNetPack](https://github.com/atomistic-machine-learning/schnetpack) (MIT).

## Contact

For questions, bug reports, or collaboration inquiries, please open a [GitHub Issue](https://github.com/ironlossli/EnvMolSpec/issues).
