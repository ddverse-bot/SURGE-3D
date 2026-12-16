# SURGE-3D
### Geometry-Aware Uncertainty Regularization for 3D Medical Image Segmentation

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c)](https://pytorch.org/)
[![MONAI](https://img.shields.io/badge/MONAI-Medical%20Imaging-blueviolet)](https://monai.io/)

## Overview

**SURGE-3D** is a geometry-aware uncertainty regularization framework for volumetric medical image segmentation. It investigates the spatial concentration of predictive uncertainty along anatomical surfaces and introduces a multiscale geometric constraint to characterize and regularize this behaviour.

Unlike approaches that consider uncertainty only at individual voxels, SURGE examines how uncertainty is distributed across local surface neighbourhoods at multiple physical scales.

The framework combines conventional segmentation supervision with a surface-aware uncertainty regularizer, with the objective of studying segmentation reliability and generalization across datasets and imaging modalities.

## Key Contributions

- **Surface-aware uncertainty characterization:** investigates the spatial distribution of predictive uncertainty around anatomical boundaries.
- **Multiscale geometric modelling:** analyzes uncertainty concentration across physical-space surface neighbourhoods.
- **Empirical concentration regularization:** introduces a data-derived concentration envelope to identify excessive localization of uncertainty.
- **Joint optimization:** integrates geometric uncertainty regularization with conventional segmentation objectives.
- **Extensive experimental evaluation:** includes component ablations, hyperparameter sensitivity, in-domain baselines, and cross-dataset and cross-modality experiments.

## Method Overview

SURGE-3D consists of a segmentation network and a geometric uncertainty regularization branch.

The segmentation network produces voxel-wise predictions. The SURGE branch analyzes predictive uncertainty around the predicted anatomical surfaces and evaluates its concentration across multiple neighbourhood scales.

Training uses an initial segmentation warm-up followed by joint optimization with the SURGE regularizer.

<details>
<summary><strong>Method illustration</strong></summary>

![SURGE-3D methodology](https://github.com/user-attachments/assets/8c75d6de-5bcd-45e0-abbb-d69863dd1457)

</details>

For mathematical definitions, derivations, and implementation foundations, see [`mathematical_foundations/`](mathematical_foundations/).
<img width="3426" height="2944" alt="mermaid-diagram" src="https://github.com/user-attachments/assets/322fef9f-38d4-4d65-abc5-865031ef858e" />

## Experimental Scope

SURGE-3D includes multiple experimental settings:

| Experiment | Research objective |
|---|---|
| Main 3D segmentation | Evaluate SURGE on MSD Task03 Liver |
| External evaluation | Assess transfer to AMOS CT and MRI |
| Hyperparameter sensitivity | Study the effect of regularization and geometric parameters |
| SURGE ablations | Investigate the contribution of individual framework components |
| In-domain baselines | Compare against alternative segmentation loss functions |
| 3D OCT | Evaluate AMD and DME lesion segmentation |
| FDG-PET/CT | Explore cross-modality transfer |
| ISLES-2022 | Evaluate binary stroke-lesion segmentation using DWI and ADC |

The ISLES-2022 experiments form a separate experimental setting, with their own data preparation, model configuration, ablations, hyperparameter sensitivity studies, and baseline comparisons.

## Datasets

Dataset descriptions, acquisition details, preprocessing, split definitions, and licensing information are maintained separately in [`DATA.md`](DATA.md).

## Installation

### Requirements

- Python 3.10+
- PyTorch
- MONAI
- CUDA-compatible GPU recommended for full training
- Dependencies listed in `requirements.txt`

```bash
git clone https://github.com/ddverse-bot/SURGE-3D.git
cd SURGE-3D

python -m venv .venv
```

Activate the environment:

```bash
# Linux / macOS
source .venv/bin/activate
```

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Install a PyTorch build compatible with your CUDA environment using the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Quick Start

Run the synthetic CPU smoke test:

```bash
python -m surge3d.cli smoke
```

Run the test suite:

```bash
python -m pytest -q -s
```

Download and prepare MSD Task03 Liver:

```bash
python -m surge3d.cli download-msd
python -m surge3d.cli prepare
```

Train the main SURGE model:

```bash
python -m surge3d.cli train --seed 0
```

Training supports checkpoint-based resumption.

## Experiments and Reproduction

### Main training and evaluation

```bash
python -m surge3d.cli train --seed 0

python -m surge3d.cli eval \
  --sets amos_ct amos_mri msd_test
```

### In-domain baselines

```bash
python -m surge3d.cli baselines-run
python -m surge3d.cli baselines-table
```

Implemented comparison methods include CE + Dice, Focal, LS, SVLS, MbLS, NACL, and boundary loss.

### SURGE ablations

```bash
python -m surge3d.cli ablations-run
python -m surge3d.cli ablations-table
```

### Hyperparameter sensitivity

```bash
python -m surge3d.cli sensitivity
```

Rebuild the sensitivity tables from saved results:

```bash
python -m surge3d.cli sensitivity --table-only
```

### 3D OCT experiments

```bash
python -m surge3d.cli oct-download
python -m surge3d.cli oct-prepare
python -m surge3d.cli oct-train --lams 10
python -m surge3d.cli oct-eval --lams 10
```

### FDG-PET/CT experiments

```bash
python -m surge3d.cli pet-prepare --n 30
python -m surge3d.cli pet-eval --export-regions
```

### ISLES-2022 experiments

The repository also contains dedicated scripts for the ISLES-2022 experimental pipeline. These experiments use DWI and ADC inputs for binary stroke-lesion segmentation and are maintained separately from the MSD Liver configuration.

Refer to the relevant scripts and experiment documentation for their exact commands and settings.

## Evaluation

The project supports evaluation across several complementary dimensions:

- **Segmentation:** Dice, IoU, HD95, ASD, and NSD.
- **Calibration:** Expected Calibration Error and Brier score.
- **Uncertainty-based error detection:** AUROC and AUPRC.
- **Geometric uncertainty:** concentration-envelope violation statistics and multiscale concentration measurements.
- **Cross-domain evaluation:** performance across CT, MRI, OCT, and PET settings where supported.

## Repository Structure

```text
SURGE-3D/
├── .github/                   # CI workflows
├── .devcontainer/             # Development container
├── mathematical_foundations/  # Mathematical derivations and foundations
├── src/
│   └── surge3d/
│       ├── config.py          # Configuration and paths
│       ├── data.py            # Data loading and preprocessing
│       ├── model.py           # 3D segmentation network
│       ├── surge.py           # SURGE regularization
│       ├── envelope.py        # Concentration-envelope fitting
│       ├── train.py           # Main training pipeline
│       ├── evaluate.py        # Evaluation pipeline
│       ├── metrics.py         # Evaluation metrics
│       ├── sensitivity.py     # Hyperparameter sensitivity
│       ├── ablations.py       # Ablation experiments
│       ├── baselines.py       # Baseline comparisons
│       ├── oct_exp.py         # OCT experiments
│       ├── pet_eval.py        # PET evaluation
│       └── cli.py             # Command-line interface
├── scripts/                   # Additional experiment scripts
├── tests/                     # Automated tests
├── splits/                    # Dataset split definitions
├── envelope/                  # Frozen concentration envelopes
├── checkpoints/               # Model checkpoints
├── results/                   # Evaluation outputs
├── DATA.md                    # Dataset documentation
├── requirements.txt
├── pyproject.toml
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── README.md
```

## Reproducibility

- Dataset splits and experiment configurations are maintained separately.
- Random seeds are configurable.
- Training checkpoints support resumption.
- Sensitivity and ablation tables can be regenerated from saved experiment outputs.
- Large datasets, caches, and experiment checkpoints should be stored outside version control.

Experimental limitations and dataset-specific considerations are documented in the accompanying project files.

## Citation

If you use this work, please cite the associated publication or preprint once its bibliographic details are available.

```bibtex
@article{surge3d,
  title   = {SURGE-3D: Geometry-Aware Uncertainty Regularization for 3D Medical Image Segmentation},
  author  = {Author(s)},
  journal = {Publication venue},
  year    = {Year}
}
```

## Acknowledgements

This project builds on open-source tools including [PyTorch](https://pytorch.org/) and [MONAI](https://monai.io/).

For dataset references and acknowledgements, see [`DATA.md`](DATA.md).

---

**Repository:** https://github.com/ddverse-bot/SURGE-3D
