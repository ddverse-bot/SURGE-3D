# SURGE-3D

[![smoke](../../actions/workflows/smoke.yml/badge.svg)](../../actions/workflows/smoke.yml)

## 01 · Introduction

**SURGE-3D** is a boundary-uncertainty regulariser for 3D medical image segmentation, with the full experiment code (training,
evaluation, ablations, external tests). A 3D U-Net is trained on **MSD Task03 Liver CT**
and tested on **AMOS CT** and **AMOS MRI**; further studies cover hyperparameter sensitivity, in-domain baselines, SURGE ablations,
3D OCT (AMD / DME) and an FDG-PET/CT external test.

**Core research problem.** Segmentation networks are confident in the wrong places and uncertain in the wrong places: under domain
shift (new scanner, new modality) errors concentrate along predicted boundaries, but the uncertainty on those boundaries is
unstructured, so calibration and error detection degrade. Standard fixes (label smoothing, margin losses, boundary losses) act
voxel by voxel and say nothing about *how* uncertainty should be distributed over the predicted surface.

**Key contribution and motivation.** SURGE regularises the *spatial distribution* of boundary uncertainty. For every neighbourhood
of the predicted surface it compares the share of total boundary uncertainty it contains (uncertainty concentration) with the share
of surface area it covers, and penalises neighbourhoods whose concentration exceeds an empirical envelope that is fitted once from
a baseline model and then frozen. The result is a geometry-aware, data-driven constraint that needs no extra labels, no extra
network and no test-time cost. Datasets and preprocessing are documented in [DATA.md](DATA.md).

## 02 · Overview

### Method at a glance

<p align="center">
 <img width="1998" height="1125" alt="image" src="https://github.com/user-attachments/assets/e69999a4-f669-447d-9a67-dab62e4eee25" />
</p>

*Top: input volume → 3D U-Net → segmentation branch (CE + Dice) and SURGE branch (uncertainty, smoothing, surface sampling, multiscale neighbourhoods, concentration statistics, envelope), trained jointly after a segmentation warm-up. Bottom (b): the geometric motivation, step by step.*

- **3D U-Net.** MONAI `UNet` with channels 16-32-64-128-256, strides 2 (four down-sampling stages), two residual units per level,
  instance normalisation, 1 input channel and 3 output classes (background / liver / tumour; 2 classes for OCT). 4.81 M parameters.
- **Segmentation branch.** Standard Dice + cross-entropy loss against the ground truth.
- **SURGE branch.** Operates only on the network's own predictions: no labels. Surface geometry (which voxels, which neighbours) is
  detached; gradients flow only through the predicted uncertainty values.
- **Joint objective.** For the first epochs only the segmentation loss is used (warm-up); then

$$\mathcal{L} = \mathcal{L}_{\text{Dice+CE}} + \lambda\,\mathcal{L}_{\text{SURGE}},\qquad \lambda = 10 .$$

Naming used in the code: **E1** = baseline trained with Dice + CE only (used solely, inference only, to fit the envelope);
**E2** = the SURGE model trained and evaluated in this repo.

## 03 · Methodology

### Technical formulation (per sample, per foreground class $c$; implemented in `src/surge3d/surge.py`)

1. **Predictive uncertainty estimation.** With $p_c(v)$ the softmax probability of class $c$ at voxel $v$, the normalised binary entropy
   $U_c(v) = -\big(p_c\log p_c + (1-p_c)\log(1-p_c)\big)/\log 2 \in [0,1]$. It is averaged over a cubic *boundary tube* of half-width $w$
   voxels (default 2) to give $\bar U_c$, which makes the signal robust to one-voxel boundary jitter.
2. **Multiscale surface extraction.** The predicted mask $M_c=\{\arg\max p = c\}$; its surface is $M_c \setminus \text{erode}(M_c)$ with a
   3×3×3 structuring element (volume borders are not counted as surface). If the surface has fewer than `min_pts` voxels (64) the class is skipped.
3. **Surface voxel sampling.** If the surface has more than $K$ voxels (default 1024) a uniform random subset of $K$ voxels is used, so
   every sample carries equal surface area.
4. **Physical-space Euclidean neighbourhoods.** Sampled voxel indices are scaled by the voxel spacing (2 mm) and pairwise Euclidean
   distances are computed in mm. For each sample $i$ and each radius $r_s$ (liver 15 / 30 / 60 mm, tumour 5 / 10 / 20 mm) the patch
   $\mathcal N_i^{s}=\{j:\ \|x_i-x_j\|\le r_s\}$.
5. **Surface-area fraction and uncertainty concentration.** For each patch
   $$\alpha_{i,s}=\frac{|\mathcal N_i^{s}|}{K},\qquad q_{i,s}=\frac{\sum_{j\in\mathcal N_i^{s}}\bar U_c(x_j)}{\sum_{j}\bar U_c(x_j)} ,$$
   i.e. the fraction of surface area a patch covers and the fraction of total boundary-uncertainty mass it contains. If uncertainty were spread
   evenly, $q\approx\alpha$.
6. **Empirical concentration envelope.** From the baseline E1, collect $(\alpha,q)$ pairs on training/validation patches and fit, in log-log space,
   the upper quantile (default 0.95) of $q$ in ten bins of $\alpha$ (bins with at least 20 pairs): $b(\alpha)=C_0\,\alpha^{\beta}$, with $C_0\le 1$ and
   $\beta\in[0.05,3]$. One envelope per class; it is **frozen** during E2 training.
7. **SURGE regularisation loss.** A squared hinge on every patch, averaged over patches and scales and summed over classes:

$$\mathcal{L}_{\text{SURGE}}=\frac1B\sum_{b}\ \sum_{c\in\{\text{liver},\text{tumour}\}}\ \frac1S\sum_{s=1}^{S}\ \operatorname{mean}_i\ \big[\operatorname{ReLU}\big(q_{i,s}-C_{0}^{(c)}\alpha_{i,s}^{\beta^{(c)}}\big)\big]^2 .$$

Variants studied in the ablations (`ablations.py`): single / two scales, geodesic instead of Euclidean patches, radius-based envelope,
fixed exponent, hard-max and log-sum-exp aggregation, raw (un-normalised) uncertainty mass, and two controls (plain boundary-entropy
penalty, shuffled envelope).

## 04 · Installation

**Requirements.** Python **3.11**, PyTorch **2.5.1** (CUDA 12.4 build for GPU; CPU works for smoke tests and small evaluations),
MONAI **1.4.0**, `numpy<2`, nibabel, scipy, scikit-learn, pandas, matplotlib, tifffile, imagecodecs, boto3, remotezip, requests, pytest
(see `requirements.txt`; PyTorch comes from the Docker base image).

**Option A: GitHub Codespaces (recommended).** *Code → Codespaces → Create codespace on main* builds `.devcontainer/` from the `Dockerfile`.
Standard Codespaces have no GPU and about 32 GB of disk: use them for smoke tests and for evaluating a few cases on CPU.

```bash
pip install -e . --no-deps          # only if `import surge3d` fails
python -m surge3d.cli smoke         # CPU smoke test on synthetic data, a few minutes
```

**Option B: Docker.**
```bash
docker build -t surge3d .
docker run --rm surge3d                                                         # smoke test
docker run --gpus all --shm-size=8g -v $PWD:/workspace surge3d python -m surge3d.cli train --seed 0
# or: docker compose run --rm surge ...    |    docker compose --profile gpu run --rm surge-gpu ...
```

**Option C: local environment.**
```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu          # or a CUDA build
pip install -r requirements.txt && pip install -e . --no-deps
```

**Environment variables** (keep out of git; use Codespaces secrets): `AMOS_URL` (AMOS22 archive), `OCT_URL` or `OCT_ARTICLE_ID` + `OCT_FILE_ID`,
`PET_BUCKET` (+ optional `PET_REGION`), `SURGE_ROOT` (alternate root for data / cache / results).


## 05 · Configuration

There are no YAML files: defaults live in Python dictionaries and most can be overridden from the command line.

| Group | Setting | Default | Where |
|---|---|---|---|
| **Model** | 3D U-Net, channels 16-32-64-128-256, strides 2×4, 2 residual units, instance norm | 4.81 M params | `model.py` |
| **Data / input** | spacing 2 mm isotropic; CT window [-100, 250] HU → [0, 1]; patch 96³; 2 patches per volume | | `config.py` |
| **Training** | AdamW lr 1e-4, weight decay 1e-5, cosine schedule, batch 1 (×2 patches), 100 epochs, validation every 10 epochs, fp16 autocast on GPU | | `config.py` |
| **SURGE** | λ = 10, warm-up 10 epochs, tube half-width 2 voxels, envelope quantile 0.95 | | `config.py` (`surge`) |
| **Multiscale radii** | liver 15 / 30 / 60 mm; tumour 5 / 10 / 20 mm | | `config.py` |
| **Sampling** | K = 1024 (training), K_eval = 2048 (evaluation), min surface points 64 | | `config.py` |
| **Inference** | sliding window 96³, overlap 0.5, Gaussian weighting | | `model.py` |
| **Random seeds** | seed 0 (`--seed`); split generated with `RandomState(42)`; envelope patch sampling seed 123; evaluation sub-sampling seed 0 | | `train.py`, `data.py`, `envelope.py` |
| **OCT** | 2-class model, spacing in working voxels, radii 6 / 12 / 24 (AMD) and 4 / 8 / 16 (DME), 120 epochs, warm-up 20, min surface points 32 | | `oct_data.py` (`OCT_CFG`) |
| **PET test** | subset n = 30 (seed 0), liver ROI margin 80 mm | | `pet_data.py` (`PET_CFG`) |
| **Baselines** | 50 epochs × 55 iterations; focal γ 3, LS 0.1, SVLS σ 2, MbLS 0.1 / m 10, NACL 0.1, boundary weight 0.05 | | `baselines.py` (`HP`) |

## 06 · Training

All training is resumable: re-run the same command and it continues from `last.pt`.

```bash
python -m surge3d.cli download-msd                 # ~25 GB free disk; MSD Task03 Liver images + labels
python -m surge3d.cli prepare                      # 105/13/13 split + preprocessing cache
python -m surge3d.cli train --seed 0               # E2 (SURGE) training
python -m surge3d.cli train --seed 0 --epochs 100  # explicit epochs
```

- The in-domain comparison methods
  (CE + Dice, Focal, LS, SVLS, MbLS, NACL, boundary) are trained by `baselines-run`.
- **SURGE training (E2).** Dice + CE + λ·L_SURGE with the frozen envelope from `envelope/env_s0.json` (required for `train`).
- **Warm-up schedule.** Epochs 0-9: Dice + CE only; from epoch 10 the SURGE term is added with λ = 10. (Sensitivity and ablation studies branch
  from one shared warm-up checkpoint.)
- **Checkpoint saving.** `checkpoints/E2_s0/best.pt` (model weights at the best validation mean of liver and tumour Dice),
  `last.pt` (model + optimiser + scheduler + log, git-ignored, used for resuming), `log.json` (per-epoch losses and validation Dice),
  `config.json`.
- **Other trainings.**
  ```bash
  python -m surge3d.cli sensitivity                    # 12 SURGE variants from a shared warm-up
  python -m surge3d.cli ablations-run                  # SURGE ablations
  python -m surge3d.cli baselines-run                  # 7 in-domain baselines, 3 seeds
  python -m surge3d.cli oct-train --lams 10            # AMD and DME models
  ```
  
## 07 · Evaluation

```bash
export AMOS_URL='<link to the AMOS22 archive>'                       # not stored in the repo
python -m surge3d.cli download-amos --n-ct 5 --n-mri 5                # subset via HTTP range requests (--full: ~24 GB)
python -m surge3d.cli eval --sets amos_ct amos_mri --max-cases 3 --device cpu --qualitative   # CPU check
python -m surge3d.cli eval --sets amos_ct amos_mri msd_test           # full evaluation (GPU)
```

- **Inference.** Sliding-window inference on the 2 mm grid; the model's liver + tumour prediction is used as the organ mask.
- **Segmentation metrics.** Dice, IoU, HD95, ASD, NSD at 2 mm (liver, tumour and organ on MSD; organ on AMOS).
- **Calibration metrics.** Expected calibration error (15 bins) and Brier score, computed inside a dilated region of interest around the
  prediction and the reference.
- **Uncertainty evaluation.** AUROC and AUPRC of entropy as an error detector (whole ROI and a boundary band), envelope violation rate and
  magnitude under the frozen envelope, and the maximum concentration ρ per scale.
- **Cross-domain evaluation.**
  - **AMOS CT / MRI** (never trained on): AMOS has no tumour label, so `organ` metrics compare liver + tumour prediction with AMOS liver
    (label 6). MRI volumes are percentile-normalised (0.5-99.5 %) because MRI has no HU: a modelling choice that strongly affects MRI numbers.
  - **FDG-PET/CT:** `pet-prepare --n 30` then `pet-eval --export-regions` applies the same frozen model to the CT and the PET of each study.
  - **OCT:** AMD and DME models are trained separately; `oct-eval --cross` tests each on the other disease.
- **Outputs.** `results/per_case_metrics.csv`, `results/summary_mean_std.csv`, `results/qualitative_*.png`; `results/pet/`, `results/oct/`.
- **Notes and limitations.** The baseline losses (Focal, LS, SVLS, MbLS, NACL, boundary) are re-implementations from the papers' descriptions and NACL is a reconstruction: verify against official code before publishing. Sensitivity and ablations use one seed and one split (differences of about 0.5 Dice are within noise). AMOS HD95 can be inflated by false positives on non-liver organs (no connected-component post-processing). OCT patient ids are inferred from file names, so check for patient leakage (see DATA.md). PET results use a liver-ROI crop and CT-derived labels.

## 08 · Repository Structure

```
SURGE-3D/
├── src/surge3d/              source package
│   ├── config.py             defaults (CFG), paths, device
│   ├── data.py               MSD / AMOS loading, split, preprocessing cache, augmentation
│   ├── model.py              3D U-Net, Dice+CE loss, sliding-window inference, checkpoint loading
│   ├── surge.py              SURGE terms and loss (surface, patches, concentration, envelope hinge)
│   ├── envelope.py           envelope fitting from a baseline model
│   ├── train.py              E2 training (resumable)
│   ├── metrics.py, evaluate.py   segmentation / calibration / uncertainty metrics, AMOS and MSD evaluation
│   ├── sensitivity.py        hyperparameter sensitivity study
│   ├── baselines.py          in-domain baseline losses and comparison table
│   ├── ablations.py          SURGE ablations (geodesic patches, envelope and aggregation variants, controls)
│   ├── oct_data.py, oct_exp.py   3D OCT (AMD / DME)
│   ├── pet_data.py, pet_eval.py  FDG-PET/CT external test
│   ├── amos_download.py      AMOS subset / full download
│   ├── smoke.py, oct_smoke.py, pet_smoke.py   CPU smoke tests on synthetic data
│   └── cli.py                command line: python -m surge3d.cli <command>
├── tests/                    pytest suites (synthetic end-to-end test for every pipeline)
├── .devcontainer/            Codespaces definition (builds from the Dockerfile)
├── Dockerfile, docker-compose.yml, Makefile, requirements.txt, pyproject.toml
├── .github/workflows/smoke.yml   CI: pytest on CPU + Docker build and smoke test
├── DATA.md                   datasets, splits, preprocessing, licences
├── checkpoints/E2_s0/        best.pt, log.json (committed); last.pt git-ignored
├── splits/                   split_105_13_13.json (and oct/ splits)
├── envelope/                 env_s0.json (frozen SURGE envelope)
└── results/ sensitivity/ baselines/ ablations/    outputs (CSV, LaTeX, figures; .pt files git-ignored)
```

- **Configuration files.** Defaults are in `config.py`, `oct_data.py` (`OCT_CFG`), `pet_data.py` (`PET_CFG`), `baselines.py` (`HP`) and
  `ablations.py` (`ABL`); `.devcontainer/devcontainer.json` and `docker-compose.yml` define the environments.
- **Scripts and tests.** There are no separate scripts: everything is a `surge3d.cli` command (`make` shortcuts in `Makefile`).
  Run `pytest -q -s` for the complete suite (also run by GitHub Actions).
- **Checkpoints and outputs.** Weights in `checkpoints/`, frozen envelope in `envelope/`, split ids in `splits/`, metrics and figures in
  `results/` and the experiment folders above. Data and caches (`data/`, `cache/`) are never committed.


