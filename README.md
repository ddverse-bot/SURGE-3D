# 3D-SURGE (E2) — train on MSD Task03 Liver (CT), test on AMOS CT and AMOS MRI

Repo version of the Colab notebook *3D SURGE — main experiment*, **E2 only**
(3D U-Net, CE + Dice + 3D-SURGE; no E1 training). Same architecture, preprocessing (2 mm isotropic, HU window
[-100, 250]), 96³ patches, loss, 105 / 13 / 13 patient split and hyper-parameters as the notebook.

[![smoke](../../actions/workflows/smoke.yml/badge.svg)](../../actions/workflows/smoke.yml)

## 1. Your existing files (already included in this zip)

| File in the repo | Where it is on your Drive | Needed for |
|---|---|---|
| `checkpoints/E2_s0/best.pt` | `3D_SURGE/checkpoints/E2_s0/best.pt` | eval, and the checkpoint check in the smoke test |
| `splits/split_105_13_13.json` | `3D_SURGE/splits/split_105_13_13.json` | training / `msd_test` eval (regenerated identically from seed 42 if absent) |
| `envelope/env_s0.json` | `3D_SURGE/envelope/env_s0.json` | training (frozen `C0, β3`) and envelope-violation metrics |

`best.pt` is just the weights (a few tens of MB), so plain git is fine (GitHub blocks files > 100 MB, warns > 50 MB;
use `git lfs track "*.pt"` first if yours is bigger). `last.pt` (optimizer state) is git-ignored — don't upload it.

```bash
git add checkpoints/E2_s0/best.pt splits/split_105_13_13.json envelope/env_s0.json
git commit -m "add trained E2 checkpoint, split, envelope" && git push
```

## 2. See that it runs on GitHub (no GPU, no big downloads)

* **GitHub Actions** (`.github/workflows/smoke.yml`) runs on every push: `pytest` on CPU, and a job that builds the
  Docker image and runs the smoke test inside it. Green check = it works.
* **Codespaces**: *Code → Codespaces → Create codespace on main* (builds from `.devcontainer/` → `Dockerfile`), then

```bash
make smoke        # = python -m surge3d.cli smoke   (a few minutes on CPU)
```

The smoke test generates tiny synthetic NIfTI volumes and runs the real code path: preprocessing cache → augmented patch
sampling → 2 epochs of E2 training (SURGE term active in epoch 2) → AMOS-CT / AMOS-MRI / MSD-test evaluation → CSVs.
If `checkpoints/E2_s0/best.pt` is committed it is also loaded **strictly** into the 3D U-Net and run on a volume,
so a wrong/corrupt checkpoint fails loudly. It uses synthetic data, so it says nothing about accuracy.

> **Codespaces limits.** Standard Codespaces machines have no GPU (GPU machine types exist only for some accounts) and
> 32 GB disk on the small types, so full training (MSD tar ≈ 28 GB, ~60 GB while extracting) belongs on a GPU box.
> The same Docker image runs there (section 4).

## 3. Real evaluation on AMOS (works on CPU for a few cases)

```bash
make download-amos                   # 5 labelled CT + 5 labelled MRI cases via HTTP range requests (not the 24 GB zip)
python -m surge3d.cli eval --sets amos_ct amos_mri --max-cases 3 --qualitative     # CPU: add --device cpu if needed
python -m surge3d.cli eval --sets amos_ct amos_mri msd_test                         # all labelled cases + MSD test (GPU)
```

Outputs in `results/`: `per_case_metrics.csv`, `summary_mean_std.csv`, `qualitative_<set>.png`.
Use `--n-ct/--n-mri` or `download-amos --full` (24 GB) for more cases. If Zenodo asks for access to the record, set
`AMOS_URL` to a URL you have access to. Follow the AMOS data usage terms; data is git-ignored.

**How AMOS is handled (choices to be aware of)**
* Labelled cases = `imagesTr` + `imagesVa`; ids `amos_0001–0506` are CT, `amos_0507+` are MRI. Ground truth = AMOS label **6 (liver)**.
* AMOS has no tumour label, so metrics are on `organ` = model's liver+tumour prediction (`pred > 0`) vs the AMOS liver
  (Dice, IoU, HD95, ASD, NSD@2 mm, ECE/Brier of P(organ), entropy-vs-error AUROC/AUPRC, SURGE envelope violation on the liver class).
* **CT** uses the same HU window as training. **MRI has no HU**, so each volume is scaled by its 0.5–99.5 percentiles to [0, 1]
  (`mri_percentiles` in `config.py`). This is a modelling choice that strongly affects MRI numbers — report it.

## 4. Full run on a GPU machine (Docker)

```bash
docker build -t surge3d .
docker run --gpus all --shm-size=8g -v $PWD:/workspace surge3d python -m surge3d.cli download-msd   # ~60 GB free disk
docker run --gpus all --shm-size=8g -v $PWD:/workspace surge3d python -m surge3d.cli train --seed 0  # 100 epochs, resumable
docker run --gpus all --shm-size=8g -v $PWD:/workspace surge3d python -m surge3d.cli eval --sets amos_ct amos_mri msd_test
```
(or `docker compose --profile gpu run --rm surge-gpu <command>`; inside a GPU Codespace just run the commands directly).
Training resumes from `checkpoints/E2_s0/last.pt` if interrupted; the best-validation weights go to `best.pt`.

## What changed vs. the notebook
* Removed: E1 training, envelope fitting from E1, E1-vs-E2 comparison. The frozen envelope is read from `envelope/env_s0.json`
  (re-fitting it needs an E1 model, which this repo intentionally does not train).
* Added: AMOS22 CT / MRI external evaluation, Docker / devcontainer / CI, synthetic smoke test, CPU fallback (fp16 autocast only on CUDA).
* Unchanged: model, DiceCE loss, SURGE terms (Stage A, detached geometry, Euclidean patches), augmentation, schedule, metrics.

```
src/surge3d/  config.py data.py model.py surge.py train.py metrics.py evaluate.py amos_download.py smoke.py cli.py
tests/        test_surge.py test_smoke.py          .devcontainer/  Dockerfile  docker-compose.yml  Makefile
```
