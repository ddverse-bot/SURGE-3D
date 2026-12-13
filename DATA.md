

## 1. Overview

| Dataset | Modality | Role in this repo | Volumes used | Labels used | Used by |
|---|---|---|---|---|---|
| **MSD Task03 Liver** | CT | **Training**, validation, internal test | 131 labelled (105 / 13 / 13) | 0 background, 1 liver, 2 tumour | main SURGE-3D, sensitivity, baselines, ablations |
| **AMOS22** | CT and MRI | **External test only** (never trained on) | labelled CT and MRI cases (all, or a subset) | liver only (AMOS label 6) | `eval` (AMOS CT / AMOS MRI) |
| **3D OCT** (AMD, DME) | OCT | Separate AMD and DME models: train / val / internal test | 62 AMD, 42 DME labelled volumes (published counts) | binary lesion: PED (AMD), IRF (DME) | `oct-*` commands |
| **ENHANCE.PET 1.6k** | PET/CT | **Testing only** with the already trained liver E2 | random subset (default 30 studies) | liver (CT-derived organ label) | `pet-*` commands |

Which experiment uses which data:

- **Main experiment :** train on MSD Task03 Liver, test on AMOS CT, AMOS MRI (and the 13 internal MSD test volumes).
- **Hyperparameter sensitivity, baselines, ablations:** MSD Task03 Liver only, same split, evaluated on the 13 held-out test volumes.
- **OCT:** AMD and DME are trained and tested separately; cross-disease transfer is evaluated for AMD→DME and DME→AMD.
- **FDG-PET:** the SURGE-3D model trained on MSD liver CT is applied as is, no fine-tuning, to the CT and PET of ENHANCE.PET studies.

---

## 2. MSD Task03 Liver (training data)

- **What:** the liver task of the Medical Segmentation Decathlon: portal-venous-phase abdominal CT with liver and liver-tumour
  masks. Only the **131 labelled training cases** (`imagesTr` / `labelsTr`) are used; the unlabelled MSD test cases are not used.
- **Labels:** `0` background, `1` liver, `2` tumour (tumours lie inside the liver; "organ" = liver + tumour = label > 0).
- **Obtain:** `python -m surge3d.cli download-msd` streams the archive and extracts only `imagesTr`, `labelsTr` and
  `dataset.json` (needs roughly 25 GB of free disk; no tar file is kept). The result is `data/Task03_Liver/`.
- **Split (105 / 13 / 13):** one CT per case, so the split is per volume. Committed in `splits/split_105_13_13.json`
  (`{"train": [...], "val": [...], "test": [...]}`, ids like `liver_0`). If the file is missing the code regenerates the
  same split from `dataset.json` order with `np.random.RandomState(42).permutation` and writes it. The test set is **never**
  used for training, model selection or envelope fitting.
- **Preprocessing** (`data.py`, cached once as half-precision images / uint8 labels in `cache/sp2.0/msd/`):
  reorient to **RAS**; resample to **2 mm isotropic** (trilinear image, nearest label); clip HU to **[-100, 250]** and scale to **[0, 1]**.
- **Training patches:** 96³, label-class-balanced crops (background : liver : tumour = 1 : 1 : 2), 2 patches per volume, random flips,
  small affine, intensity scale/shift and Gaussian noise (`data.py::make_train_tf`).
- **Inference:** sliding window 96³, overlap 0.5, Gaussian weighting, on the same 2 mm grid.
- **Source and licence:** Antonelli et al., *The Medical Segmentation Decathlon*, Nature Communications 2022
  (data originate from the LiTS / IRCAD liver collection). Licence stated by the MSD project: CC BY-SA 4.0 (**verify** on the MSD site).

### Frozen files committed with this repo

| File | What it is |
|---|---|
| `splits/split_105_13_13.json` | the exact patient/volume ids of the 105 / 13 / 13 split |
| `envelope/env_s0.json` | frozen SURGE envelope `{"1": [C0, beta3], "2": [C0, beta3]}` (liver, tumour), fitted from the  baseline on training/validation volumes |
| `checkpoints/E2_s0/best.pt` | trained E2 weights (MSD liver, 3D U-Net, 4.81 M parameters) |
| `checkpoints/E2_s0/log.json` | training/validation log of that run |

---

## 3. AMOS22 (external test: CT and MRI)

- **What:** the AMOS22 abdominal multi-organ benchmark (15 organs), with both CT and MRI scans. Used here **only for testing**.
  Reference: Ji et al., *AMOS: A Large-Scale Abdominal Multi-Organ Benchmark for Versatile Medical Image Segmentation*,
  NeurIPS 2022 Datasets and Benchmarks (arXiv 2206.08023). Licence and usage agreement: see the Zenodo record (**verify**).
- **Labelled cases used:** every case that has both an image and a label in `imagesTr`/`labelsTr` or `imagesVa`/`labelsVa`
  (300 CT and 60 MRI in the public release; the unlabelled `imagesTs` are ignored).
- **CT vs MRI:** by file id: `amos_0001`–`amos_0506` are CT, `amos_0507` and above are MRI (`config.py::AMOS_FIRST_MRI_ID`).
- **Ground truth:** AMOS label **6 (liver)** → binary liver mask. AMOS has **no tumour label**, so the model's liver + tumour
  prediction (`pred > 0`) is compared with the AMOS liver, and results are reported as `organ` metrics.
- **Obtain:** set `AMOS_URL` to your download link for the archive (the link is not stored in the repo), then
  `python -m surge3d.cli download-amos --n-ct 5 --n-mri 5` fetches a few labelled cases by HTTP range requests
  (the full archive is about 24 GB; `--full` downloads all of it). Files land in `data/amos22/`.
- **Preprocessing:** RAS, 2 mm isotropic, same cache format in `cache/sp2.0/amos_ct/` and `cache/sp2.0/amos_mri/`.
  - **CT:** the same HU window as training, [-100, 250] → [0, 1].
  - **MRI:** no HU, so each volume is scaled by its **0.5–99.5 percentiles to [0, 1]** (`mri_percentiles` in `config.py`).
    This is a modelling choice that strongly affects MRI results; report it.
- **Caveat:** AMOS scans cover the whole abdomen, MSD liver CTs are liver-focused, so false positives on other organs
  can inflate surface distances (HD95). Largest-connected-component post-processing is not applied.

---

## 4. 3D OCT: AMD and DME

- **What:** labelled 3D retinal OCT volumes from a public figshare dataset: **AMD** with pigment-epithelial detachment (PED)
  masks and **DME** with intraretinal fluid (IRF) masks. Published counts used as sanity checks in the code:
  AMD 62 volumes / 36 patients, DME 42 volumes / 33 patients. The unlabelled volumes in the archive are never used.
  Cite the dataset paper listed on the figshare record (**verify** the exact reference and licence there).
- **Obtain:** set `OCT_URL` (direct link to the archive) or `OCT_ARTICLE_ID` + `OCT_FILE_ID` (figshare ids), then
  `python -m surge3d.cli oct-download`. The archive goes to `data/oct/oct_dataset.zip` (a zip, an extracted folder, or a 7z/rar
  archive are all handled). Labelled pairs are found by folder layout: `<DISEASE>*/input/<stem>.tif(f)` with the mask in
  `<DISEASE>*/label/<stem>_mask.tif(f)`.
- **Binary label:** any non-zero mask voxel is lesion.
- **Preprocessing** (`oct_data.py`, cache in `cache/oct/`, uint8): robust intensity scaling (0.5–99.5 percentiles of a sub-sampled
  volume) → average-pool the image and max-pool the mask by a factor **2** (512³ → 256³; max-pool so small lesions survive).
  Working voxel units are used (one working voxel = 1 unit; distances are reported in that unit until the physical voxel size is
  set with `--vox X Y Z --unit mm`).
- **Patient-level split 70 : 15 : 15** (per disease, seed 42, `splits/oct/<DISEASE>_70_15_15_patient.json`): patients are never split
  across partitions. A randomised search matches the volume targets (AMD 43 / 9 / 10, DME 29 / 6 / 7) and balances mean log lesion
  burden across partitions.
- **Patient ids** are inferred from the first `case_digits` digits of the file stem (`OCT_CFG["case_digits"]`, default **2**, as in the
  original notebook).
  - **Warning:** with 2 digits the notebook found 43 AMD and 37 DME patient groups, not the published 36 and 33. If a patient's real id
    is shorter than the inferred one, volumes of one patient could land in different partitions (possible leakage that would inflate test
    scores). Check the id scheme against the dataset paper; if needed change `case_digits` and re-create the splits.
- **Training patches:** 96³, positive/negative crops (2 : 1), flips along lateral axes only, rotation about the depth axis only (no flips
  along depth), intensity and noise augmentation.

---

## 5. ENHANCE.PET 1.6k (FDG-PET/CT, testing only)

- **What:** paired whole-body FDG-PET/CT studies with CT-derived multi-organ labels (anonymous public AWS bucket). Used to test the liver
  model trained on MSD CT **without any training, fitting or fine-tuning**.
- **Obtain:** set `PET_BUCKET` (bucket name; not stored in the repo) and optionally `PET_REGION` (default `us-west-2`), then
  `python -m surge3d.cli pet-prepare --n 30`. Each study is downloaded, preprocessed, cached and the raw files deleted.
  Layout used: `PT*/<id>.nii.gz`, `CT*/<id>.nii.gz`, `Organs/<id>.nii.gz`, and `labels.json` for the liver id (default 8).
- **Subset:** a random subset of complete PT + CT + Organs triplets, `n = 30`, seed 0 (`PET_CFG`); `--n 0` uses all.
- **Preprocessing** (`pet_data.py`, cache in `cache/pet/`):
  - CT: RAS, 2 mm isotropic, HU window [-100, 250] → [0, 1] (identical to the MSD model's input).
  - PET and the organ label are **resampled onto the CT grid in physical space**, so PET/CT misregistration is preserved.
  - Crop to the reference-liver bounding box plus **80 mm** margin (`--margin-mm`, `--no-crop` for full body). False positives outside
    the crop are therefore not penalised.
  - PET for the model: percentile-scaled (0.5–99.5 of voxels > 0) to [0, 1]; the raw PET values are kept separately for uptake statistics.
  - Studies with fewer than 1000 reference-liver voxels are skipped.
- **Evaluation arms** (same frozen model): CT arm and PET arm (zero-shot). Reference = CT-derived liver label. Liver volume and uptake
  (mean, median, SD, P90 inside the mask eroded by 2 voxels) are computed on the PET grid in the dataset's stored units.
- **Licence:** per contributing source site; the AutoPET part is CC BY-NC 4.0 (**verify** for the subset you use).

---

## 6. Synthetic data (smoke tests and CI only)

`python -m surge3d.cli smoke | oct-smoke | pet-smoke | baselines-smoke | ablations-smoke` and `pytest` generate small synthetic
volumes in a temporary folder (ellipsoid "organs" and "lesions" with noise; NIfTI for CT/MRI/PET, TIFF-in-zip for OCT) to verify that the
code runs end to end on CPU, including GitHub Actions. They contain no patient data, are deleted afterwards, and their metric values mean nothing.

---
<!-- Append to DATA.md -->

## 7. ISLES-2022 (ischemic stroke lesion segmentation)

| | ISLES-2022 (train, in-domain test) |
| --- | --- | --- |
| Source | Zenodo record 7960856 (`ISLES-2022.zip`, 1.7 GB, md5 `302ee280373cdd5c190ab763d72a7a50`) 
| Cases | 250 MRI cases (multi-centre), DWI, ADC, expert lesion mask on the DWI grid | 149 public training cases; baseline CT / CTP plus **follow-up MRI (ses-02, 2-9 days after treatment): DWI + ADC + lesion mask** |
| Used here | DWI, ADC, mask | follow-up DWI, ADC and mask |
| Space | native (DWI grid for the mask) | follow-up MRI skull-stripped and registered to NCCT space (`space-ncct` files preferred) |
| Licence | CC BY 4.0 | CC BY-NC-SA (non-commercial) |
| Download | `python -m surge3d.cli isles-download` | by hand; extract anywhere below `data/isles24` (files are found by name) |

**Preprocessing** (`isles_data.preprocess_case`, identical for both datasets): load, reorient to RAS, resample the DWI to the working isotropic
spacing (median in-plane DWI voxel of ISLES-2022 rounded to 0.5 mm, clipped to 1.0-2.0 mm; the same spacing is used for ISLES'24), resample
ADC / mask onto the DWI grid (linear / nearest), crop to the brain bounding box (+4 voxels), z-score each channel inside the brain mask
(non-zero voxels), clip to [-5, 5], background 0.

**Split.** ISLES-2022: subject-level 70 / 15 / 15, `RandomState(42)`, `splits/isles/split_isles22.json`, shared by all experiments. ISLES'24 (only if
enabled): not split; all cases are external test. A case that fails preprocessing is dropped from every experiment (`results/isles/dropped_cases.json`).

**Citations.** Hernandez Petzsche et al., *ISLES 2022: a multi-center MRI stroke lesion segmentation dataset*, Sci Data 9, 762 (2022);
Riedel et al., *ISLES'24 – a real-world longitudinal multimodal stroke dataset*, arXiv:2408.11142.

