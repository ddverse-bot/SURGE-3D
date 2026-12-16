# Dataset Documentation

This document describes the datasets, data splits, preprocessing, and evaluation protocols used in SURGE-3D.

## 1. Overview

| Dataset | Modality | Role in this repository | Volumes used | Labels used | Used by |
|---|---|---|---|---|---|
| **MSD Task03 Liver** | CT | Training, validation, internal testing | 131 labelled (105 / 13 / 13) | 0 background, 1 liver, 2 tumour | Main SURGE-3D, sensitivity, baselines, ablations |
| **AMOS22** | CT and MRI | External testing only; never used for training | Labelled CT and MRI cases (all or a subset) | Liver only (AMOS label 6) | `eval` (AMOS CT / AMOS MRI) |
| **3D OCT (AMD, DME)** | OCT | Separate AMD and DME models: training, validation, internal testing | 62 AMD, 42 DME labelled volumes (published counts) | Binary lesion: PED (AMD), IRF (DME) | `oct-*` commands |
| **ENHANCE.PET 1.6k** | PET/CT | Testing only with the already-trained liver E2 model | Random subset (default 30 studies) | Liver (CT-derived organ label) | `pet-*` commands |
| **ISLES-2022** | DWI, ADC | Stroke lesion segmentation experiments | Public ISLES-2022 cases | Binary acute lesion mask | ISLES-2022 experiments |
| **OpenNeuro SOOP (ds004889)** | DWI, ADC | External testing only for ISLES-2022 experiments | Complete eligible cases discovered by the evaluation script | Binary acute lesion mask | SOOP external evaluation |

### Experiment-to-dataset mapping

- **Main experiment:** Train on MSD Task03 Liver and test on AMOS CT, AMOS MRI, and the 13 internal MSD test volumes.
- **Hyperparameter sensitivity, baselines, and ablations:** MSD Task03 Liver only, using the same split and evaluating on the 13 held-out test volumes.
- **OCT:** AMD and DME are trained and tested separately. Cross-disease transfer is evaluated for AMD → DME and DME → AMD.
- **FDG-PET:** The SURGE-3D model trained on MSD liver CT is applied without fine-tuning to CT and PET images from ENHANCE.PET studies.
- **ISLES-2022:** DWI and ADC are used for binary ischemic stroke lesion segmentation.
- **SOOP:** OpenNeuro SOOP is used exclusively as an external test dataset for the ISLES-2022-trained model. It is not used for training, fine-tuning, validation, hyperparameter tuning, or post-processing selection.

---

## 2. MSD Task03 Liver (training data)

- **What:** The liver task of the Medical Segmentation Decathlon (MSD), consisting of portal-venous-phase abdominal CT scans with liver and liver-tumour masks. Only the **131 labelled training cases** (`imagesTr` / `labelsTr`) are used; the unlabelled MSD test cases are not used.
- **Labels:** `0` background, `1` liver, `2` tumour. Tumours lie inside the liver; the binary organ mask is defined as liver + tumour (`label > 0`).
- **Obtain:** `python -m surge3d.cli download-msd` streams the archive and extracts only `imagesTr`, `labelsTr`, and `dataset.json`. Approximately 25 GB of free disk space is required; the tar archive is not retained. The resulting directory is `data/Task03_Liver/`.
- **Split (105 / 13 / 13):** One CT volume per case, so the split is performed per volume. The split is committed in `splits/split_105_13_13.json` with `train`, `val`, and `test` IDs (e.g. `liver_0`). If the file is missing, the code regenerates the same split from `dataset.json` order using `np.random.RandomState(42).permutation` and writes it. The test set is never used for training, model selection, or envelope fitting.
- **Preprocessing** (`data.py`, cached as half-precision images / uint8 labels in `cache/sp2.0/msd/`):
  - Reorient to RAS.
  - Resample to 2 mm isotropic spacing (trilinear image interpolation, nearest-neighbour label interpolation).
  - Clip CT intensities to [-100, 250] HU and scale to [0, 1].
- **Training patches:** 96³ label-class-balanced crops (background : liver : tumour = 1 : 1 : 2), two patches per volume, random flips, small affine transformations, intensity scaling/shifting, and Gaussian noise (`data.py::make_train_tf`).
- **Inference:** Sliding-window inference with 96³ patches, 0.5 overlap, and Gaussian weighting on the same 2 mm grid.
- **Source and licence:** Antonelli et al., *The Medical Segmentation Decathlon*, Nature Communications, 2022. Data originate from the LiTS / IRCAD liver collection. The MSD project states CC BY-SA 4.0; verify the applicable licence on the official MSD website before redistribution.

### Frozen files committed with this repository

| File | Description |
|---|---|
| `splits/split_105_13_13.json` | Exact patient/volume IDs for the 105 / 13 / 13 split |
| `envelope/env_s0.json` | Frozen SURGE envelope `{"1": [C0, beta3], "2": [C0, beta3]}` for liver and tumour, fitted using the baseline on training/validation volumes |
| `checkpoints/E2_s0/best.pt` | Trained E2 weights (MSD liver, 3D U-Net, 4.81 M parameters) |
| `checkpoints/E2_s0/log.json` | Training and validation log for that run |

---

## 3. AMOS22 (external testing: CT and MRI)

- **What:** AMOS22 is an abdominal multi-organ benchmark containing CT and MRI scans with annotations for 15 organs. It is used here **only for external testing**, not for training.
- **Reference:** Ji et al., *AMOS: A Large-Scale Abdominal Multi-Organ Benchmark for Versatile Medical Image Segmentation*, NeurIPS 2022 Datasets and Benchmarks (arXiv:2206.08023). Licence and usage agreement should be checked against the official Zenodo record.
- **Labelled cases used:** Cases with both an image and a label in `imagesTr` / `labelsTr` or `imagesVa` / `labelsVa` (300 CT and 60 MRI in the public release). Unlabelled `imagesTs` cases are ignored.
- **CT vs MRI:** By file ID: `amos_0001`–`amos_0506` are CT, while `amos_0507` and above are MRI (`config.py::AMOS_FIRST_MRI_ID`).
- **Ground truth:** AMOS label **6 (liver)** is converted to a binary liver mask. AMOS does not provide a tumour label. Therefore, the model's liver + tumour prediction (`pred > 0`) is compared with the AMOS liver mask, and results are reported as organ metrics.
- **Obtain:** Set `AMOS_URL` to the archive download link (the link is not stored in the repository). Then run `python -m surge3d.cli download-amos --n-ct 5 --n-mri 5` to fetch a small number of labelled cases using HTTP range requests. The full archive is approximately 24 GB; `--full` downloads the complete archive. Files are stored in `data/amos22/`.
- **Preprocessing:** RAS orientation and 2 mm isotropic spacing, with cached data in `cache/sp2.0/amos_ct/` and `cache/sp2.0/amos_mri/`.
  - **CT:** The same HU window as training, [-100, 250] → [0, 1].
  - **MRI:** Since MRI has no standard HU scale, each volume is scaled using its 0.5th–99.5th intensity percentiles to [0, 1] (`mri_percentiles` in `config.py`). This modelling choice can affect MRI results and should be reported.
- **Caveat:** AMOS scans cover the whole abdomen, whereas MSD liver CT scans are liver-focused. False positives on other organs can inflate surface-distance metrics such as HD95. Largest-connected-component post-processing is not applied.

---

## 4. 3D OCT: AMD and DME

- **What:** Labelled 3D retinal OCT volumes from a public Figshare dataset:
  - **AMD:** Pigment epithelial detachment (PED) masks.
  - **DME:** Intraretinal fluid (IRF) masks.
- **Published counts:** AMD: 62 volumes / 36 patients; DME: 42 volumes / 33 patients. These counts are used as sanity checks in the code. Unlabelled volumes in the archive are not used.
- **Citation and licence:** Cite the dataset paper listed on the Figshare record. Verify the exact bibliographic reference and licence against the original record.
- **Obtain:** Set `OCT_URL` to the direct archive link or set `OCT_ARTICLE_ID` and `OCT_FILE_ID` to the relevant Figshare identifiers. Then run `python -m surge3d.cli oct-download`. The archive is stored at `data/oct/oct_dataset.zip`. ZIP files, extracted folders, and 7z/RAR archives are handled. Labelled pairs are discovered using the folder layout `<DISEASE>*/input/<stem>.tif(f)` with the corresponding mask at `<DISEASE>*/label/<stem>_mask.tif(f)`.
- **Binary label:** Any non-zero mask voxel is treated as lesion.
- **Preprocessing** (`oct_data.py`, cache in `cache/oct/`, uint8):
  - Robust intensity scaling using the 0.5th–99.5th percentiles of a sub-sampled volume.
  - Average-pool the image and max-pool the mask by a factor of 2 (512³ → 256³). Max-pooling preserves small lesion regions.
  - Working voxel units are used. One working voxel equals one unit; physical distances are reported in those units until voxel spacing is supplied using `--vox X Y Z --unit mm`.
- **Patient-level split (70 : 15 : 15):** Per disease, seed 42, stored in `splits/oct/<DISEASE>_70_15_15_patient.json`. Patients are never split across partitions. A randomized search matches the volume targets (AMD 43 / 9 / 10, DME 29 / 6 / 7) and balances mean log lesion burden across partitions.
- **Patient IDs:** Inferred from the first `case_digits` digits of the file stem (`OCT_CFG["case_digits"]`, default **2**, as in the original notebook).
  - **Warning:** With two digits, the notebook found 43 AMD and 37 DME patient groups, rather than the published 36 and 33. If a patient's real ID is shorter than the inferred ID, volumes from the same patient could be assigned to different partitions, creating possible leakage and inflating test scores. Verify the ID scheme against the dataset paper. If necessary, change `case_digits` and regenerate the splits.
- **Training patches:** 96³, positive/negative crops (2 : 1), flips along lateral axes only, rotation about the depth axis only (no flips along depth), intensity augmentation, and noise augmentation.

---

## 5. ENHANCE.PET 1.6k (FDG-PET/CT, testing only)

- **What:** Paired whole-body FDG-PET/CT studies with CT-derived multi-organ labels from an anonymous public AWS bucket. The dataset is used to test the liver model trained on MSD CT **without training, fitting, or fine-tuning**.
- **Obtain:** Set `PET_BUCKET` to the bucket name (not stored in the repository) and optionally set `PET_REGION` (default `us-west-2`). Then run `python -m surge3d.cli pet-prepare --n 30`. Each study is downloaded, preprocessed, cached, and its raw files are deleted.
- **Expected layout:** `PT*/<id>.nii.gz`, `CT*/<id>.nii.gz`, `Organs/<id>.nii.gz`, and `labels.json` for the liver label ID (default 8).
- **Subset:** A random subset of complete PT + CT + Organs triplets, with `n = 30` and seed 0 (`PET_CFG`). `--n 0` uses all available complete triplets.
- **Preprocessing** (`pet_data.py`, cache in `cache/pet/`):
  - CT: RAS orientation, 2 mm isotropic spacing, HU window [-100, 250] → [0, 1], identical to the MSD model's CT input preprocessing.
  - PET and the organ label are resampled onto the CT grid in physical space, preserving PET/CT misregistration.
  - Crop to the reference-liver bounding box plus an 80 mm margin (`--margin-mm`). `--no-crop` disables cropping and uses the full body. False positives outside the crop are therefore not penalized.
  - PET model input: percentile-scaled using the 0.5th–99.5th percentiles of voxels greater than zero, then scaled to [0, 1]. Raw PET values are retained separately for uptake statistics.
  - Studies with fewer than 1,000 reference-liver voxels are skipped.
- **Evaluation arms:** The same frozen model is evaluated in a CT arm and a PET arm (zero-shot). The reference is the CT-derived liver label. Liver volume and uptake statistics (mean, median, standard deviation, and P90 inside the mask eroded by two voxels) are computed on the PET grid in the dataset's stored units.
- **Licence:** Depends on the contributing source site. The AutoPET component is stated as CC BY-NC 4.0; verify the licence for the exact subset used.

---

## 6. Synthetic data (smoke tests and CI only)

The following commands and tests generate small synthetic volumes:

- `python -m surge3d.cli smoke`
- `python -m surge3d.cli oct-smoke`
- `python -m surge3d.cli pet-smoke`
- `python -m surge3d.cli baselines-smoke`
- `python -m surge3d.cli ablations-smoke`
- `pytest`

Synthetic volumes contain ellipsoid-shaped organs and lesions with noise. NIfTI files are used for CT/MRI/PET, and TIFF-in-ZIP files are used for OCT.

These data are used only to verify that the code runs end to end on CPU, including in GitHub Actions. They contain no patient data, are deleted after execution, and their metric values have no scientific meaning.

---

## 7. ISLES-2022 (ischemic stroke lesion segmentation)

- **What:** ISLES-2022 is a multi-centre MRI dataset for ischemic stroke lesion segmentation. The data include diffusion-weighted imaging (DWI), apparent diffusion coefficient (ADC), and expert lesion masks.
- **Source:** Zenodo record 7960856 (`ISLES-2022.zip`, approximately 1.7 GB; MD5 `302ee280373cdd5c190ab763d72a7a50`).
- **Cases:** The source cohort is described as containing 250 MRI cases, with 149 public training cases in the release used by the project. Confirm the precise cohort and release counts against the downloaded archive and official dataset documentation.
- **Used data:** Follow-up DWI, ADC, and expert lesion masks.
- **Space:** Native DWI grid for the lesion mask.
- **Licence:** CC BY 4.0 as stated for the Zenodo record; verify the applicable terms before redistribution.
- **Obtain:** `python -m surge3d.cli isles-download`.

### Preprocessing

The preprocessing pipeline (`isles_data.preprocess_case`) performs:

1. Load the DWI, ADC, and lesion mask.
2. Reorient volumes to RAS.
3. Resample DWI to the working isotropic spacing. The spacing is based on the median in-plane DWI voxel spacing for ISLES-2022, rounded to 0.5 mm and clipped to the 1.0–2.0 mm range.
4. Resample ADC and the lesion mask onto the DWI grid using linear and nearest-neighbour interpolation, respectively.
5. Crop to the brain bounding box with a four-voxel margin.
6. Z-score each input channel inside the brain mask, defined by non-zero voxels.
7. Clip normalized values to [-5, 5] and set the background to zero.

### Split and evaluation

- **Split:** Subject-level 70 / 15 / 15 using `RandomState(42)`.
- **Split file:** `splits/isles/split_isles22.json`.
- The same split is shared by all ISLES-2022 experiments.
- Cases that fail preprocessing are excluded from every experiment and recorded in `results/isles/dropped_cases.json`.

### External testing on OpenNeuro SOOP

- **Dataset:** OpenNeuro SOOP, accession **ds004889**.
- **Role:** External testing only for the ISLES-2022-trained SURGE-3D model.
- **Use restrictions:** SOOP data were not used for training, fine-tuning, validation, hyperparameter tuning, or post-processing selection. The evaluation uses the trained ISLES-2022 model as-is.
- **Case discovery:** The evaluation script discovers eligible cases dynamically from lesion-mask files under `derivatives/lesion_masks/sub-*/dwi/`. A case is eligible when its lesion mask, TRACE DWI, and ADC files are all present and the lesion mask is non-empty. Therefore, the number of discovered cases is determined by the local dataset contents and is not a hard-coded subject count.
- **Input modalities:** TRACE DWI and ADC.
- **Reference:** Acute lesion masks in the SOOP derivatives.
- **Model checkpoint:** The evaluation script defaults to `checkpoints/E2_dwi-adc_lam10_f0_s5/best.pt`, corresponding to the ISLES-2022 seed-5 model.
- **Preprocessing:**
  - Reorient images to RAS.
  - Resample TRACE DWI to 2 mm isotropic spacing using bilinear interpolation.
  - Resample ADC to the TRACE grid using bilinear interpolation.
  - Resample lesion masks to the TRACE grid using nearest-neighbour interpolation.
  - Threshold the resampled lesion mask at 0.5.
  - Define the brain mask as `(trace > 0) | (adc > 0)`.
  - Crop to the brain bounding box with a four-voxel margin.
  - Perform independent channel-wise z-score normalization inside the brain mask, clip to [-5, 5], and set the background to zero.
- **Inference:**
  - Sliding-window patch size: 96³.
  - Sliding-window batch size: 4.
  - Overlap: 0.5.
  - Gaussian blending.
  - Test-time augmentation uses four flip configurations: no flip and flips along the three spatial axes. Predicted probabilities are averaged across configurations.
  - No connected-component filtering is applied by default (`min_component_vox=0`).
- **Evaluation metrics:** Dice, IoU, precision, recall, lesion F1, ground-truth and predicted lesion volumes, absolute volume difference, HD95 (mm), average surface distance (ASD, mm), normalized surface Dice (NSD) at 2 mm, and inference time.
- **Outputs:** Per-subject metrics are written to `results/soop_external/soop_per_subject_metrics.csv`; aggregate metrics are written to `results/soop_external/soop_summary_metrics.csv`. Cases that cannot be evaluated are recorded in `results/soop_external/soop_skipped_cases.csv`, when applicable.
- **Subject IDs and evaluation count:** The evaluation script records successfully evaluated subject IDs in the `case` column of the per-subject CSV. The final successful count should be reported from the actual evaluation output rather than inferred from the dataset accession or the number of discovered cases.
- **Reproducibility:** The external evaluation is performed using the frozen ISLES-2022 seed-5 checkpoint and the preprocessing/inference configuration described above. The checkpoint and generated evaluation CSV files should be retained alongside the experiment records when available.

### Citations

- Hernandez Petzsche et al., *ISLES 2022: a multi-center MRI stroke lesion segmentation dataset*, Scientific Data 9, 762 (2022).
- OpenNeuro SOOP dataset, accession `ds004889`. Cite the dataset's OpenNeuro record and associated publication when preparing a manuscript or formal release.

---

## 8. Dataset use and reproducibility notes

- Dataset roles are kept separate: training, validation, internal testing, and external testing are not interchangeable.
- External datasets are not used for model fitting or model selection unless explicitly stated in the corresponding experiment protocol.
- Dataset counts can differ between published cohort sizes, public releases, locally downloaded files, complete eligible cases, and successfully evaluated cases. Report the relevant count from the actual data and evaluation logs.
- Dataset licences and usage agreements must be checked against the official source records before redistribution or public release of data.
- The repository contains code and experiment metadata; it does not imply that third-party datasets or their annotations are redistributed with the code.
