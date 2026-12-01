"""CPU smoke test of the PET pipeline on SYNTHETIC PET/CT/label NIfTIs (different PET grid than the CT): preprocessing
(resample onto the CT grid, ROI crop, normalisation) -> CT/PET arm evaluation with an untrained U-Net -> region export."""
import shutil
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from .config import Paths, get_cfg
from .model import make_model
from .pet_data import choose_subset, index_keys, load_pet, parse_liver_id, pet_paths, preprocess_study
from .pet_eval import run_pet_eval


def _nii(arr, spacing, path, dtype):
    nib.save(nib.Nifti1Image(arr.astype(dtype), np.diag([spacing] * 3 + [1.0])), str(path))


def build_synthetic_pet(raw_dir, n=2, seed=0):
    rng = np.random.default_rng(seed); raw = Path(raw_dir); raw.mkdir(parents=True, exist_ok=True); out = []
    for i in range(n):
        shape, sp = (32, 32, 32), 4.0                                     # CT 4 mm
        z, y, x = np.ogrid[:32, :32, :32]; c = np.array([16, 16, 16]) + rng.uniform(-2, 2, 3)
        liver = ((z - c[0]) / 9) ** 2 + ((y - c[1]) / 8) ** 2 + ((x - c[2]) / 8) ** 2 <= 1
        ct = -800 + 840 * (((z - 16) / 14) ** 2 + ((y - 16) / 14) ** 2 + ((x - 16) / 14) ** 2 <= 1) + 60 * liver + rng.normal(0, 15, shape)
        lab = np.zeros(shape, np.uint8); lab[liver] = 8; lab[:3, :3, :3] = 3                     # liver id 8 + another organ
        z2, y2, x2 = np.ogrid[:16, :16, :16]; c2 = np.array([8, 8, 8]) + rng.uniform(-1, 1, 3)          # PET on a coarser 8 mm grid
        pet = 0.6 + 2.5 * (((z2 - c2[0]) / 4.5) ** 2 + ((y2 - c2[1]) / 4) ** 2 + ((x2 - c2[2]) / 4) ** 2 <= 1) + rng.normal(0, 0.1, (16, 16, 16))
        p = {"ct": raw / f"{i}_ct.nii.gz", "pet": raw / f"{i}_pet.nii.gz", "label": raw / f"{i}_label.nii.gz"}
        _nii(ct, sp, p["ct"], np.float32); _nii(pet, 8.0, p["pet"], np.float32); _nii(lab, sp, p["label"], np.uint8); out.append(p)
    return out


def run_pet_smoke(workdir=None, keep=False):
    work = Path(workdir or tempfile.mkdtemp(prefix="surge3d_pet_smoke_")); paths = Paths(work).make(); P = pet_paths(paths)
    cfg = get_cfg(); cfg["surge"].update(K_eval=256, min_pts=8)
    print("[1/4] index helpers")
    pt, ct, org, common = index_keys(["x/PT_SUV/0001.nii.gz", "x/CT/0001.nii.gz", "x/Organs/0001.nii.gz", "x/CT/0002.nii.gz", "labels.json"])
    assert common == [1] and parse_liver_id('{"1": "spleen", "8": "Liver",}') == 8 and choose_subset([3, 1, 2], 2, 0) == choose_subset([3, 1, 2], 2, 0)
    print("[2/4] preprocessing synthetic PET/CT studies (PET 8 mm grid -> CT 2 mm grid, liver-ROI crop)")
    for i, p in enumerate(build_synthetic_pet(P.raw)):
        info = preprocess_study(p["ct"], p["pet"], p["label"], cfg, 8, P.cache / f"{i:04d}.pt")
        assert info is not None and info["liver_ml"] > 0, info
    d = load_pet("0000", P.cache)
    assert d["ct"].shape == d["pet"].shape == d["liver"].shape == d["pet_raw"].shape and d["affine"].shape == (4, 4)
    print("[3/4] untrained model, CT arm + PET arm + liver-region export")
    ck = P.results / "random_init.pt"; torch.save(make_model("cpu").state_dict(), ck)
    df = run_pet_eval(cfg, P, ck, {1: (1e-3, 1.0), 2: (1e-3, 1.0)}, "cpu", export=True, tag="E2")
    assert len(df) == 4 and set(df.arm) == {"ct", "pet"} and {"dice_organ", "hd95_organ", "vol_err_pct", "mean_err_pct"} <= set(df.columns)
    assert (P.results / "per_case_metrics.csv").exists() and any((P.results / "liver_region").glob("*_reference_mask.nii.gz"))
    print("[4/4] outputs present")
    if not keep and workdir is None:
        shutil.rmtree(work, ignore_errors=True)
    print("\nPET SMOKE TEST PASSED")
    return True
