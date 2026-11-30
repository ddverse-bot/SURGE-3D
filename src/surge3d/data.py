import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from monai.data import DataLoader, Dataset, list_data_collate
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd, ScaleIntensityRanged,
    ScaleIntensityRangePercentilesd, SpatialPadd, RandCropByLabelClassesd, CastToTyped,
    RandFlipd, RandAffined, RandScaleIntensityd, RandShiftIntensityd, RandGaussianNoised)

from .config import AMOS_FIRST_MRI_ID, AMOS_LIVER_LABEL

MSD_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task03_Liver.tar"
K3 = ["image", "label"]


# ------------------------------------------------------------------ MSD Task03 + split
def _msd_missing(data_dir):
    try:
        cs = msd_cases(data_dir)
    except Exception:
        return ["dataset.json"]
    return [f for c in cs for f in (c["image"], c["label"]) if not (Path(f).exists() and Path(f).stat().st_size > 0)]


def download_msd(data_dir):
    """Stream the tar and extract only imagesTr + labelsTr + dataset.json (~25 GB free disk, no tar kept)."""
    import shutil
    import subprocess
    data_dir = Path(data_dir); data_dir.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 4):
        if not _msd_missing(data_dir):
            return
        print(f"MSD download attempt {attempt} (no progress bar; ~10-20 min) ...")
        shutil.rmtree(data_dir / "Task03_Liver", ignore_errors=True)
        subprocess.run(f"set -o pipefail; curl -L -s -f --retry 5 --retry-delay 5 '{MSD_URL}' | "
                       f"tar -x -C '{data_dir}' --wildcards '*/imagesTr/*' '*/labelsTr/*' '*/dataset.json'",
                       shell=True, executable="/bin/bash")
    if _msd_missing(data_dir):
        raise RuntimeError("MSD download incomplete - check the connection and free disk (~25 GB needed)")


def msd_cases(data_dir):
    root = Path(data_dir) / "Task03_Liver"
    if not (root / "dataset.json").exists():
        raise FileNotFoundError(f"{root}/dataset.json not found. Run: python -m surge3d.cli download-msd")
    meta = json.load(open(root / "dataset.json"))
    return [dict(id=Path(t["image"]).name.replace(".nii.gz", ""),
                 image=str(root / t["image"].replace("./", "")),
                 label=str(root / t["label"].replace("./", ""))) for t in meta["training"]]


def make_split(ids, n_train=105, n_val=13, n_test=13, seed=42):
    perm = np.random.RandomState(seed).permutation(len(ids))
    ids = [ids[i] for i in perm]
    return dict(train=sorted(ids[:n_train]), val=sorted(ids[n_train:n_train + n_val]),
                test=sorted(ids[n_train + n_val:n_train + n_val + n_test]))


def get_split(cases, split_file, sizes=(105, 13, 13)):
    """Load the committed split JSON if present (recommended), otherwise recreate it with the
    notebook's recipe (RandomState(42) permutation of dataset.json order) and save it."""
    ids = [c["id"] for c in cases]
    split_file = Path(split_file)
    if split_file.exists():
        split = json.load(open(split_file))
        known = set(ids)
        missing = [i for k in ("train", "val", "test") for i in split[k] if i not in known]
        if missing:
            raise ValueError(f"{split_file} lists {len(missing)} ids not in MSD dataset.json, e.g. {missing[:3]}")
    else:
        split = make_split(ids, *sizes)
        split_file.parent.mkdir(parents=True, exist_ok=True)
        json.dump(split, open(split_file, "w"), indent=1)
    by_id = {c["id"]: c for c in cases}
    files = {k: [by_id[i] for i in split[k]] for k in ("train", "val", "test")}
    return split, files


# ------------------------------------------------------------------ AMOS22
def amos_cases(amos_dir):
    """Labelled AMOS22 cases (imagesTr+imagesVa with matching labels), split by id into CT / MRI."""
    root = Path(amos_dir)
    out = {"ct": {}, "mri": {}}
    for img_dir in sorted(root.rglob("images*")):
        if not img_dir.is_dir() or img_dir.name not in ("imagesTr", "imagesVa"):
            continue
        lab_dir = img_dir.parent / img_dir.name.replace("images", "labels")
        for f in sorted(img_dir.glob("amos_*.nii.gz")):
            lab = lab_dir / f.name
            if not lab.exists():
                continue
            n = int(re.search(r"amos_(\d+)", f.name).group(1))
            cid = f.name[:-len(".nii.gz")]
            out["mri" if n >= AMOS_FIRST_MRI_ID else "ct"][cid] = dict(id=cid, image=str(f), label=str(lab))
    return {k: [v[i] for i in sorted(v)] for k, v in out.items()}


def amos_liver(lab):
    return lab == AMOS_LIVER_LABEL


# ------------------------------------------------------------------ preprocessing + cache
def make_pre(cfg, modality):
    sp = cfg["spacing"]
    tfs = [LoadImaged(keys=K3, image_only=True), EnsureChannelFirstd(keys=K3),
           Orientationd(keys=K3, axcodes="RAS"),
           Spacingd(keys=K3, pixdim=(sp, sp, sp), mode=("bilinear", "nearest"))]
    if modality == "ct":
        lo, hi = cfg["hu_clip"]
        tfs.append(ScaleIntensityRanged(keys="image", a_min=lo, a_max=hi, b_min=0.0, b_max=1.0, clip=True))
    elif modality == "mri":
        lo, hi = cfg["mri_percentiles"]
        tfs.append(ScaleIntensityRangePercentilesd(keys="image", lower=lo, upper=hi, b_min=0.0, b_max=1.0, clip=True))
    else:
        raise ValueError(modality)
    return Compose(tfs)


def cache_cases(cases, cache_dir, cfg, modality, label_fn=None, desc="preprocess"):
    """Resample + normalise once and cache as half/uint8 tensors. label_fn maps raw labels -> int labels."""
    cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    pre, sp, stats = make_pre(cfg, modality), cfg["spacing"], []
    for c in tqdm(cases, desc=desc):
        out = cache_dir / f"{c['id']}.pt"
        if out.exists():
            continue
        d = pre({"image": c["image"], "label": c["label"]})
        lab = d["label"].as_tensor()
        if label_fn is not None:
            lab = label_fn(lab)
        lab = lab.to(torch.uint8)
        torch.save({"image": d["image"].as_tensor().half(), "label": lab}, out)
        stats.append(dict(id=c["id"], shape=tuple(lab.shape[1:]), liver_ml=float((lab == 1).sum()) * sp ** 3 / 1000,
                          tumour_ml=float((lab == 2).sum()) * sp ** 3 / 1000))
    return stats


def load_case(c, cache_dir):
    d = torch.load(Path(cache_dir) / f"{c['id']}.pt", weights_only=True)
    return dict(image=d["image"], label=d["label"], id=c["id"])


def prepare_msd(cfg, paths, sizes=(105, 13, 13)):
    """Split + cache the MSD cases needed (train/val/test). Returns (split, files, cache_dir)."""
    cases = msd_cases(paths.data)
    split, files = get_split(cases, paths.split_file, sizes)
    cdir = paths.cache_dir(cfg, "msd")
    used = [c for k in ("train", "val", "test") for c in files[k]]
    stats = cache_cases(used, cdir, cfg, "ct", desc="preprocess MSD")
    if stats:
        paths.results.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(stats).to_csv(paths.results / "preprocessing_stats_msd.csv", index=False)
    return split, files, cdir


# ------------------------------------------------------------------ training transforms
def make_train_tf(cfg):
    P = cfg["patch"]
    return Compose([
        CastToTyped(keys=K3, dtype=(torch.float32, torch.long)),
        SpatialPadd(keys=K3, spatial_size=(P, P, P)),
        RandCropByLabelClassesd(keys=K3, label_key="label", spatial_size=(P, P, P),
                                ratios=[1, 1, 2], num_classes=3, num_samples=cfg["num_samples"]),
        RandFlipd(keys=K3, prob=0.5, spatial_axis=0), RandFlipd(keys=K3, prob=0.5, spatial_axis=1),
        RandFlipd(keys=K3, prob=0.5, spatial_axis=2),
        RandAffined(keys=K3, prob=0.2, rotate_range=(0.17, 0.17, 0.17), scale_range=(0.1, 0.1, 0.1),
                    mode=("bilinear", "nearest"), padding_mode="border"),
        RandScaleIntensityd(keys="image", factors=0.1, prob=0.5),
        RandShiftIntensityd(keys="image", offsets=0.1, prob=0.5),
        RandGaussianNoised(keys="image", prob=0.2, std=0.01),
    ])


def make_train_loader(train_data, cfg, seed):
    tf = make_train_tf(cfg); tf.set_random_state(seed)
    g = torch.Generator(); g.manual_seed(seed)
    nw = cfg["num_workers"]
    return DataLoader(Dataset(train_data, tf), batch_size=cfg["batch_size"], shuffle=True, num_workers=nw,
                      collate_fn=list_data_collate, generator=g, persistent_workers=nw > 0)