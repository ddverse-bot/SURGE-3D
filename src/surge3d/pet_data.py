"""FDG-PET/CT liver data from ENHANCE.PET 1.6k (anonymous public S3): index, download, put PET/label on the CT 2 mm grid,
crop to a liver ROI, cache. TESTING ONLY - nothing here trains or fits anything.

The bucket name is not stored in the repo: set PET_BUCKET (and optionally PET_REGION, default us-west-2).
"""
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from monai.transforms import Compose, EnsureChannelFirstd, LoadImaged, Orientationd, ResampleToMatchd, Spacingd
from tqdm.auto import tqdm

PET_CFG = dict(n=30, roi_margin_mm=80, crop_to_liver_roi=True, min_liver_vox=1000, subset_seed=0, default_liver_id=8)


def pet_paths(paths):
    P = SimpleNamespace(raw=paths.data / "pet_raw", cache=paths.cache / "pet", splits=paths.splits / "pet", results=paths.results / "pet")
    for d in vars(P).values():
        d.mkdir(parents=True, exist_ok=True)
    return P


# ------------------------------------------------------------------ index (pure helpers are unit-tested)
def index_keys(keys):
    """-> (pt, ct, organs, common_ids). Layout: <...>/PT*/<id>.nii.gz, CT*/<id>.nii.gz, Organs/<id>.nii.gz"""
    def idx(pat):
        rx, out = re.compile(pat), {}
        for k in keys:
            m = rx.search(k)
            if m: out[int(m.group(1))] = k
        return out
    pt, ct, org = idx(r"(?:^|/)PT[^/]*/(\d+)\.nii\.gz$"), idx(r"(?:^|/)CT[^/]*/(\d+)\.nii\.gz$"), idx(r"(?:^|/)Organs/(\d+)\.nii\.gz$")
    return pt, ct, org, sorted(set(pt) & set(ct) & set(org))


def parse_liver_id(text, default=8):
    """labels.json -> id whose name is 'liver' (tolerates trailing commas)."""
    def find(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, str) and v.lower() == "liver":
                    return int(k)
                r = find(v)
                if r is not None:
                    return r
        return None
    found = find(json.loads(re.sub(r",\s*([}\]])", r"\1", text)))
    return default if found is None else found


def choose_subset(common, n, seed=0):
    if not n:
        return list(common)
    rng = np.random.RandomState(seed)
    return sorted(int(i) for i in rng.choice(common, min(n, len(common)), replace=False))


# ------------------------------------------------------------------ preprocessing of one study
def preprocess_study(ct, pet, lab, cfg, liver_id, out, crop=True, margin_mm=80, min_liver=1000):
    """CT -> 2 mm RAS grid; PET and label resampled onto it in physical space (PET/CT misregistration is preserved).
    Returns a small info dict, or None if the reference liver is too small (study skipped)."""
    sp, (lo, hi) = cfg["spacing"], cfg["hu_clip"]
    K = ["ct", "pet", "label"]
    pre = Compose([LoadImaged(keys=K, image_only=True), EnsureChannelFirstd(keys=K), Orientationd(keys=K, axcodes="RAS"),
                   Spacingd(keys=["ct"], pixdim=(sp, sp, sp), mode="bilinear"),
                   ResampleToMatchd(keys=["pet", "label"], key_dst="ct", mode=("bilinear", "nearest"))])
    d = pre({"ct": str(ct), "pet": str(pet), "label": str(lab)})
    ct_t, pet_t = d["ct"].as_tensor()[0].float(), d["pet"].as_tensor()[0].float()
    liver = d["label"].as_tensor()[0] == liver_id
    aff = d["ct"].affine.cpu().numpy().astype(np.float64)
    if int(liver.sum()) < min_liver:
        return None
    if crop:
        idx = torch.nonzero(liver); mn, mx = idx.min(0).values, idx.max(0).values; mg = int(round(margin_mm / sp))
        lo_i = (mn - mg).clamp(min=0); hi_i = torch.minimum(mx + mg + 1, torch.tensor(liver.shape))
        sl = tuple(slice(int(a), int(b)) for a, b in zip(lo_i, hi_i))
        ct_t, pet_t, liver = ct_t[sl], pet_t[sl], liver[sl]
        aff[:3, 3] = (aff @ np.array([*lo_i.tolist(), 1.0]))[:3]
    ct_n = (ct_t.clamp(lo, hi) - lo) / (hi - lo)
    v = pet_t[pet_t > 0].cpu().numpy()
    p_lo, p_hi = np.percentile(v[::5], [0.5, 99.5]) if v.size > 1000 else (0.0, 1.0)
    pet_n = ((pet_t - p_lo) / (p_hi - p_lo + 1e-6)).clamp(0, 1)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(ct=ct_n.half(), pet=pet_n.half(), pet_raw=pet_t, liver=liver.to(torch.uint8),
                    affine=torch.from_numpy(aff)), out)
    return dict(shape=tuple(ct_t.shape), liver_ml=float(liver.sum()) * sp ** 3 / 1000.0,
                liver_median_pet=float(pet_t[liver].median()))


def load_pet(cid, cache_dir):
    d = torch.load(Path(cache_dir) / f"{cid}.pt", weights_only=True)
    return dict(ct=d["ct"], pet=d["pet"], pet_raw=d["pet_raw"], liver=d["liver"], affine=d["affine"].numpy())


# ------------------------------------------------------------------ S3 download + prepare
def _bucket():
    b = os.environ.get("PET_BUCKET")
    if not b:
        raise SystemExit("PET_BUCKET is not set. Set it to the ENHANCE.PET 1.6k bucket name (e.g. as a Codespaces secret):\n"
                         "  export PET_BUCKET='<bucket name>'")
    return b


def prepare_pet(cfg, P, pcfg=PET_CFG):
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    bucket = _bucket()
    s3 = boto3.client("s3", region_name=os.environ.get("PET_REGION", "us-west-2"), config=Config(signature_version=UNSIGNED))
    keys = [o["Key"] for pg in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket) for o in pg.get("Contents", [])]
    pt, ct, org, common = index_keys(keys)
    print(f"{len(keys)} objects | PT {len(pt)} | CT {len(ct)} | Organs {len(org)} | complete triplets {len(common)}")
    if not common:
        raise SystemExit(f"could not find PT/CT/Organs files; first keys: {keys[:20]}")
    lab_key = next((k for k in keys if k.endswith("labels.json")), None); liver_id = pcfg["default_liver_id"]
    if lab_key:
        s3.download_file(bucket, lab_key, str(P.raw / "labels.json"))
        liver_id = parse_liver_id(open(P.raw / "labels.json").read(), liver_id)
    print("liver label id in the Organs group:", liver_id)
    sel = choose_subset(common, pcfg["n"], pcfg["subset_seed"]); skipped = []
    for i in tqdm(sel, desc="download + preprocess"):
        out = P.cache / f"{i:04d}.pt"
        if out.exists():
            continue
        paths = {nm: P.raw / f"{i:04d}_{nm}.nii.gz" for nm in ("ct", "pet", "label")}
        for nm, kk in (("ct", ct[i]), ("pet", pt[i]), ("label", org[i])):
            s3.download_file(bucket, kk, str(paths[nm]))
        try:
            info = preprocess_study(paths["ct"], paths["pet"], paths["label"], cfg, liver_id, out, pcfg["crop_to_liver_roi"],
                                    pcfg["roi_margin_mm"], pcfg["min_liver_vox"])
            if info is None:
                skipped.append(i)
        finally:
            for p in paths.values():
                p.unlink(missing_ok=True)
    ids = [f"{i:04d}" for i in sel if (P.cache / f"{i:04d}.pt").exists()]
    json.dump(ids, open(P.splits / "enhancepet_eval_cases.json", "w"))
    print(len(ids), "studies cached | skipped (too little liver in label):", skipped)
    return ids
