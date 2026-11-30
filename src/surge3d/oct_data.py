"""3D OCT (AMD: pigment-epithelial detachment, DME: intraretinal fluid): download, index, preprocess, patient split.

Dataset location is NOT stored in the repo. Provide it via environment variables:
    OCT_URL                              direct link to the archive, or
    OCT_ARTICLE_ID + OCT_FILE_ID         figshare ids (the API is queried for the download link)
Only the labelled input/label volumes are used; unlabelled volumes are ignored everywhere.
"""
import copy
import json
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from monai.data import DataLoader, Dataset, list_data_collate
from monai.transforms import (CastToTyped, Compose, RandAffined, RandCropByPosNegLabeld, RandFlipd, RandGaussianNoised,
                              RandScaleIntensityd, RandShiftIntensityd, ScaleIntensityRanged, SpatialPadd)
from scipy import ndimage as ndi
from tqdm.auto import tqdm

DISEASES = ("AMD", "DME")
K2 = ["image", "label"]

OCT_CFG = dict(
    seed=0,
    down=2,                      # 512^3 -> 256^3 (avg-pool image, max-pool mask so small lesions survive)
    axial_axis=1,                # depth axis of the (B-scan, depth, width) array; never flipped, rotations only about it
    vox=(1.0, 1.0, 1.0), unit="vox",   # physical size of one WORKING voxel per axis; 1 = work in voxel units
    patch=96, num_samples=2, batch_size=1,
    lr=1e-4, epochs=120, iters_per_epoch=100, val_interval=10, num_workers=2, eval_overlap=0.5,
    split=dict(train=0.70, val=0.15, test=0.15, seed=42, n_iter=20000),
    expected={"AMD": dict(vols=62, patients=36), "DME": dict(vols=42, patients=33)},
    targets={"AMD": (43, 9, 10), "DME": (29, 6, 7)},                 # (train, val, test) VOLUME targets
    radii_by_disease={"AMD": [6., 12., 24.], "DME": [4., 8., 16.]},  # in `unit`
    case_digits={"AMD": 2, "DME": 2},                                # leading digits of the file stem = patient id
    surge=dict(lam=10.0, warmup_epochs=20, tube_w=2, K=1024, K_eval=2048, min_pts=32, quantile=0.95,
               env_patches=4, min_env_pairs=200),
)


def get_oct_cfg(**overrides):
    cfg = copy.deepcopy(OCT_CFG)
    surge_over = overrides.pop("surge", None) or {}
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    cfg["surge"].update(surge_over)
    return cfg


def oct_paths(paths):
    """OCT locations inside the repo layout (kept apart from the MSD files)."""
    P = SimpleNamespace(raw=paths.data / "oct", cache=paths.cache / "oct", ckpt=paths.ckpt / "oct",
                        env=paths.envelope / "oct", splits=paths.splits / "oct", results=paths.results / "oct")
    for d in vars(P).values():
        d.mkdir(parents=True, exist_ok=True)
    return P


# ------------------------------------------------------------------ download + archive
def download_oct(raw_dir):
    import requests
    raw = Path(raw_dir); raw.mkdir(parents=True, exist_ok=True)
    url, size = os.environ.get("OCT_URL"), None
    art, fid = os.environ.get("OCT_ARTICLE_ID"), os.environ.get("OCT_FILE_ID")
    if not url and art and fid:
        try:
            meta = requests.get(f"https://api.figshare.com/v2/articles/{art}", timeout=60).json()
            fm = next((f for f in meta["files"] if str(f["id"]) == str(fid)), max(meta["files"], key=lambda f: f["size"]))
            url, size = fm["download_url"], fm["size"]
        except Exception as e:
            print("figshare API lookup failed:", repr(e)); url = f"https://ndownloader.figshare.com/files/{fid}"
    if not url:
        raise SystemExit("Set OCT_URL (direct link to the archive) or OCT_ARTICLE_ID + OCT_FILE_ID, then re-run.")
    free = shutil.disk_usage(raw).free
    if size and size > free - 8e9:
        raise SystemExit(f"archive ({size / 1e9:.1f} GB) does not fit in free disk ({free / 1e9:.1f} GB)")
    arch = raw / "oct_dataset.zip"
    if not arch.exists() or (size and arch.stat().st_size < size):
        subprocess.run(["wget", "-c", "-q", "--show-progress", "-O", str(arch), url], check=True)
    print("archive (GB):", round(arch.stat().st_size / 1e9, 2), "| is zip:", zipfile.is_zipfile(arch))


class Archive:
    """Labelled volumes from either a zip, an already extracted folder (data/oct/extracted or data/oct), or a 7z/rar."""

    def __init__(self, raw_dir):
        raw = Path(raw_dir); arch = raw / "oct_dataset.zip"; self.z = None; self.root = None
        for cand in (raw / "extracted", raw):
            if cand.is_dir() and any(p.is_dir() and re.match(r"(AMD|DME)", p.name, re.I) for p in cand.iterdir()):
                self.root = cand; break
        if self.root is None:
            if arch.exists() and zipfile.is_zipfile(arch):
                self.z = zipfile.ZipFile(arch)
            elif arch.exists():
                subprocess.run(["7z", "x", "-y", f"-o{raw / 'extracted'}", str(arch)], check=True, stdout=subprocess.DEVNULL)
                self.root = raw / "extracted"
            else:
                raise FileNotFoundError(f"No OCT dataset under {raw}. Run: python -m surge3d.cli oct-download")
        self.names = (self.z.namelist() if self.z else
                      [p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file()])

    def extract(self, member, tmp):
        return self.z.extract(member, tmp) if self.z else str(self.root / member)


# ------------------------------------------------------------------ index
IMG_RE = re.compile(r"(?:^|/)(AMD|DME)[^/]*/input/([^/]+?)\.tiff?$", re.I)
LAB_RE = re.compile(r"(?:^|/)(AMD|DME)[^/]*/label/([^/]+?)\.tiff?$", re.I)


def digits_of(stem):
    return "".join(re.findall(r"\d+", stem.split("_")[0]))


def index_records(names, cfg):
    imgs, labs = {}, {}
    for n in names:
        m = IMG_RE.search(n)
        if m: imgs[(m.group(1).upper(), m.group(2))] = n
        m = LAB_RE.search(n)
        if m: labs[(m.group(1).upper(), m.group(2))] = n
    recs = []
    for (d, stem), ni in sorted(imgs.items()):
        for cand in (stem + "_mask", stem + "_Mask", stem + "_MASK"):
            if (d, cand) in labs:
                k = cfg["case_digits"][d]
                recs.append(dict(id=f"{d}_{stem}", disease=d, stem=stem, patient=f"{d}_{digits_of(stem)[:k]}", img=ni, lab=labs[(d, cand)]))
                break
    if not recs:
        raise FileNotFoundError(f"no labelled image/mask pairs found; archive starts with {names[:10]}")
    for d in DISEASES:
        rd = [r for r in recs if r["disease"] == d]
        if rd:
            exp = cfg["expected"][d]
            print(f"{d}: {len(rd)} volumes (published {exp['vols']}), {len({r['patient'] for r in rd})} patient groups "
                  f"with case_digits={cfg['case_digits'][d]} (published patients: {exp['patients']})")
    return recs


# ------------------------------------------------------------------ preprocessing cache
def preprocess_one(arch, r, cfg, cache_dir, tmp):
    import tifffile
    img = tifffile.imread(arch.extract(r["img"], tmp)); msk = tifffile.imread(arch.extract(r["lab"], tmp))
    assert img.ndim == 3 and img.shape == msk.shape, f"{r['id']}: unexpected shapes {img.shape} vs {msk.shape}"
    lab = msk > 0
    x = img.astype(np.float32)
    lo, hi = np.percentile(x[::4, ::4, ::4], [0.5, 99.5])
    x = np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)
    ds = cfg["down"]
    xt = F.avg_pool3d(torch.from_numpy(x)[None, None], ds)
    lt = F.max_pool3d(torch.from_numpy(lab.astype(np.float32))[None, None], ds)
    x8 = (xt[0] * 255).round().to(torch.uint8); l8 = (lt[0] > 0.5).to(torch.uint8)
    torch.save(dict(image=x8, label=l8), Path(cache_dir) / f"{r['id']}.pt")
    ln = int(lab.sum())
    n_comp = int(ndi.label(l8[0].numpy(), structure=np.ones((3, 3, 3)))[1]) if l8.any() else 0
    return dict(id=r["id"], disease=r["disease"], patient=r["patient"], orig_shape=tuple(img.shape), shape=tuple(x8.shape[1:]),
                dtype=str(img.dtype), lesion_vox_orig=ln, lesion_frac=ln / lab.size, n_components=n_comp, lesion_vox=int(l8.sum()))


def ensure_cached(arch, recs, cfg, P):
    """Preprocess (resumably) the given records; returns the stats DataFrame of everything cached so far."""
    P.cache.mkdir(parents=True, exist_ok=True)
    stats_file = P.results / "preprocessing_stats.csv"
    by_id = {r["id"]: r for r in (pd.read_csv(stats_file).to_dict("records") if stats_file.exists() else [])}
    todo = [r for r in recs if not (P.cache / f"{r['id']}.pt").exists() or r["id"] not in by_id]
    tmp = P.cache.parent / "tmp_oct"
    for r in tqdm(todo, desc="preprocess OCT"):
        tmp.mkdir(exist_ok=True)
        try:
            by_id[r["id"]] = preprocess_one(arch, r, cfg, P.cache, tmp)
        except Exception as e:
            print("FAILED", r["id"], repr(e))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    stats = pd.DataFrame(by_id.values()); stats.to_csv(stats_file, index=False)
    return stats


# ------------------------------------------------------------------ patient-level split
def patient_split(df, targets, seed, n_iter):
    tr_t, va_t, te_t = targets
    pats = df.groupby("patient").agg(n=("id", "size"), lv=("lesion_vox_orig", lambda x: float(np.log1p(x).mean()))).reset_index()
    n, lv = pats.n.values, pats.lv.values
    rng = np.random.RandomState(seed); best = (np.inf, None)
    for _ in range(n_iter):
        o = rng.permutation(len(pats)); cs = np.cumsum(n[o])
        b1 = int(np.argmin(np.abs(cs - te_t))) + 1; b2 = int(np.argmin(np.abs(cs - (te_t + va_t)))) + 1
        if b2 <= b1 or b2 >= len(o):
            continue
        groups = (o[b2:], o[b1:b2], o[:b1])                       # train, val, test
        sizes = [n[g].sum() for g in groups]
        cost = (sizes[0] - tr_t) ** 2 + (sizes[1] - va_t) ** 2 + (sizes[2] - te_t) ** 2
        cost += 3.0 * np.std([lv[g].mean() for g in groups])      # balance lesion burden
        if cost < best[0]:
            best = (cost, groups)
    return {k: sorted(pats.patient.values[idx]) for k, idx in zip(("train", "val", "test"), best[1])}


def make_files(arch, recs, cfg, P, diseases=DISEASES):
    """{disease: {train/val/test: [records]}}. Uses splits/oct/<D>_70_15_15_patient.json if present (no preprocessing
    needed for that), otherwise preprocesses the disease's volumes, creates the split and saves it."""
    files = {}
    for d in diseases:
        rd = [r for r in recs if r["disease"] == d]
        sf = P.splits / f"{d}_70_15_15_patient.json"
        if sf.exists():
            split = json.load(open(sf))
        else:
            stats = ensure_cached(arch, rd, cfg, P)
            split = patient_split(stats[stats.disease == d], cfg["targets"][d], cfg["split"]["seed"], cfg["split"]["n_iter"])
            json.dump(split, open(sf, "w"), indent=1)
        p2s = {p: k for k in ("train", "val", "test") for p in split[k]}
        assert len(p2s) == sum(len(split[k]) for k in ("train", "val", "test")), "a patient appears in two partitions"
        lost = sorted({r["patient"] for r in rd} - set(p2s))
        if lost:
            raise ValueError(f"{len(lost)} {d} patients are not in {sf.name} (e.g. {lost[:3]}); check case_digits={cfg['case_digits'][d]}")
        files[d] = {k: sorted([r for r in rd if p2s[r["patient"]] == k], key=lambda r: r["id"]) for k in ("train", "val", "test")}
        print(d, "| volumes (train/val/test):", tuple(len(files[d][k]) for k in ("train", "val", "test")),
              "| patients:", tuple(len(split[k]) for k in ("train", "val", "test")))
    return files


# ------------------------------------------------------------------ loading + augmentation
def load_case(r, cache_dir):
    d = torch.load(Path(cache_dir) / f"{r['id']}.pt", weights_only=True)
    return dict(image=d["image"], label=d["label"], id=r["id"])


_eval_tf = Compose([CastToTyped(keys=K2, dtype=(torch.float32, torch.long)),
                    ScaleIntensityRanged(keys="image", a_min=0, a_max=255, b_min=0.0, b_max=1.0)])


def get_eval_case(r, cache_dir):
    d = _eval_tf(load_case(r, cache_dir)); return d["image"], d["label"]


def make_train_tf(cfg):
    P, AX = cfg["patch"], cfg["axial_axis"]
    lateral = [a for a in range(3) if a != AX]
    rot = [0.0, 0.0, 0.0]; rot[AX] = 0.26                       # rotation about the depth axis only (~15 deg)
    return Compose([
        CastToTyped(keys=K2, dtype=(torch.float32, torch.long)),
        ScaleIntensityRanged(keys="image", a_min=0, a_max=255, b_min=0.0, b_max=1.0),
        SpatialPadd(keys=K2, spatial_size=(P, P, P)),
        RandCropByPosNegLabeld(keys=K2, label_key="label", spatial_size=(P, P, P), pos=2, neg=1, num_samples=cfg["num_samples"]),
        RandFlipd(keys=K2, prob=0.5, spatial_axis=lateral[0]), RandFlipd(keys=K2, prob=0.5, spatial_axis=lateral[1]),
        RandAffined(keys=K2, prob=0.3, rotate_range=tuple(rot), scale_range=(0.1, 0.1, 0.1), mode=("bilinear", "nearest"), padding_mode="border"),
        RandScaleIntensityd(keys="image", factors=0.15, prob=0.5), RandShiftIntensityd(keys="image", offsets=0.1, prob=0.5),
        RandGaussianNoised(keys="image", prob=0.3, std=0.02),
    ])


def make_oct_train_loader(train_recs, cache_dir, cfg, seed):
    data = [load_case(r, cache_dir) for r in tqdm(train_recs, desc="load train to RAM", leave=False)]
    tf = make_train_tf(cfg); ds = Dataset(data, tf); tf.set_random_state(seed)
    g = torch.Generator(); g.manual_seed(seed)
    sampler = torch.utils.data.RandomSampler(ds, replacement=True, num_samples=cfg["iters_per_epoch"], generator=g)
    nw = cfg["num_workers"]
    return DataLoader(ds, batch_size=cfg["batch_size"], sampler=sampler, num_workers=nw, collate_fn=list_data_collate,
                      persistent_workers=nw > 0)
