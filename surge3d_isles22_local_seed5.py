"""Local Python export of ISLES22_SURGE_DWI_ADC_warmup10_epochs100.ipynb.
DWI + ADC, 100 epochs, 10-epoch SURGE warm-up, training seed 5.
Colab/Google Drive/download code removed; dataset and outputs remain local.
"""


# ================= NOTEBOOK CODE CELL 2 =================

import os, json, time, random, gc, hashlib, re
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
import matplotlib.pyplot as plt
import nibabel as nib
from scipy import ndimage as ndi
from scipy.ndimage import binary_erosion, distance_transform_edt
from sklearn.metrics import roc_auc_score, average_precision_score
from tqdm.auto import tqdm
import monai
from monai.data import DataLoader, Dataset, list_data_collate
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.networks.nets import DynUNet
from monai.transforms import (Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd, ResampleToMatchd,
    SpatialPadd, RandCropByPosNegLabeld, CastToTyped, RandFlipd, RandAffined, RandScaleIntensityd, RandShiftIntensityd,
    RandGaussianNoised, RandGaussianSmoothd, RandAdjustContrastd)

assert torch.cuda.is_available(), "Switch the runtime to a GPU (Runtime > Change runtime type)."
torch.backends.cudnn.benchmark = True
device = torch.device("cuda")

# All paths are local. Pass your already-extracted ISLES-2022 directory via --data-dir.
import argparse
_parser = argparse.ArgumentParser(description="Local ISLES-2022 SURGE-3D training and evaluation")
_parser.add_argument("--data-dir", type=Path, required=True, help="Extracted ISLES-2022 directory containing NIfTI files")
_parser.add_argument("--root", type=Path, default=Path("./ISLES22_SURGE_seed5"), help="Local outputs/checkpoints directory")
_parser.add_argument("--cache", type=Path, default=Path("./ISLES22_SURGE_cache_seed5"), help="Local preprocessing cache directory")
_args = _parser.parse_args()
DATA, ROOT, CACHE = _args.data_dir.expanduser().resolve(), _args.root.expanduser().resolve(), _args.cache.expanduser().resolve()
if not DATA.exists():
    raise FileNotFoundError(f"Dataset directory does not exist: {DATA}")
for d in ["checkpoints", "results", "splits", "envelope"]:
    (ROOT / d).mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

CFG = dict(
    seed=4,
    channels=["dwi", "adc"],
    spacing=None,                     # mm, isotropic working grid; None = chosen automatically from the data in section 2
    patch=96, num_samples=2, batch_size=1,
    lr=3e-4, epochs=100, iters_per_epoch=100, val_interval=10, num_workers=0, eval_overlap=0.5,
    n_folds=1,                        # 1 = fixed split (train/val/test). 5 = 5-fold CV over train+val, ensemble on the fixed test set
    folds_to_train=[0],               # with n_folds=5 train them one session at a time: [0], then [1], ...
    split=dict(seed=42, train=0.70, val=0.15),                   # remaining 15 % = test (by subject)
    tta_flips=[(), (2,), (3,), (4,)],                            # mirror axes (tensor dims) averaged at test time
    postproc_grid=[0, 10, 25, 50, 100, 200],                     # candidate minimum component sizes in voxels (0 = off)
    surge=dict(
        lam=10.0,                     # lambda_SURGE; 0.0 = same recipe without SURGE
        warmup_epochs=10,             # CE + Dice only; the envelope is fitted when the 10-epoch warm-up ends
        tube_w=2, K=1024, K_eval=2048, min_pts=32,
        radii=[6., 12., 24.],         # mm (first guess for stroke lesions)
        quantile=0.95, env_patches=4, min_env_pairs=200,
    ),
)
S = CFG["surge"]; CH = CFG["channels"]; TAG = "-".join(CH) + f"_lam{S['lam']:g}"
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
print("monai", monai.__version__, "| GPU:", torch.cuda.get_device_name(0), "| channels:", CH, "| run tag:", TAG)


# ================= NOTEBOOK CODE CELL 4 =================

# Dataset is already downloaded and extracted; do not download or mount anything.
raw_dir = DATA

FILE_RE = re.compile(r"(sub-strokecase\d+)_ses-(\d+)_(dwi|adc|flair|msk|mask)\.nii(?:\.gz)?$", re.I)
found = {}
for p in raw_dir.rglob("*.nii*"):
    if p.name.startswith("._") or "__MACOSX" in p.parts:
        continue
    m = FILE_RE.search(p.name)
    if m:
        found.setdefault((m.group(1), m.group(2)), {})[m.group(3).lower().replace("mask", "msk")] = str(p)
cases = [dict(id=f"{sub}_ses-{ses}", subject=sub, dwi=d["dwi"], adc=d["adc"], label=d["msk"])
         for (sub, ses), d in sorted(found.items()) if all(k in d for k in ("dwi", "adc", "msk"))]
print(len(cases), "cases with DWI + ADC + lesion mask |", len({c["subject"] for c in cases}), "subjects")
if len(cases) < 200:
    print("WARNING: fewer cases than expected. Example files:", [str(p) for p in list(raw_dir.rglob('*.nii*'))[:8]])


# ================= NOTEBOOK CODE CELL 6 =================

rows = []
for c in tqdm(cases, desc="headers"):
    for k in ("dwi", "adc", "label"):
        h = nib.load(c[k]); z = h.header.get_zooms()[:3]
        rows.append(dict(id=c["id"], seq=k, shape=tuple(h.shape[:3]), zx=float(z[0]), zy=float(z[1]), zz=float(z[2])))
hd = pd.DataFrame(rows)
for k in ("dwi", "adc"):
    s_ = hd[hd.seq == k]
    print(f"{k:4s} voxel size mm  x: {s_.zx.median():.2f} [{s_.zx.min():.2f}-{s_.zx.max():.2f}]  y: {s_.zy.median():.2f}  z: {s_.zz.median():.2f} [{s_.zz.min():.2f}-{s_.zz.max():.2f}]"
          f" | most common shapes: {s_['shape'].value_counts().head(3).to_dict()}")
piv = hd.pivot(index="id", columns="seq", values="shape")
print("same voxel grid size as DWI:  ADC %d/%d | mask %d/%d (the others are resampled onto the DWI grid)" % (
    (piv.adc == piv.dwi).sum(), len(piv), (piv.label == piv.dwi).sum(), len(piv)))
dw = hd[hd.seq == "dwi"]
auto = float(np.clip(np.round(2 * np.median(np.r_[dw.zx.values, dw.zy.values])) / 2, 1.0, 2.0))
if CFG["spacing"] is None:
    CFG["spacing"] = auto
print("working spacing:", CFG["spacing"], "mm (auto suggestion", auto, ") | median native slice thickness", round(float(dw.zz.median()), 2), "mm")
sp = CFG["spacing"]
hd.to_csv(ROOT / "results" / "native_headers.csv", index=False)


# ================= NOTEBOOK CODE CELL 8 =================

K3 = ["dwi", "adc", "label"]
pre = Compose([
    LoadImaged(keys=K3, image_only=True), EnsureChannelFirstd(keys=K3), Orientationd(keys=K3, axcodes="RAS"),
    Spacingd(keys=["dwi"], pixdim=(sp, sp, sp), mode="bilinear"),
    ResampleToMatchd(keys=["adc", "label"], key_dst="dwi", mode=("bilinear", "nearest")),
])
def zscore_channel(x, brain):
    valid = brain & (x > 0)
    v = x[valid if int(valid.sum()) > 1000 else brain]
    mu, sd = float(v.mean()), float(v.std())
    return ((x - mu) / (sd + 1e-6)).clamp(-5, 5) * brain

cache_dir = CACHE / f"sp{sp}"; cache_dir.mkdir(exist_ok=True)
stats, skipped = [], []
for c in tqdm(cases, desc="preprocess"):
    out = cache_dir / f"{c['id']}.pt"
    if out.exists():
        continue
    d = pre({"dwi": c["dwi"], "adc": c["adc"], "label": c["label"]})
    dwi, adc = d["dwi"].as_tensor()[0].float(), d["adc"].as_tensor()[0].float()
    lab = d["label"].as_tensor()[0] > 0.5
    brain = (dwi > 0) | (adc > 0)
    if int(brain.sum()) < 1000 or int(lab.sum()) == 0:
        skipped.append(c["id"]); continue
    idx = torch.nonzero(brain)
    mn = (idx.min(0).values - 4).clamp(min=0); mx = torch.minimum(idx.max(0).values + 5, torch.tensor(brain.shape))
    sl = tuple(slice(int(u), int(v)) for u, v in zip(mn, mx))
    dwi, adc, lab, brain = dwi[sl], adc[sl], lab[sl], brain[sl]
    img = torch.stack([zscore_channel(dwi, brain), zscore_channel(adc, brain)])                      # (2, D, H, W)
    torch.save({"image": img.half(), "label": lab[None].to(torch.uint8)}, out)
    li = torch.nonzero(lab); ext = (li.max(0).values - li.min(0).values + 1).tolist()
    ncomp = int(ndi.label(lab.numpy(), structure=np.ones((3, 3, 3)))[1])
    n_surf = int((lab & ~torch.from_numpy(binary_erosion(lab.numpy(), border_value=1))).sum())
    stats.append(dict(id=c["id"], shape=tuple(lab.shape), lesion_ml=float(lab.sum()) * sp ** 3 / 1000, n_components=ncomp,
                      ext_max_vox=max(ext), n_surface_vox=n_surf))
stats_file = ROOT / "results" / f"preprocessing_stats_sp{sp}.csv"
if stats:
    pd.DataFrame(stats).to_csv(stats_file, index=False)
if skipped:
    print("skipped (empty mask after resampling or empty brain):", skipped)
cases = [c for c in cases if (cache_dir / f"{c['id']}.pt").exists()]
print(len(cases), "cases cached")
ps = pd.read_csv(stats_file)
print(ps[["lesion_ml", "n_components", "ext_max_vox", "n_surface_vox"]].describe().round(1).to_string())
eq_r = (3 * ps.lesion_ml * 1000 / (4 * np.pi)) ** (1 / 3)
P = CFG["patch"]
print(f"\nequivalent-sphere lesion radius (mm): median {eq_r.median():.1f}, P10 {eq_r.quantile(.1):.1f}, P90 {eq_r.quantile(.9):.1f}  <- compare with S['radii'] = {S['radii']}")
print(f"lesions whose largest extent exceeds the {P}-voxel patch: {(ps.ext_max_vox > P).mean() * 100:.1f} %"
      f" | cases with fewer than K={S['K']} GT surface voxels: {(ps.n_surface_vox < S['K']).mean() * 100:.1f} %"
      f" | fewer than min_pts={S['min_pts']}: {(ps.n_surface_vox < S['min_pts']).mean() * 100:.1f} %")

def load_case(c):
    d = torch.load(cache_dir / f"{c['id']}.pt")
    return dict(image=d["image"], label=d["label"], id=c["id"])
def eval_case_tensors(d):
    return d["image"].float(), d["label"].long()


# ================= NOTEBOOK CODE CELL 10 =================

split_file = ROOT / "splits" / "split_isles22.json"
if split_file.exists():
    split = json.load(open(split_file))
else:
    subs = sorted({c["subject"] for c in cases})
    perm = np.random.RandomState(CFG["split"]["seed"]).permutation(len(subs)); subs = [subs[i] for i in perm]
    n_tr, n_va = int(round(CFG["split"]["train"] * len(cases))), int(CFG["split"]["val"] * len(cases))     # 250 cases -> 175 / 37 / 38
    by_sub = {}
    for c in cases: by_sub.setdefault(c["subject"], []).append(c["id"])
    split, cur = dict(train=[], val=[], test=[]), "train"
    for s_ in subs:                                   # a subject is never split across partitions
        if cur == "train" and len(split["train"]) >= n_tr: cur = "val"
        if cur == "val" and len(split["val"]) >= n_va: cur = "test"
        split[cur] += by_sub[s_]
    split = {k: sorted(v) for k, v in split.items()}
    json.dump(split, open(split_file, "w"), indent=1)
by_id = {c["id"]: c for c in cases}
files = {k: [by_id[i] for i in v if i in by_id] for k, v in split.items()}
assert not (set(split["train"]) & set(split["val"])) and not (set(split["train"]) & set(split["test"])) and not (set(split["val"]) & set(split["test"]))

def make_fold_files(n_folds):
    if n_folds == 1:
        return {0: files}
    pool = files["train"] + files["val"]; pool_subs = sorted({c["subject"] for c in pool})
    perm = np.random.RandomState(CFG["split"]["seed"] + 1).permutation(len(pool_subs)); chunks = np.array_split(perm, n_folds)
    out = {}
    for f in range(n_folds):
        vs = {pool_subs[i] for i in chunks[f]}
        out[f] = dict(train=[c for c in pool if c["subject"] not in vs], val=[c for c in pool if c["subject"] in vs], test=files["test"])
    return out
FOLDS = make_fold_files(CFG["n_folds"])
st = ps.set_index("id")
for f, ff in FOLDS.items():
    print(f"fold {f}:", {k: len(v) for k, v in ff.items()})
for k in files:
    v = st.loc[[c["id"] for c in files[k] if c["id"] in st.index], "lesion_ml"]
    print(f"{k:5s} lesion volume mL: median {v.median():.1f}  IQR {v.quantile(.25):.1f}-{v.quantile(.75):.1f}  max {v.max():.1f}")


# ================= NOTEBOOK CODE CELL 12 =================

K2 = ["image", "label"]
train_tf = Compose([
    CastToTyped(keys=K2, dtype=(torch.float32, torch.long)),
    SpatialPadd(keys=K2, spatial_size=(P, P, P)),
    RandCropByPosNegLabeld(keys=K2, label_key="label", spatial_size=(P, P, P), pos=2, neg=1, num_samples=CFG["num_samples"]),
    RandAffined(keys=K2, prob=0.3, rotate_range=(0.35, 0.35, 0.35), scale_range=(0.15, 0.15, 0.15),
                mode=("bilinear", "nearest"), padding_mode="border"),
    RandFlipd(keys=K2, prob=0.5, spatial_axis=0), RandFlipd(keys=K2, prob=0.5, spatial_axis=1), RandFlipd(keys=K2, prob=0.5, spatial_axis=2),
    RandGaussianNoised(keys="image", prob=0.15, std=0.05),
    RandGaussianSmoothd(keys="image", prob=0.1, sigma_x=(0.5, 1.0), sigma_y=(0.5, 1.0), sigma_z=(0.5, 1.0)),
    RandAdjustContrastd(keys="image", prob=0.15, gamma=(0.7, 1.5)),
    RandScaleIntensityd(keys="image", factors=0.25, prob=0.15),
    RandShiftIntensityd(keys="image", offsets=0.1, prob=0.15),
])
def make_train_loader(train_data, seed):
    ds = Dataset(train_data, train_tf); train_tf.set_random_state(seed)
    g = torch.Generator(); g.manual_seed(seed)
    sampler = torch.utils.data.RandomSampler(ds, replacement=True, num_samples=CFG["iters_per_epoch"], generator=g)
    return DataLoader(ds, batch_size=CFG["batch_size"], sampler=sampler, num_workers=CFG["num_workers"],
                      collate_fn=list_data_collate, persistent_workers=CFG["num_workers"] > 0)


# ================= NOTEBOOK CODE CELL 14 =================

def make_model():
    return DynUNet(spatial_dims=3, in_channels=len(CH), out_channels=2,
                   kernel_size=[3, 3, 3, 3, 3], strides=[1, 2, 2, 2, 2], upsample_kernel_size=[2, 2, 2, 2],
                   norm_name=("INSTANCE", {"affine": True}), deep_supervision=True, deep_supr_num=2, res_block=True).to(device)

seg_loss = DiceCELoss(to_onehot_y=True, softmax=True, include_background=False, batch=True, lambda_ce=1.0, lambda_dice=1.0)
def seg_loss_ds(out, y):
    """Training-mode DynUNet returns (B, 1+n_aux, C, D, H, W); weights 1, 1/2, 1/4. Returns (loss, full-resolution logits)."""
    if out.dim() == 6:
        ws = [1.0, 0.5, 0.25][:out.shape[1]]
        return sum(w * seg_loss(out[:, i].float(), y) for i, w in enumerate(ws)) / sum(ws), out[:, 0]
    return seg_loss(out.float(), y), out

def binary_entropy(p, eps=1e-7):
    p = p.clamp(eps, 1 - eps)
    return -(p * torch.log(p) + (1 - p) * torch.log(1 - p)) / np.log(2.0)

def surface_voxels(mask):
    """Boundary voxels of a bool mask (D,H,W). Volume borders are NOT treated as surface."""
    m = mask[None, None].float()
    eroded = -F.max_pool3d(-m, 3, 1, 1)
    return ((m - eroded) > 0.5)[0, 0]

def surge_terms(p_c, pred_mask, radii, K, spacing=None):
    """List over scales of (alpha, q), or None if the predicted surface is too small."""
    spacing = spacing or CFG["spacing"]
    with torch.no_grad():
        idx = surface_voxels(pred_mask).nonzero()
        n = idx.shape[0]
        if n < S["min_pts"]:
            return None
        if n > K:
            idx = idx[torch.randperm(n, device=idx.device)[:K]]          # uniform => equal area weights
        pts = idx.float() * spacing                                       # physical mm
        Dm = torch.cdist(pts, pts)
        Ns = [(Dm <= r).float() for r in radii]
    U = binary_entropy(p_c)
    w = S["tube_w"]
    Ubar = F.avg_pool3d(U[None, None], 2 * w + 1, 1, w, count_include_pad=False)[0, 0]
    u = Ubar[idx[:, 0], idx[:, 1], idx[:, 2]]
    tot = u.sum() + 1e-8
    return [(N.sum(1) / idx.shape[0], (N @ u) / tot) for N in Ns]

def envelope(alpha, C0, beta):
    return C0 * alpha.clamp_min(1e-8).pow(beta)

def surge_loss(logits, env):
    probs = torch.softmax(logits.float(), 1); pred = probs.argmax(1)
    B, total = logits.shape[0], logits.new_zeros(()).float()
    C0, beta = env
    for b in range(B):
        terms = surge_terms(probs[b, 1], (pred[b] == 1).detach(), S["radii"], S["K"])
        if terms is None:
            continue
        omega = 1.0 / len(terms)
        for alpha, q in terms:
            total = total + omega * (torch.relu(q - envelope(alpha, C0, beta)) ** 2).mean()
    return total / B

_m = make_model(); print("parameters: %.1f M" % (sum(p.numel() for p in _m.parameters()) / 1e6)); del _m


# ================= NOTEBOOK CODE CELL 16 =================

def lesion_patches(cfiles, n_patches, seed=123):
    crop = Compose([SpatialPadd(keys=K2, spatial_size=(P, P, P)),
                    RandCropByPosNegLabeld(keys=K2, label_key="label", spatial_size=(P, P, P), pos=1, neg=0, num_samples=n_patches)])
    crop.set_random_state(seed)
    for c in cfiles:
        x, y = eval_case_tensors(load_case(c))
        for pch in crop(dict(image=x, label=y)):
            yield pch

def collect_pairs(model, cfiles, n_patches=4):
    A, Q = [], []; was_training = model.training; model.eval()
    for pch in tqdm(lesion_patches(cfiles, n_patches), total=len(cfiles) * n_patches, desc="collect (alpha, q)", leave=False):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            logits = model(pch["image"][None].to(device))
        probs = torch.softmax(logits.float(), 1)[0]; pred = probs.argmax(0)
        terms = surge_terms(probs[1], pred == 1, S["radii"], S["K"])
        if terms is None:
            continue
        for a, q in terms:
            A.append(a.cpu()); Q.append(q.cpu())
    model.train(was_training)
    return None if not A else (torch.cat(A).numpy(), torch.cat(Q).numpy())

def fit_envelope(alpha, q, quantile, nbins=10):
    la = np.log(np.clip(alpha, 1e-8, None)); edges = np.linspace(la.min(), la.max() + 1e-9, nbins + 1); xs, ys = [], []
    for i in range(nbins):
        sel = (la >= edges[i]) & (la < edges[i + 1])
        if sel.sum() >= 20:
            xs.append(la[sel].mean()); ys.append(np.log(np.quantile(q[sel], quantile) + 1e-8))
    if len(xs) < 3:
        return None
    beta, logC = np.polyfit(xs, ys, 1)
    return float(min(np.exp(logC), 1.0)), float(np.clip(beta, 0.05, 3.0))

def fit_and_save_env(model, ff, path):
    pairs = collect_pairs(model, ff["train"] + ff["val"], S["env_patches"])
    if pairs is None or len(pairs[0]) < S["min_env_pairs"]:
        return None
    env = fit_envelope(*pairs, S["quantile"])
    if env is None:
        return None
    json.dump(dict(C0=env[0], beta=env[1], n_pairs=int(len(pairs[0])), volumes="fold train + validation (no test subjects)"), open(path, "w"))
    a, q = pairs; plt.figure(figsize=(5, 4)); plt.scatter(a, q, s=2, alpha=0.2)
    xs = np.linspace(a.min(), a.max(), 50); plt.plot(xs, env[0] * xs ** env[1], "r", label=f"C0={env[0]:.2f}, beta={env[1]:.2f}")
    plt.xscale("log"); plt.yscale("log"); plt.xlabel("alpha"); plt.ylabel("q"); plt.legend(); plt.title("frozen envelope")
    plt.savefig(Path(path).with_suffix(".png"), dpi=150); plt.show()
    return env

@torch.no_grad()
def k_stability(model, ff, n_vols=12, patches_per_vol=2, Ks=(256, 512, 1024, 2048), reps=5):
    model.eval(); rows = []
    for pch in tqdm(lesion_patches(ff["train"][:n_vols], patches_per_vol, seed=7), total=n_vols * patches_per_vol, desc="K-stability", leave=False):
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(pch["image"][None].to(device))
        probs = torch.softmax(logits.float(), 1)[0]; pred = probs.argmax(0)
        n_surf = int(surface_voxels(pred == 1).sum())
        if n_surf < S["min_pts"]:
            continue
        for K in Ks:
            draws = []
            for r in range(reps):
                torch.manual_seed(r); t = surge_terms(probs[1], pred == 1, S["radii"], K)
                draws.append([float(q.max()) for _, q in t])
            draws = np.array(draws)
            for k in range(draws.shape[1]):
                rows.append(dict(K=K, scale=k, cv=float(draws[:, k].std() / (draws[:, k].mean() + 1e-9)), saturated=n_surf <= K))
    if not rows:
        print("K-stability: no patch had a usable predicted surface yet."); return None
    df = pd.DataFrame(rows); tab = df.groupby("K").agg(mean_cv=("cv", "mean"), frac_surface_leq_K=("saturated", "mean")).round(4)
    tab.to_csv(ROOT / "results" / f"K_stability_{TAG}.csv"); print("K-stability (CV of max concentration over random draws; lower = more stable):"); print(tab.to_string())
    return tab


# ================= NOTEBOOK CODE CELL 18 =================

@torch.no_grad()
def infer_probs(model, img, tta=False):                   # img: (1,C,D,H,W) on GPU -> probs (2,D,H,W)
    flips = CFG["tta_flips"] if tta else [()]
    acc = None
    for dims in flips:
        x = torch.flip(img, dims) if dims else img
        with torch.autocast("cuda", dtype=torch.float16):
            logits = sliding_window_inference(x, (P, P, P), 4, model, overlap=CFG["eval_overlap"], mode="gaussian")
        p = torch.softmax(logits.float(), 1)
        if dims: p = torch.flip(p, dims)
        acc = p if acc is None else acc + p
    return (acc / len(flips))[0]

@torch.no_grad()
def infer_ensemble(models, img, tta=False):
    return sum(infer_probs(m, img, tta) for m in models) / len(models)

def remove_small_np(pred, min_vox):
    if min_vox <= 0 or not pred.any():
        return pred
    lab, n = ndi.label(pred, structure=np.ones((3, 3, 3)))
    keep = np.bincount(lab.ravel()) >= min_vox; keep[0] = False
    return keep[lab]

def dice_np(a, b):
    s = a.sum() + b.sum()
    return float("nan") if b.sum() == 0 else float(2 * (a & b).sum() / s)

def dice_t(a, b):
    s = a.sum() + b.sum()
    return float("nan") if (b.sum() == 0) else float(2 * (a & b).sum() / s)

@torch.no_grad()
def validate(model, vfiles):
    model.eval(); out = []
    for c in vfiles:
        x, y = eval_case_tensors(load_case(c))
        pred = infer_probs(model, x[None].to(device)).argmax(0) == 1
        out.append(dice_t(pred, y[0].to(device) > 0))
    return float(np.nanmean(out))

def surf_metrics(pred, gt, spacing, tol=2.0):
    if pred.sum() == 0 or gt.sum() == 0:
        return dict(hd95=np.nan, asd=np.nan, nsd=np.nan)
    u = np.argwhere(pred | gt); mn, mx = np.maximum(u.min(0) - 3, 0), u.max(0) + 4
    sl = tuple(slice(a, b) for a, b in zip(mn, mx)); a, b = pred[sl], gt[sl]
    sa, sb = a & ~binary_erosion(a, border_value=1), b & ~binary_erosion(b, border_value=1)
    d_ab = distance_transform_edt(~sb, sampling=spacing)[sa]; d_ba = distance_transform_edt(~sa, sampling=spacing)[sb]
    both = np.concatenate([d_ab, d_ba])
    return dict(hd95=float(np.percentile(both, 95)), asd=float(both.mean()),
                nsd=float(((d_ab <= tol).sum() + (d_ba <= tol).sum()) / len(both)))

def lesion_f1(pred, gt):
    """Simplified lesion-wise F1 on numpy bool arrays (a lesion is detected if the other mask touches it)."""
    st_ = np.ones((3, 3, 3)); gl, ng = ndi.label(gt, st_); pl, npd = ndi.label(pred, st_)
    hit_gt = len(set(np.unique(gl[pred]).tolist()) - {0}); hit_pr = len(set(np.unique(pl[gt]).tolist()) - {0})
    tp, fn, fp = hit_gt, ng - hit_gt, npd - hit_pr
    return 1.0 if (ng == 0 and npd == 0) else float(2 * tp / max(2 * tp + fp + fn, 1))

def ece_brier(p, y, nb=15):
    idx = (p * nb).clamp(max=nb - 1e-4).long()
    sp_ = torch.bincount(idx, weights=p, minlength=nb); sy = torch.bincount(idx, weights=y, minlength=nb)
    return float((sp_ - sy).abs().sum() / p.numel()), float(((p - y) ** 2).mean())

def det_metrics(U, E, m, tag, nmax=1_000_000):
    u, e = U[m], E[m].float()
    if u.numel() > nmax:
        sel = torch.randperm(u.numel(), device=u.device)[:nmax]; u, e = u[sel], e[sel]
    u, e = u.cpu().numpy(), e.cpu().numpy()
    if e.sum() == 0 or e.sum() == len(e):
        return {f"auroc_{tag}": np.nan, f"auprc_{tag}": np.nan}
    return {f"auroc_{tag}": roc_auc_score(e, u), f"auprc_{tag}": average_precision_score(e, u)}

@torch.no_grad()
def eval_case(models, c, env, tta=True, min_vox=0):
    x, y = eval_case_tensors(load_case(c)); gt = y[0].to(device) > 0
    torch.cuda.synchronize(); t0 = time.time()
    probs = infer_ensemble(models, x[None].to(device), tta); torch.cuda.synchronize(); t_inf = time.time() - t0
    pl = probs[1]; pred_np = remove_small_np((probs.argmax(0) == 1).cpu().numpy(), min_vox); pred = torch.from_numpy(pred_np).to(device)
    r = dict(case=c["id"], inference_s=t_inf, gt_ml=float(gt.sum()) * sp ** 3 / 1000, pred_ml=float(pred.sum()) * sp ** 3 / 1000)
    r["dice"] = dice_t(pred, gt); r["iou"] = float((pred & gt).sum()) / max(float((pred | gt).sum()), 1.0)
    tp = float((pred & gt).sum()); r["precision"] = tp / max(float(pred.sum()), 1.0); r["recall"] = tp / max(float(gt.sum()), 1.0)
    r["abs_vol_diff_ml"] = abs(r["pred_ml"] - r["gt_ml"])
    gn = gt.cpu().numpy()
    r.update(surf_metrics(pred_np, gn, sp)); r["lesion_f1"] = lesion_f1(pred_np, gn)
    roi = F.max_pool3d((pred | gt)[None, None].float(), 7, 1, 3)[0, 0] > 0
    r["ece"], r["brier"] = ece_brier(pl[roi], gt[roi].float())
    U, E = binary_entropy(pl), (pred != gt)
    band = F.max_pool3d(surface_voxels(pred | gt)[None, None].float(), 7, 1, 3)[0, 0] > 0
    r.update(det_metrics(U, E, roi, "roi")); r.update(det_metrics(U, E, band, "band"))
    torch.manual_seed(0)
    terms = surge_terms(pl, pred, S["radii"], S["K_eval"])
    if terms is not None and env is not None:
        C0, beta = env; vr, vm = [], []
        for k, (alpha, q) in enumerate(terms):
            r[f"rho_s{k}"] = float(q.max()); b = envelope(alpha, C0, beta)
            vr.append(float((q > b).float().mean())); vm.append(float(torch.relu(q - b).mean()))
        r["viol_rate"], r["viol_mag"] = float(np.mean(vr)), float(np.mean(vm))
    return r


# ================= NOTEBOOK CODE CELL 20 =================

def train_fold(fold, seed, lam=None):
    lam = S["lam"] if lam is None else lam
    ff = FOLDS[fold]; set_seed(seed + fold)
    name = f"E2_{TAG}_f{fold}_s{seed}"; d = ROOT / "checkpoints" / name; d.mkdir(parents=True, exist_ok=True)
    last, best_p, env_p = d / "last.pt", d / "best.pt", ROOT / "envelope" / f"{name}.json"
    train_data = [load_case(c) for c in tqdm(ff["train"], desc="load train to RAM", leave=False)]
    model = make_model()
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG["epochs"])
    scaler = torch.amp.GradScaler("cuda")
    start, best, log = 0, -1.0, []
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)      # our own file
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, log = ck["epoch"] + 1, ck["best"], ck["log"]
        print(f"[{name}] resuming from epoch {start}")
    env = None
    if env_p.exists():
        j = json.load(open(env_p)); env = (j["C0"], j["beta"])
    json.dump(dict(CFG=CFG, seed=seed, fold=fold, lam=lam), open(d / "config.json", "w"), default=str, indent=1)
    loader = make_train_loader(train_data, seed + fold * 1000 + start)
    for ep in range(start, CFG["epochs"]):
        if ep >= S["warmup_epochs"] and env is None and (ep - S["warmup_epochs"]) % 5 == 0:
            if not (ROOT / "results" / f"K_stability_{TAG}.csv").exists():
                k_stability(model, ff)
            env = fit_and_save_env(model, ff, env_p)
            print(f"[{name}] envelope fit at epoch {ep}:", "not possible yet, retrying in 5 epochs" if env is None
                  else f"C0={env[0]:.3f} beta={env[1]:.3f} (frozen)")
        model.train(); t0 = time.time(); torch.cuda.reset_peak_memory_stats()
        ls, lseg, lsg = [], [], []
        surge_on = (ep >= S["warmup_epochs"]) and env is not None
        for batch in loader:
            x, y = batch["image"].to(device), batch["label"].to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x)
            l_seg, main = seg_loss_ds(out, y); loss = l_seg
            if surge_on and lam > 0:
                l_s = surge_loss(main, env); loss = loss + lam * l_s; lsg.append(float(l_s))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
            scaler.step(opt); scaler.update()
            ls.append(float(loss)); lseg.append(float(l_seg))
        sched.step()
        rec = dict(epoch=ep, loss=float(np.mean(ls)), seg=float(np.mean(lseg)), surge=float(np.mean(lsg)) if lsg else 0.0,
                   surge_on=surge_on, epoch_time=time.time() - t0, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9)
        if (ep + 1) % CFG["val_interval"] == 0 or ep + 1 == CFG["epochs"]:
            vd = validate(model, ff["val"]); rec["val_dice"] = vd
            if surge_on and vd > best:
                best = vd; torch.save(model.state_dict(), best_p)
        log.append(rec)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep, best=best, log=log), last)
        print(f"[{name}] ep {ep+1}/{CFG['epochs']} loss {rec['loss']:.4f} seg {rec['seg']:.4f} surge {rec['surge']:.5f} "
              f"{rec['epoch_time']:.0f}s" + (f" | val Dice {rec['val_dice']:.3f}" if "val_dice" in rec else ""))
    json.dump(log, open(d / "log.json", "w"), default=float)
    assert best_p.exists(), ("No checkpoint was selected after SURGE became active: the envelope could not be fitted. "
                             "Lower S['min_env_pairs'] / S['min_pts'] or use smaller radii, then re-run this cell. "
                             "(With S['lam'] = 0.0 the envelope is still fitted but not used.)")
    return log

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()

    for f in CFG["folds_to_train"]:
        train_fold(f, CFG["seed"])


# ================= NOTEBOOK CODE CELL 22 =================

fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for f in CFG["folds_to_train"]:
    lg = ROOT / "checkpoints" / f"E2_{TAG}_f{f}_s{CFG['seed']}" / "log.json"
    if not lg.exists(): continue
    L = pd.DataFrame(json.load(open(lg)))
    ax[0].plot(L.epoch, L.seg, label=f"fold {f} seg loss"); v = L.dropna(subset=["val_dice"]); ax[1].plot(v.epoch, v.val_dice, "o-", label=f"fold {f}")
ax[0].axvline(S["warmup_epochs"], ls="--", c="gray"); ax[0].set_title("training segmentation loss (dashed: SURGE starts)"); ax[0].legend()
ax[1].axvline(S["warmup_epochs"], ls="--", c="gray"); ax[1].set_title("validation lesion Dice (plain inference)"); ax[1].legend()
plt.tight_layout(); plt.savefig(ROOT / "results" / f"learning_curve_{TAG}.png", dpi=130); plt.show()


# ================= NOTEBOOK CODE CELL 24 =================

seed = CFG["seed"]
trained = [f for f in FOLDS if (ROOT / "checkpoints" / f"E2_{TAG}_f{f}_s{seed}" / "best.pt").exists()]
assert trained, "No trained fold found. Run the training cell first."
models = {}
for f in trained:
    m = make_model(); m.load_state_dict(torch.load(ROOT / "checkpoints" / f"E2_{TAG}_f{f}_s{seed}" / "best.pt", map_location=device)); m.eval(); models[f] = m
print("fold models:", trained)
j = json.load(open(ROOT / "envelope" / f"E2_{TAG}_f{trained[0]}_s{seed}.json")); env = (j["C0"], j["beta"])
print("reference envelope (fold %d):" % trained[0], env)

# --- 1) tune the minimum component size on validation (out-of-fold) predictions
store = []
for f in trained:
    for c in tqdm(FOLDS[f]["val"], desc=f"val predictions fold {f}", leave=False):
        x, y = eval_case_tensors(load_case(c))
        probs = infer_probs(models[f], x[None].to(device), tta=True)
        store.append(((probs.argmax(0) == 1).cpu().numpy(), (y[0] > 0).numpy()))
grid = {mv: float(np.nanmean([dice_np(remove_small_np(p, mv), g) for p, g in store])) for mv in CFG["postproc_grid"]}
best_mv = max(grid, key=grid.get)
print("validation Dice by minimum component size (voxels):", {k: round(v, 4) for k, v in grid.items()}, "-> chosen:", best_mv)
del store; gc.collect()

# --- 2) test-set ablation (Dice only) and full metrics
def test_dice(models_list, tta, mv):
    out = []
    for c in files["test"]:
        x, y = eval_case_tensors(load_case(c))
        probs = infer_ensemble(models_list, x[None].to(device), tta)
        out.append(dice_np(remove_small_np((probs.argmax(0) == 1).cpu().numpy(), mv), (y[0] > 0).numpy()))
    return float(np.nanmean(out))
mlist = [models[f] for f in trained]
abl = pd.DataFrame([dict(config="single fold-model, plain" if len(mlist) == 1 else "ensemble, plain", test_dice=test_dice(mlist, False, 0)),
                    dict(config="+ mirror TTA", test_dice=test_dice(mlist, True, 0)),
                    dict(config=f"+ post-processing (min {best_mv} voxels)", test_dice=test_dice(mlist, True, best_mv))])
abl.to_csv(ROOT / "results" / f"test_ablation_{TAG}.csv", index=False)
print("\nTest Dice (mean over cases) by inference configuration:"); print(abl.round(4).to_string(index=False))


# ================= NOTEBOOK CODE CELL 25 =================

out_csv = ROOT / "results" / f"per_volume_test_{TAG}.csv"
rows = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
done = {r["case"] for r in rows}
for c in tqdm([c for c in files["test"] if c["id"] not in done], desc="test"):
    rows.append(eval_case(mlist, c, env, tta=True, min_vox=best_mv)); pd.DataFrame(rows).to_csv(out_csv, index=False)
df = pd.DataFrame(rows)

def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, dtype=float); x = x[~np.isnan(x)]
    if len(x) < 3: return (np.nan, np.nan)
    rng = np.random.RandomState(seed)
    return tuple(np.percentile(x[rng.randint(0, len(x), (n, len(x)))].mean(1), [2.5, 97.5]))

COLS = ["dice", "iou", "precision", "recall", "lesion_f1", "abs_vol_diff_ml", "hd95", "asd", "nsd",
        "ece", "brier", "auroc_roi", "auprc_roi", "auroc_band", "viol_rate", "viol_mag"]
summ = pd.DataFrame({c: (df[c].mean(), df[c].std(), *boot_ci(df[c])) for c in COLS if c in df}, index=["mean", "std", "ci_lo", "ci_hi"]).T
summ.insert(0, "n_cases", len(df)); summ.to_csv(ROOT / "results" / f"summary_test_{TAG}.csv")
print(f"\n=== E2 (DWI+ADC, {len(mlist)} model(s), TTA, post-processing min {best_mv} vox) on the held-out test set ({len(df)} cases; distances in mm) ===")
print(summ.round(4).to_string())

df["size_stratum"] = pd.qcut(df["gt_ml"], 3, labels=["small", "medium", "large"], duplicates="drop")
strata = df.groupby("size_stratum", observed=True)[["gt_ml", "dice", "lesion_f1", "hd95", "ece"]].agg(["mean", "count"]).round(3)
strata.to_csv(ROOT / "results" / f"lesion_size_strata_{TAG}.csv"); print("\nBy reference lesion volume:"); print(strata.to_string())
print("\nlesion-volume Pearson r (pred vs ref):", round(float(np.corrcoef(df.gt_ml, df.pred_ml)[0, 1]), 4) if len(df) > 2 else "n/a")


# ================= NOTEBOOK CODE CELL 27 =================

sel = files["test"][:3]
fig, ax = plt.subplots(len(sel), 5, figsize=(20, 4 * len(sel)), squeeze=False)
for i, c in enumerate(sel):
    x, y = eval_case_tensors(load_case(c)); gt = (y[0] > 0).numpy()
    probs = infer_ensemble(mlist, x[None].to(device), tta=True); pred = remove_small_np((probs.argmax(0) == 1).cpu().numpy(), best_mv); ent = binary_entropy(probs[1]).cpu().numpy()
    z = int(np.argwhere(gt)[:, 2].mean()) if gt.any() else gt.shape[2] // 2
    panels = [("DWI", x[0].numpy()[:, :, z], "gray", {}), ("ADC", x[1].numpy()[:, :, z], "gray", {}), ("reference", gt[:, :, z], "gray", {}),
              ("prediction", pred[:, :, z], "gray", {}), ("entropy", ent[:, :, z], "jet", dict(vmin=0, vmax=1))]
    for a, (t, im, cm, kw) in zip(ax[i], panels):
        a.imshow(np.rot90(im), cmap=cm, **kw); a.set_title(f"{c['id']}: {t}", fontsize=9); a.axis("off")
plt.tight_layout(); plt.savefig(ROOT / "results" / f"qualitative_test_{TAG}.png", dpi=150); plt.show()
print("All outputs are in", ROOT)


TAG = "-".join(CH) + f"_lam{S['lam']:g}_s{CFG['seed']}"
