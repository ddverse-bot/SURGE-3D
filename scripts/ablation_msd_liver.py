
import os, json, time, random, gc, shutil
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
import monai
from monai.apps import download_and_extract
from monai.data import DataLoader, Dataset, list_data_collate
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.networks.nets import UNet
from monai.transforms import (Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
    ScaleIntensityRanged, SpatialPadd, RandCropByLabelClassesd, CastToTyped, RandFlipd, RandAffined,
    RandScaleIntensityd, RandShiftIntensityd, RandGaussianNoised)

assert torch.cuda.is_available(), "CUDA GPU not found - install a CUDA build of PyTorch and check the NVIDIA driver."
torch.backends.cudnn.benchmark = True
device = torch.device("cuda")

# ---- local paths ----
ROOT = Path(__file__).resolve().parents[1]   # repo root (this file lives in scripts/): reuses checkpoints/, splits/, envelope/
TMP = ROOT / "work_ablation"                 # downloaded dataset (~25 GB) + preprocessed cache for this script (git-ignored)
DATA, CACHE = TMP / "data", TMP / "cache"
for d in ["checkpoints", "results", "splits", "envelope"]:
    (ROOT / d).mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)

CFG = dict(
    seeds=[0],
    spacing=2.0, hu_clip=(-100, 250),
    patch=96, num_samples=2, batch_size=1,
    lr=1e-4, epochs=100, val_interval=10, num_workers=0 if os.name == "nt" else 2,
    surge=dict(
        lam=10.0, warmup_epochs=10, tube_w=2, K=1024, K_eval=2048, min_pts=64,
        radii={1: [15., 30., 60.], 2: [5., 10., 20.]},      # mm, per class (liver, tumour)
        quantile=0.95,
        env_mode="area",
    ),
)
S = CFG["surge"]
EVAL_E1 = True          # also evaluate the saved E1 baseline as a reference (inference only)
FORCE_REFIT = False     # True = refit the radius envelope even if envelope/envr_s*.json exists
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
print("monai", monai.__version__, "| GPU:", torch.cuda.get_device_name(0), "| ROOT:", ROOT)

# %%
SEED, EPOCHS = 0, 100
WARMS = [10]; DEFAULT_WARM = 10
LAM, LAM_PLAIN, TAU, GEO_K = 10.0, 0.1, 50.0, 512
QUANT = 0.95
CFG["epochs"] = EPOCHS; S = CFG["surge"]; S["tube_w"], S["K"] = 2, 1024
SENS = ROOT / "ablation"; SENS.mkdir(exist_ok=True)
FULL = dict(radii_idx=(0, 1, 2), dist="euclid", env="area", beta=None, agg="mean", norm=True, loss="surge", env_shuffle=False, K=None, lam=LAM)
VARIANTS = {
    "full": dict(FULL),
    "single_scale": {**FULL, "radii_idx": (1,)},
    "two_scales": {**FULL, "radii_idx": (0, 1)},
    "geodesic": {**FULL, "dist": "geo", "K": GEO_K},
    "radius_env": {**FULL, "env": "radius"},
    "beta0": {**FULL, "beta": 0.0}, "beta1": {**FULL, "beta": 1.0}, "beta2": {**FULL, "beta": 2.0},
    "agg_max": {**FULL, "agg": "max"}, "agg_lse": {**FULL, "agg": "lse"},
    "no_norm": {**FULL, "norm": False},
    "plain_entropy": {**FULL, "loss": "plain", "lam": LAM_PLAIN},
    "shuffled_env": {**FULL, "env_shuffle": True},
}
RUN_VARIANTS = [
    "beta2",
    "agg_max",
    "agg_lse",
    "no_norm",
    "plain_entropy",
    "shuffled_env",
]  # "full" is NOT trained here (it is your E2, evaluated in section 6b); run a subset per session if needed, e.g. ["single_scale", "two_scales"]
print(len(RUN_VARIANTS), "variants to train:", RUN_VARIANTS, "| full = E2 (evaluation only)")

# %% 0. Restore E1 baseline weights

# %%
import glob
import zipfile
need = ROOT / "checkpoints" / f"E1_s{SEED}" / "best.pt"
if need.exists(): print("found", need)
else:
    # optional: put a zip containing E1_s{SEED}/best.pt (and E2_s{SEED}/best.pt, split_*.json) inside ROOT and it is unpacked here
    for z in glob.glob(str(ROOT / "*.zip")): zipfile.ZipFile(z).extractall(ROOT / "_restore")
    for p in (ROOT / "_restore").rglob("*"):
        if not p.is_file(): continue
        if p.name in ("best.pt", "log.json") and p.parent.name.startswith(("E1_s", "E2_s")): dst = ROOT / "checkpoints" / p.parent.name / p.name
        elif p.suffix == ".json" and p.name.startswith("split_"): dst = ROOT / "splits" / p.name
        else: continue
        dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, dst)
    assert need.exists(), f"{need} missing - copy E1_s{SEED}/best.pt to that path (or put a zip containing it in {ROOT})"
E2_ckpt = ROOT / "checkpoints" / f"E2_s{SEED}" / "best.pt"
print("E2 (full model) checkpoint:", "found" if E2_ckpt.exists() else f"MISSING - {E2_ckpt} is needed for the full-model row (copy E2_s{SEED}/best.pt there)")

# %% 1. MSD Task03 Liver (imagesTr + labelsTr, streamed with retry/verification), split, preprocessing, patch sampler

# %%
import tarfile, urllib.request
URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task03_Liver.tar"
TL = DATA / "Task03_Liver"
def build_cases():
    meta = json.load(open(TL / "dataset.json"))
    return [dict(id=Path(t["image"]).name.replace(".nii.gz", ""), image=str(TL / t["image"].replace("./", "")), label=str(TL / t["label"].replace("./", ""))) for t in meta["training"]]
def missing_files():
    try: cs = build_cases()
    except Exception: return ["dataset.json"]
    return [f for c in cs for f in (c["image"], c["label"]) if not (Path(f).exists() and Path(f).stat().st_size > 0)]
def download_msd():
    """Stream the tar and extract only imagesTr / labelsTr / dataset.json (pure Python, works on Windows and Linux)."""
    with urllib.request.urlopen(URL, timeout=60) as resp, tarfile.open(fileobj=resp, mode="r|") as tar, tqdm(unit="file", desc="extracting") as bar:
        for m in tar:
            parts = Path(m.name).parts
            if not m.isfile() or len(parts) < 2 or parts[-1].startswith("._"): continue
            if parts[-2] in ("imagesTr", "labelsTr") or parts[-1] == "dataset.json":
                dst = TL / (parts[-1] if parts[-1] == "dataset.json" else Path(parts[-2]) / parts[-1])
                dst.parent.mkdir(parents=True, exist_ok=True)
                with open(dst, "wb") as fo: shutil.copyfileobj(tar.extractfile(m), fo)
                bar.update(1)
for attempt in range(1, 4):
    if not missing_files(): break
    print(f"download attempt {attempt} (~10-20 min, ~25 GB) ...")
    shutil.rmtree(TL, ignore_errors=True)
    try: download_msd()
    except Exception as e: print("download error:", repr(e))
assert not missing_files(), "MSD download incomplete - check Internet and free disk (needs ~25 GB)"
cases = build_cases(); print(len(cases), "labelled volumes present")

# %%
split_file = ROOT / "splits" / "split_105_13_13.json"
if split_file.exists():
    split = json.load(open(split_file))
else:
    ids = [c["id"] for c in cases]
    perm = np.random.RandomState(42).permutation(len(ids)); ids = [ids[i] for i in perm]
    split = dict(train=sorted(ids[:105]), val=sorted(ids[105:118]), test=sorted(ids[118:131]))
    json.dump(split, open(split_file, "w"), indent=1)
by_id = {c["id"]: c for c in cases}
files = {k: [by_id[i] for i in v] for k, v in split.items()}
print({k: len(v) for k, v in files.items()})

# %%
sp = CFG["spacing"]; lo, hi = CFG["hu_clip"]; P = CFG["patch"]
pre = Compose([
    LoadImaged(keys=["image", "label"], image_only=True),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(keys=["image", "label"], pixdim=(sp, sp, sp), mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys="image", a_min=lo, a_max=hi, b_min=0.0, b_max=1.0, clip=True),
])
for c in tqdm(cases, desc="preprocess"):
    out = CACHE / f"{c['id']}.pt"
    if out.exists(): continue
    d = pre({"image": c["image"], "label": c["label"]})
    torch.save({"image": d["image"].as_tensor().half(), "label": d["label"].as_tensor().to(torch.uint8)}, out)
def load_case(c):
    d = torch.load(CACHE / f"{c['id']}.pt"); return dict(image=d["image"], label=d["label"], id=c["id"])

# %%
train_data = [load_case(c) for c in tqdm(files["train"], desc="load train to RAM")]

# %%
K3 = ["image", "label"]
train_tf = Compose([
    CastToTyped(keys=K3, dtype=(torch.float32, torch.long)),
    SpatialPadd(keys=K3, spatial_size=(P, P, P)),
    RandCropByLabelClassesd(keys=K3, label_key="label", spatial_size=(P, P, P),
                            ratios=[1, 1, 2], num_classes=3, num_samples=CFG["num_samples"]),
    RandFlipd(keys=K3, prob=0.5, spatial_axis=0), RandFlipd(keys=K3, prob=0.5, spatial_axis=1),
    RandFlipd(keys=K3, prob=0.5, spatial_axis=2),
    RandAffined(keys=K3, prob=0.2, rotate_range=(0.17, 0.17, 0.17), scale_range=(0.1, 0.1, 0.1),
                mode=("bilinear", "nearest"), padding_mode="border"),
    RandScaleIntensityd(keys="image", factors=0.1, prob=0.5),
    RandShiftIntensityd(keys="image", offsets=0.1, prob=0.5),
    RandGaussianNoised(keys="image", prob=0.2, std=0.01),
])
train_ds = Dataset(train_data, train_tf)
def make_train_loader(seed):
    train_tf.set_random_state(seed)
    g = torch.Generator(); g.manual_seed(seed)
    return DataLoader(train_ds, batch_size=CFG["batch_size"], shuffle=True, num_workers=CFG["num_workers"],
                      collate_fn=list_data_collate, generator=g, persistent_workers=CFG["num_workers"] > 0)

# %%
def make_model():
    return UNet(spatial_dims=3, in_channels=1, out_channels=3, channels=(16, 32, 64, 128, 256),
                strides=(2, 2, 2, 2), num_res_units=2, norm="instance").to(device)
def load_model(tag, s):
    m = make_model(); m.load_state_dict(torch.load(ROOT / "checkpoints" / f"{tag}_s{s}" / "best.pt", map_location=device)); return m.eval()

seg_loss = DiceCELoss(to_onehot_y=True, softmax=True, lambda_ce=1.0, lambda_dice=1.0)

def binary_entropy(p, eps=1e-7):
    p = p.clamp(eps, 1 - eps)
    return -(p * torch.log(p) + (1 - p) * torch.log(1 - p)) / np.log(2.0)

def multiclass_entropy(probs, eps=1e-7):
    p = probs.clamp_min(eps)
    return -(p * torch.log(p)).sum(0) / np.log(probs.shape[0])

def surface_voxels(mask):
    m = mask[None, None].float()
    eroded = -F.max_pool3d(-m, 3, 1, 1)
    return ((m - eroded) > 0.5)[0, 0]

def surge_terms(p_c, pred_mask, radii, K, spacing=None, mode=None, full=False):
    """
    Per scale: alpha_i (area fraction of patch i), x = r_s / R_c (normalised radius), q_i (uncertainty-mass fraction).
    R_c = sqrt(A_c / 4pi), A_c ~ (#surface voxels) * spacing^2 from the FULL surface (independent of the K sub-sampling;
    the constant voxel-area bias is absorbed by C0). Geometry is detached; q is differentiable w.r.t. p_c.
    """
    spacing = spacing or CFG["spacing"]
    with torch.no_grad():
        idx = surface_voxels(pred_mask).nonzero()
        n = idx.shape[0]
        if n < S["min_pts"]: return None
        Rc = float(np.sqrt(n * spacing ** 2 / (4 * np.pi)))
        if n > K: idx = idx[torch.randperm(n, device=idx.device)[:K]]
        pts = idx.float() * spacing
        Dm = torch.cdist(pts, pts)
        Ns = [(Dm <= r).float() for r in radii]
        alphas = [N.sum(1) / idx.shape[0] for N in Ns]
        xs = [torch.full_like(a, r / Rc) for a, r in zip(alphas, radii)]
    U = binary_entropy(p_c)
    w = S["tube_w"]
    Ubar = F.avg_pool3d(U[None, None], 2 * w + 1, 1, w, count_include_pad=False)[0, 0]
    u = Ubar[idx[:, 0], idx[:, 1], idx[:, 2]]
    tot = u.sum() + 1e-8
    qs = [(N @ u) / tot for N in Ns]
    if full: return alphas, xs, qs
    mode = mode or S.get("env_mode", "area")
    return list(zip(alphas if mode == "area" else xs, qs))

def envelope(x, C0, beta):
    return C0 * x.clamp_min(1e-8).pow(beta)

def surge_loss(logits, env, mode="area"):
    probs = torch.softmax(logits.float(), 1); pred = probs.argmax(1)
    B, total = logits.shape[0], logits.new_zeros(()).float()
    for b in range(B):
        for c in (1, 2):
            terms = surge_terms(probs[b, c], (pred[b] == c).detach(), S["radii"][c], S["K"], mode=mode)
            if terms is None: continue
            C0, beta = env[c]; omega = 1.0 / len(terms)
            for x, q in terms:
                total = total + omega * (torch.relu(q - envelope(x, C0, beta)) ** 2).mean()
    return total / B

# %%
@torch.no_grad()
def infer_probs(model, img):
    with torch.autocast("cuda", dtype=torch.float16):
        logits = sliding_window_inference(img, (P, P, P), 4, model, overlap=0.5, mode="gaussian")
    return torch.softmax(logits.float(), 1)[0]

def dice_t(a, b):
    s = a.sum() + b.sum()
    return float("nan") if (b.sum() == 0) else float(2 * (a & b).sum() / s)

@torch.no_grad()
def validate(model, vfiles):
    model.eval(); dl, dt = [], []
    for c in vfiles:
        d = load_case(c)
        probs = infer_probs(model, d["image"].float()[None].to(device))
        pred, gt = probs.argmax(0), d["label"][0].to(device).long()
        dl.append(dice_t(pred == 1, gt == 1)); dt.append(dice_t(pred == 2, gt == 2))
    return float(np.nanmean(dl)), float(np.nanmean(dt))

def train_model(name, seed, use_surge, env=None, env_mode="area"):
    set_seed(seed)
    d = ROOT / "checkpoints" / name; d.mkdir(parents=True, exist_ok=True)
    last, best_p = d / "last.pt", d / "best.pt"
    model = make_model()
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG["epochs"])
    scaler = torch.amp.GradScaler("cuda")
    start, best, log = 0, -1.0, []
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, log = ck["epoch"] + 1, ck["best"], ck["log"]
        if start >= CFG["epochs"]:
            print(f"[{name}] already trained ({start} epochs) - skipping"); return log
        print(f"[{name}] resuming from epoch {start}")
    json.dump(dict(CFG=CFG, seed=seed, use_surge=use_surge, env_mode=env_mode, env=env), open(d / "config.json", "w"), default=str, indent=1)
    loader = make_train_loader(seed + start)
    for ep in range(start, CFG["epochs"]):
        model.train(); t0 = time.time(); torch.cuda.reset_peak_memory_stats()
        ls, lseg, lsg = [], [], []
        surge_on = use_surge and ep >= S["warmup_epochs"]
        for batch in loader:
            x, y = batch["image"].to(device), batch["label"].to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(x)
            l_seg = seg_loss(logits.float(), y); loss = l_seg
            if surge_on:
                l_s = surge_loss(logits, env, env_mode); loss = loss + S["lam"] * l_s; lsg.append(float(l_s))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            ls.append(float(loss)); lseg.append(float(l_seg))
        sched.step()
        rec = dict(epoch=ep, loss=float(np.mean(ls)), seg=float(np.mean(lseg)), surge=float(np.mean(lsg)) if lsg else 0.0,
                   epoch_time=time.time() - t0, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9)
        if (ep + 1) % CFG["val_interval"] == 0 or ep + 1 == CFG["epochs"]:
            vl, vt = validate(model, files["val"])
            rec.update(val_liver=vl, val_tumour=vt, val_mean=float(np.nanmean([vl, vt])))
            if rec["val_mean"] > best:
                best = rec["val_mean"]; torch.save(model.state_dict(), best_p)
        log.append(rec)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        epoch=ep, best=best, log=log), last)
        print(f"[{name}] ep {ep+1}/{CFG['epochs']} loss {rec['loss']:.4f} seg {rec['seg']:.4f} "
              f"surge {rec['surge']:.5f} {rec['epoch_time']:.0f}s" +
              (f" | val liver {rec['val_liver']:.3f} tumour {rec['val_tumour']:.3f}" if "val_mean" in rec else ""))
    json.dump(log, open(d / "log.json", "w"), default=float)
    return log

# %%
from scipy.ndimage import distance_transform_edt, binary_erosion
from sklearn.metrics import roc_auc_score, average_precision_score

def surf_metrics(pred, gt, spacing, tol=2.0):
    if pred.sum() == 0 or gt.sum() == 0: return dict(hd95=np.nan, asd=np.nan, nsd=np.nan)
    u = np.argwhere(pred | gt); mn, mx = np.maximum(u.min(0) - 3, 0), u.max(0) + 4
    sl = tuple(slice(a, b) for a, b in zip(mn, mx))
    a, b = pred[sl], gt[sl]
    sa, sb = a & ~binary_erosion(a, border_value=1), b & ~binary_erosion(b, border_value=1)
    d_ab = distance_transform_edt(~sb, sampling=spacing)[sa]
    d_ba = distance_transform_edt(~sa, sampling=spacing)[sb]
    both = np.concatenate([d_ab, d_ba])
    return dict(hd95=float(np.percentile(both, 95)), asd=float(both.mean()),
                nsd=float(((d_ab <= tol).sum() + (d_ba <= tol).sum()) / len(both)))

def ece_brier(p, y, nb=15):
    idx = (p * nb).clamp(max=nb - 1e-4).long()
    sp_ = torch.bincount(idx, weights=p, minlength=nb); sy = torch.bincount(idx, weights=y, minlength=nb)
    return float((sp_ - sy).abs().sum() / p.numel()), float(((p - y) ** 2).mean())

def det_metrics(U, E, m, tag, nmax=1_000_000):
    u, e = U[m], E[m].float()
    if u.numel() > nmax:
        sel = torch.randperm(u.numel(), device=u.device)[:nmax]; u, e = u[sel], e[sel]
    u, e = u.cpu().numpy(), e.cpu().numpy()
    if e.sum() == 0 or e.sum() == len(e): return {f"auroc_{tag}": np.nan, f"auprc_{tag}": np.nan}
    return {f"auroc_{tag}": roc_auc_score(e, u), f"auprc_{tag}": average_precision_score(e, u)}

def geometry_metrics(r, prefix, p_c, mask, cl, envA, envR):
    full = surge_terms(p_c, mask, S["radii"][cl], S["K_eval"], full=True)
    if full is None: return
    al, xr, qs = full
    for k, q in enumerate(qs): r[f"rho_{prefix}_s{k}"] = float(q.max())
    for mname, vals, env in (("area", al, envA), ("radius", xr, envR)):
        if cl not in env: continue
        C0, beta = env[cl]
        r[f"viol_rate_{prefix}_{mname}"] = float(np.mean([float((q > envelope(v, C0, beta)).float().mean()) for v, q in zip(vals, qs)]))
        r[f"viol_mag_{prefix}_{mname}"] = float(np.mean([float(torch.relu(q - envelope(v, C0, beta)).mean()) for v, q in zip(vals, qs)]))

@torch.no_grad()
def eval_case(model, c, envA, envR):
    d = load_case(c); img = d["image"].float()[None].to(device); gt = d["label"][0].to(device).long()
    torch.cuda.synchronize(); t0 = time.time()
    probs = infer_probs(model, img); torch.cuda.synchronize(); t_inf = time.time() - t0
    pred = probs.argmax(0); r = dict(case=c["id"], inference_s=t_inf)
    for name, (a, b) in dict(liver=(pred == 1, gt == 1), tumour=(pred == 2, gt == 2), organ=(pred > 0, gt > 0)).items():
        r[f"dice_{name}"] = dice_t(a, b)
        den = float((a | b).sum()); r[f"iou_{name}"] = float((a & b).sum()) / den if b.sum() > 0 else np.nan
        r.update({f"{k}_{name}": v for k, v in surf_metrics(a.cpu().numpy(), b.cpu().numpy(), CFG["spacing"]).items()})
    roi = F.max_pool3d(((pred > 0) | (gt > 0))[None, None].float(), 11, 1, 5)[0, 0] > 0
    for cl, nm in ((1, "liver"), (2, "tumour")):
        r[f"ece_{nm}"], r[f"brier_{nm}"] = ece_brier(probs[cl][roi], (gt == cl)[roi].float())
    U, E = multiclass_entropy(probs), (pred != gt)
    band = F.max_pool3d(surface_voxels(pred > 0)[None, None].float(), 7, 1, 3)[0, 0] > 0
    r.update(det_metrics(U, E, roi, "roi")); r.update(det_metrics(U, E, band, "band"))
    torch.manual_seed(0)
    for cl, nm in ((1, "liver"), (2, "tumour")):
        geometry_metrics(r, nm, probs[cl], pred == cl, cl, envA, envR)
    return r

# %%
def run_epoch(model, opt, scaler, loader, env=None, lam=0.0):
    model.train(); ls, lsg = [], []
    for batch in loader:
        x, y = batch["image"].to(device), batch["label"].to(device)
        with torch.autocast("cuda", dtype=torch.float16): logits = model(x)
        l_seg = seg_loss(logits.float(), y); loss = l_seg
        if env is not None: l_s = surge_loss(logits, env, "area"); loss = loss + lam * l_s; lsg.append(float(l_s))
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); ls.append(float(loss))
    return float(np.mean(ls)), (float(np.mean(lsg)) if lsg else 0.0)

def new_training_state():
    model = make_model(); opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=1e-5)
    return model, opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS), torch.amp.GradScaler("cuda")

def train_shared_warmup():
    wd = SENS / "warm"; wd.mkdir(exist_ok=True); ckpts = {w: wd / f"warm_{w}.pt" for w in WARMS}
    if all(p.exists() for p in ckpts.values()): print("shared warm-up already done:", [p.name for p in ckpts.values()]); return
    set_seed(SEED); model, opt, sched, scaler = new_training_state(); start, last = 0, wd / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False); model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"]); start = ck["epoch"] + 1
        print("resuming shared warm-up from epoch", start)
    loader = make_train_loader(SEED + start)
    for ep in range(start, max(WARMS)):
        t0 = time.time(); l, _ = run_epoch(model, opt, scaler, loader); sched.step()
        state = dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(), epoch=ep)
        torch.save(state, last)
        if ep + 1 in ckpts and not ckpts[ep + 1].exists(): torch.save(state, ckpts[ep + 1])
        print(f"[shared warm-up] ep {ep+1}/{max(WARMS)} loss {l:.4f} {time.time()-t0:.0f}s")
train_shared_warmup()

# %%
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
QN_REF = 1e4                       # constant used only by the "no mass normalisation" variant

def surface_graph(surf, spacing):
    """26-connected graph over the predicted-surface voxels; edge weight = Euclidean voxel-centre distance in mm."""
    shape = tuple(surf.shape); n = int(surf.sum()); ids = torch.full(shape, -1, dtype=torch.int32, device=surf.device)
    ids[surf] = torch.arange(n, dtype=torch.int32, device=surf.device)
    rows, cols, w = [], [], []
    for off in [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) > (0, 0, 0)]:
        sa = tuple(slice(max(0, -o), s - max(0, o)) for o, s in zip(off, shape)); sb = tuple(slice(max(0, o), s - max(0, -o)) for o, s in zip(off, shape))
        a, b = ids[sa], ids[sb]; m = (a >= 0) & (b >= 0); k = int(m.sum())
        if k: rows.append(a[m]); cols.append(b[m]); w.append(torch.full((k,), spacing * float(np.linalg.norm(off)), device=surf.device))
    r, c, wt = torch.cat(rows).cpu().numpy(), torch.cat(cols).cpu().numpy(), torch.cat(w).cpu().numpy()
    return csr_matrix((wt, (r, c)), shape=(n, n))

def geodesic_matrix(surf, sel, rmax, spacing):
    G = surface_graph(surf, spacing); src = sel.cpu().numpy(); out = np.full((len(src), len(src)), np.inf, dtype=np.float32)
    for i0 in range(0, len(src), 128):
        d = dijkstra(G, directed=False, indices=src[i0:i0 + 128], limit=rmax); out[i0:i0 + 128] = d[:, src]
    return torch.from_numpy(out).to(device)

def surge_terms_abl(p_c, pred_mask, cl, est, K):
    """-> list over selected scales of (alpha, x=r/Rc, q); q is the mass fraction (norm=True) or raw mass / QN_REF (norm=False). None if surface too small."""
    spacing = CFG["spacing"]; radii = [S["radii"][cl][i] for i in est["radii_idx"]]
    with torch.no_grad():
        surf = surface_voxels(pred_mask); idx = surf.nonzero(); n = idx.shape[0]
        if n < S["min_pts"]: return None
        Rc = float(np.sqrt(n * spacing ** 2 / (4 * np.pi)))
        sel = torch.randperm(n, device=idx.device)[:K] if n > K else torch.arange(n, device=idx.device); pidx = idx[sel]; Kc = len(sel)
        if est["dist"] == "euclid": pts = pidx.float() * spacing; Dm = torch.cdist(pts, pts)
        else: Dm = geodesic_matrix(surf, sel, max(radii), spacing)
        Ns = [(Dm <= r).float() for r in radii]; alphas = [N.sum(1) / Kc for N in Ns]; xs = [torch.full_like(a, r / Rc) for a, r in zip(alphas, radii)]
    U = binary_entropy(p_c); w = S["tube_w"]
    Ubar = F.avg_pool3d(U[None, None], 2 * w + 1, 1, w, count_include_pad=False)[0, 0]; u = Ubar[pidx[:, 0], pidx[:, 1], pidx[:, 2]]
    if est["norm"]: tot = u.sum() + 1e-8; qs = [(N @ u) / tot for N in Ns]
    else: qs = [(N @ u) * (n / Kc) / QN_REF for N in Ns]
    return list(zip(alphas, xs, qs))

def aggregate(v, vc):
    if vc["agg"] == "mean": return (v ** 2).mean()
    if vc["agg"] == "max": return v.max() ** 2
    return ((torch.logsumexp(TAU * v, 0) - float(np.log(len(v)))) / TAU) ** 2

def plain_entropy_loss(logits):
    probs = torch.softmax(logits.float(), 1); pred = probs.argmax(1); tot, cnt = logits.new_zeros(()).float(), 0
    w = S["tube_w"]
    for b in range(logits.shape[0]):
        for c in (1, 2):
            surf = surface_voxels((pred[b] == c).detach())
            if int(surf.sum()) < S["min_pts"]: continue
            Ubar = F.avg_pool3d(binary_entropy(probs[b, c])[None, None], 2 * w + 1, 1, w, count_include_pad=False)[0, 0]; tot = tot + Ubar[surf].mean(); cnt += 1
    return tot / max(cnt, 1)

def surge_loss_abl(logits, env, vc):
    if vc["loss"] == "plain": return plain_entropy_loss(logits)
    probs = torch.softmax(logits.float(), 1); pred = probs.argmax(1); B, total = logits.shape[0], logits.new_zeros(()).float()
    est = dict(radii_idx=vc["radii_idx"], dist=vc["dist"], norm=vc["norm"]); K = vc["K"] or S["K"]
    for b in range(B):
        for c in (1, 2):
            terms = surge_terms_abl(probs[b, c], (pred[b] == c).detach(), c, est, K)
            if terms is None: continue
            C0, beta = env[c]; omega = 1.0 / len(terms)
            for alpha, x, q in terms:
                xv = alpha if vc["env"] == "area" else x
                if vc["env_shuffle"]: xv = xv[torch.randperm(len(xv), device=xv.device)]
                total = total + omega * aggregate(torch.relu(q - envelope(xv, C0, beta)), vc)
    return total / B

# %% 5. Envelopes for every variant, fitted from the baseline E1 (inference only) and frozen

# %%
def est_key(vc): return (tuple(vc["radii_idx"]), vc["dist"], vc["norm"], vc["K"] or S["K"])
def collect_pairs_abl(model, cfiles, vc, n_patches=4):
    est = dict(radii_idx=vc["radii_idx"], dist=vc["dist"], norm=vc["norm"]); K = vc["K"] or S["K"]
    crop = Compose([CastToTyped(keys=K3, dtype=(torch.float32, torch.long)), SpatialPadd(keys=K3, spatial_size=(P, P, P)),
                    RandCropByLabelClassesd(keys=K3, label_key="label", spatial_size=(P, P, P), ratios=[1, 1, 2], num_classes=3, num_samples=n_patches)])
    crop.set_random_state(123); out = {1: ([], [], []), 2: ([], [], [])}; model.eval()
    for c in tqdm(cfiles, desc=f"pairs {est_key(vc)}"):
        for pch in crop(load_case(c)):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16): logits = model(pch["image"][None].to(device))
            probs = torch.softmax(logits.float(), 1)[0]; pred = probs.argmax(0)
            for cl in (1, 2):
                with torch.no_grad(): terms = surge_terms_abl(probs[cl], pred == cl, cl, est, K)
                if terms is None: continue
                for a, x, q in terms: out[cl][0].append(a.cpu()); out[cl][1].append(x.cpu()); out[cl][2].append(q.cpu())
    return {cl: tuple(torch.cat(v).numpy() for v in vs) for cl, vs in out.items() if vs[0]}

def fit_env2(x, q, quantile, cap=True, nbins=10):
    lx = np.log(np.clip(x, 1e-8, None)); edges = np.linspace(lx.min(), lx.max() + 1e-9, nbins + 1); xs, ys = [], []
    for i in range(nbins):
        sel = (lx >= edges[i]) & (lx < edges[i + 1])
        if sel.sum() >= 20: xs.append(lx[sel].mean()); ys.append(np.log(np.quantile(q[sel], quantile) + 1e-8))
    if len(xs) < 3: return (1.0, 1.0)
    beta, logC = np.polyfit(xs, ys, 1); C0 = float(np.exp(logC)); return (min(C0, 1.0) if cap else C0, float(np.clip(beta, 0.05, 3.0)))

def variant_env(vc, pairs):
    env = {}
    for cl, (a, x, q) in pairs.items():
        use = a if vc["env"] == "area" else x
        if vc["beta"] is not None: env[cl] = (float(np.quantile(q / np.clip(use, 1e-8, None) ** vc["beta"], QUANT)), vc["beta"])
        else: env[cl] = fit_env2(use, q, QUANT, cap=vc["norm"])
    return env

m1 = load_model("E1", SEED); PAIRS, ENVS = {}, {}
for name in RUN_VARIANTS + ["full"]:
    vc = VARIANTS[name]
    if vc["loss"] == "plain": continue
    key = est_key(vc)
    if key not in PAIRS:
        S["K"] = vc["K"] or 1024
        try: PAIRS[key] = collect_pairs_abl(m1, files["train"][:30] + files["val"], vc)
        finally: S["K"] = 1024
    ENVS[name] = variant_env(vc, PAIRS[key])
for n_, e in ENVS.items(): print(f"{n_:14s}", {cl: tuple(round(x, 3) for x in p) for cl, p in e.items()})
ENV_REF = ENVS["full"]                                 # reference envelope for the common violation-rate column
json.dump({n_: {str(c): list(p) for c, p in e.items()} for n_, e in ENVS.items()}, open(SENS / "envelopes.json", "w"))
del m1; torch.cuda.empty_cache()

# %% 6. Train every variant from the shared warm-up checkpoint and evaluate (reference estimator and envelope)

# %%
def run_epoch_abl(model, opt, scaler, loader, vc, env):
    model.train(); ls, lsg = [], []
    for batch in loader:
        x, y = batch["image"].to(device), batch["label"].to(device)
        with torch.autocast("cuda", dtype=torch.float16): logits = model(x)
        l_seg = seg_loss(logits.float(), y); l_s = surge_loss_abl(logits, env, vc); loss = l_seg + vc["lam"] * l_s
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); ls.append(float(loss)); lsg.append(float(l_s))
    return float(np.mean(ls)), float(np.mean(lsg))

def evaluate_variant(model):
    S["tube_w"], S["K"] = 2, 1024                          # reference estimator for every variant
    rows = [eval_case(model, c, ENV_REF, {}) for c in files["test"]]; df = pd.DataFrame(rows)
    keep = ["dice_liver", "dice_tumour", "hd95_liver", "hd95_tumour", "ece_liver", "ece_tumour", "viol_rate_liver_area", "viol_rate_tumour_area"]
    return {k: float(np.nanmean(df[k])) for k in keep if k in df.columns}

def run_variant(name):
    vc = VARIANTS[name]; d = SENS / name; d.mkdir(exist_ok=True); res_f = d / "result.json"
    if res_f.exists(): return json.load(open(res_f))
    env = ENVS.get(name); model, opt, sched, scaler = new_training_state(); last, best_p = d / "last.pt", d / "best.pt"; best, log = -1.0, []
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False); start, best, log = ck["epoch"] + 1, ck["best"], ck["log"]; print(f"[{name}] resuming from epoch {start}")
    else:
        ck = torch.load(SENS / "warm" / f"warm_{DEFAULT_WARM}.pt", map_location=device, weights_only=False); start = ck["epoch"] + 1
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
    loader = make_train_loader(SEED + start); S["K"] = 1024; S["tube_w"] = 2
    for ep in range(start, EPOCHS):
        t0 = time.time(); l, ls = run_epoch_abl(model, opt, scaler, loader, vc, env); sched.step(); rec = dict(epoch=ep, loss=l, surge=ls, epoch_time=time.time() - t0)
        if (ep + 1) % CFG["val_interval"] == 0 or ep + 1 == EPOCHS:
            vl, vt = validate(model, files["val"]); rec.update(val_liver=vl, val_tumour=vt, val_mean=float(np.nanmean([vl, vt])))
            if rec["val_mean"] > best: best = rec["val_mean"]; torch.save(model.state_dict(), best_p)
        log.append(rec); torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(), epoch=ep, best=best, log=log), last)
        print(f"[{name}] ep {ep+1}/{EPOCHS} loss {l:.4f} reg {ls:.5f} {rec['epoch_time']:.0f}s" + (f" | val {rec['val_mean']:.3f}" if "val_mean" in rec else ""))
    model.load_state_dict(torch.load(best_p, map_location=device)); model.eval()
    out = dict(variant=name, best_val=best, train_time_min=sum(r["epoch_time"] for r in log) / 60, **evaluate_variant(model))
    json.dump(out, open(res_f, "w")); del model; torch.cuda.empty_cache(); return out

RESULTS = {}
for name in RUN_VARIANTS:
    RESULTS[name] = run_variant(name); print("==>", name, {k: round(x, 4) for k, x in RESULTS[name].items() if isinstance(x, float)})

# %%
def eval_full_from_E2():
    d = SENS / "full"; d.mkdir(exist_ok=True); res_f = d / "result.json"
    if res_f.exists(): print("full: using cached", res_f); return json.load(open(res_f))
    ck = ROOT / "checkpoints" / f"E2_s{SEED}" / "best.pt"
    assert ck.exists(), f"{ck} missing - the full model is your E2; put E2_s{SEED}/best.pt in Drive (no training happens here)"
    model = load_model("E2", SEED); out = dict(variant="full", source="E2 checkpoint (evaluated, not retrained)", **evaluate_variant(model))
    json.dump(out, open(res_f, "w")); del model; torch.cuda.empty_cache(); return out

RESULTS["full"] = eval_full_from_E2()
print("==> full (E2)", {k: round(x, 4) for k, x in RESULTS["full"].items() if isinstance(x, float)})

# %%
RESULTS = {n: json.load(open(SENS / n / "result.json")) for n in VARIANTS if (SENS / n / "result.json").exists()}
assert "full" in RESULTS, "run section 6b first (full model = E2 evaluation; it is the reference for the deltas)"
rad = S["radii"][1]
LABELS = {"full": "Full model (area envelope)", "single_scale": f"Single scale ($r={rad[1]:g}$\\,mm)", "two_scales": f"Two scales ($r={rad[0]:g},{rad[1]:g}$\\,mm)",
          "geodesic": "Geodesic instead of Euclidean patches", "radius_env": r"Radius envelope $C_0(r_s/R_c)^{\gamma}$", "beta0": r"Fixed exponent $\beta=0$", "beta1": r"Fixed exponent $\beta=1$",
          "beta2": r"Fixed exponent $\beta=2$", "agg_max": "Hard max over patches (instead of mean)", "agg_lse": rf"Log-sum-exp smooth max over patches ($\tau={TAU:g}$)",
          "no_norm": "No uncertainty-mass normalisation", "plain_entropy": "Control: plain boundary-entropy penalty", "shuffled_env": "Control: shuffled envelope"}
def tab(cls):
    F_ = RESULTS["full"]; rows = []
    for n in VARIANTS:
        if n not in RESULTS: continue
        r = RESULTS[n]
        rows.append(dict(variant=n, label=LABELS[n], dDice=r[f"dice_{cls}"] - F_[f"dice_{cls}"], dHD95=r[f"hd95_{cls}"] - F_[f"hd95_{cls}"], dECE=r[f"ece_{cls}"] - F_[f"ece_{cls}"],
                         viol_pct=100 * r.get(f"viol_rate_{cls}_area", np.nan), dice=r[f"dice_{cls}"], hd95=r[f"hd95_{cls}"], ece=r[f"ece_{cls}"]))
    return pd.DataFrame(rows)
pd.set_option("display.width", 220)
for cls in ("liver", "tumour"):
    t = tab(cls); t.to_csv(SENS / f"table4_ablation_{cls}.csv", index=False); print(f"\n===== {cls} ====="); print(t.round(4).to_string())
    sgn = lambda x, p: ("0" if abs(x) < 10 ** (-p) / 2 else f"{x:+.{p}f}")
    L = [r"\begin{table}[t]", r"\centering", rf"\caption{{Ablation of the \textsc{{surge}} regulariser (MSD Liver CT, {cls} class, in-domain). $\Delta$ is relative to the full model (area envelope, three scales, Euclidean patches, fitted exponent, mean-of-hinge aggregation). Viol.\ rate (\%) is measured under the common reference envelope. The last two rows are controls. Single seed and split.}}",
         rf"\label{{tab:ablation_{cls}}}", r"\begin{tabular}{l c c c c}", r"\toprule", r"Variant & $\Delta$Dice \up & $\Delta$HD95 \dn & $\Delta$ECE \dn & Viol.\ rate (\%) \dn \\", r"\midrule"]
    for _, r in t.iterrows():
        if r.variant == "plain_entropy": L.append(r"\midrule")
        L.append(f"{r.label} & {'0' if r.variant == 'full' else sgn(r.dDice, 3)} & {'0' if r.variant == 'full' else sgn(r.dHD95, 2)} & {'0' if r.variant == 'full' else sgn(r.dECE, 3)} & {r.viol_pct:.1f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]; (SENS / f"table4_{cls}.tex").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))