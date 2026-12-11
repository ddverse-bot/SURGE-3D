#!/usr/bin/env python
"""
RandConv baseline for 3D segmentation (re-implementation of Xu et al., "Robust and Generalizable
Visual Representation Learning via Random Convolutions", ICLR 2021, Algorithm 1) -- single-source
domain generalisation: train on MSD Task03 Liver CT, test on AMOS CT, AMOS MRI and FDG-PET.

Put this file in  SURGE-3D/scripts/  and run from the repo root:

    python scripts/randconv_baseline.py selftest                      # CPU sanity checks, no data needed
    python scripts/randconv_baseline.py train --seed 0                # RC_mix 1-7, lambda=10 (paper default)
    python scripts/randconv_baseline.py train --seed 0 --variant img  # RC_img 1-7, p=0.5, lambda=10
    python scripts/randconv_baseline.py eval  --seeds 0 1 2 3 --sets amos_ct amos_mri pet pet_ct   # needs download-amos + pet-prepare

What follows the paper (Alg. 1 and Sec. 3.2):
  * a randomly-weighted convolution with C_out = C_in is applied to the INPUT during training only;
  * filter size k ~ U{1,3,5,7} (multi-scale 1-7), weights ~ N(0, 1/(C_in * k^3)) (the 3D version of
    N(0, 1/(C_in k^2)) -- He initialisation without the ReLU gain), fresh weights for every image;
  * RC_mix : output = a*I + (1-a)*(I*Theta), a ~ U(0,1);   RC_img : output = I*Theta, original kept with prob. p;
  * consistency loss: three augmented views of the same image, lambda * sum_j KL(y_j || mean_j y_j),
    applied per voxel; the task loss (Dice+CE) is computed on the first view. lambda = 10.

Deliberate adaptations to 3D segmentation (documented, not in the paper):
  * The paper assumes whitened inputs. Our input is a [0,1] windowed CT patch, so each patch is
    z-scored, convolved, and mapped back with its own mean/std (--no-standardize switches this off).
  * KL is averaged over voxels and batch; the paper's classifier has one prediction per image.
  * The paper's Alg. 1 writes lambda twice (L_cons = lambda*sum KL, L = L_task + lambda*L_cons); we use a
    single lambda, as in the text of Sec. 3.2.
  * Network, data, optimiser, schedule and patch sampling are copied from the SURGE-3D settings so that
    RandConv is a like-for-like baseline (3D U-Net 4.81M params, AdamW 1e-4, cosine, 100 epochs, fp16).
"""
import argparse, json, os, random, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from scipy.ndimage import distance_transform_edt, binary_erosion
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]          # repo root (this file lives in scripts/)
SPACING, HU = 2.0, (-100, 250)
PATCH, NUM_SAMPLES = 96, 2
KS_DEFAULT = (1, 3, 5, 7)


# ============================================================================== RandConv layer
class RandConv3d(nn.Module):
    """Random-convolution augmentation (Alg. 1). Identity in eval mode.

    x: (B, C, D, H, W). Every sample gets its own filter size, weights and mixing coefficient.
    mix=True  -> RC_mix : a*x + (1-a)*conv(x),  a ~ U(0,1)
    mix=False -> RC_img : conv(x), but the original x is returned with probability p_orig
    """
    def __init__(self, kernel_sizes=KS_DEFAULT, mix=True, p_orig=0.5, standardize=True, clamp=None):
        super().__init__()
        self.kernel_sizes, self.mix, self.p_orig = tuple(kernel_sizes), mix, p_orig
        self.standardize, self.clamp = standardize, clamp

    @staticmethod
    def sample_weight(k, c, device="cpu", dtype=torch.float32):
        std = 1.0 / (c * k ** 3) ** 0.5                       # N(0, 1/(C_in k^3))
        return torch.randn(c, c, k, k, k, device=device, dtype=dtype) * std

    def augment_one(self, x):                                  # x: (1, C, D, H, W)
        if (not self.mix) and float(torch.rand(1)) < self.p_orig:
            return x
        k = self.kernel_sizes[int(torch.randint(len(self.kernel_sizes), (1,)))]
        c = x.shape[1]
        if self.standardize:
            m = x.mean(dim=(2, 3, 4), keepdim=True); s = x.std(dim=(2, 3, 4), keepdim=True).clamp_min(1e-6)
            z = (x - m) / s
        else:
            z = x
        y = F.conv3d(z, self.sample_weight(k, c, x.device, x.dtype), padding=k // 2)
        if self.standardize:
            y = y * s + m
        if self.mix:
            a = float(torch.rand(1))
            y = a * x + (1.0 - a) * y
        if self.clamp is not None:
            y = y.clamp(*self.clamp)
        return y

    @torch.no_grad()
    def forward(self, x):
        if not self.training:
            return x
        return torch.cat([self.augment_one(x[i:i + 1]) for i in range(x.shape[0])], 0)


def consistency_kl(logits_list):
    """sum_j KL(p_j || p_mean), p_j = softmax(logits_j); mean over voxels and batch (paper Sec. 3.2)."""
    logp = [F.log_softmax(l.float(), 1) for l in logits_list]
    p_mean = torch.stack([lp.exp() for lp in logp]).mean(0)
    log_mean = p_mean.clamp_min(1e-8).log()
    return sum((lp.exp() * (lp - log_mean)).sum(1).mean() for lp in logp)


def selftest():
    torch.manual_seed(0)
    for k in KS_DEFAULT:                                       # weight std == 1/sqrt(C*k^3)
        w = torch.cat([RandConv3d.sample_weight(k, 1).flatten() for _ in range(600)])
        assert abs(float(w.std()) * (k ** 3) ** 0.5 - 1) < 0.15, k
    x = torch.rand(2, 1, 20, 20, 20)
    rc = RandConv3d(mix=True).train()
    y = rc(x); assert y.shape == x.shape and torch.isfinite(y).all() and not torch.equal(x, y)
    assert torch.equal(rc.eval()(x), x)                        # identity at test time
    assert torch.equal(RandConv3d(mix=False, p_orig=1.0).train()(x), x)   # RC_img keeps original with prob p
    assert not torch.equal(RandConv3d(mix=False, p_orig=0.0).train()(x), x)
    for k in KS_DEFAULT:                                       # every kernel size keeps the spatial shape
        r = RandConv3d(kernel_sizes=(k,), mix=False, p_orig=0.0).train(); assert r(x).shape == x.shape
    l = torch.randn(2, 3, 8, 8, 8)
    assert float(consistency_kl([l, l, l])) < 1e-6
    assert float(consistency_kl([l, torch.randn_like(l), torch.randn_like(l)])) > 1e-3
    print("selftest OK")


# ============================================================================== data / model (SURGE-3D settings)
def get_monai():
    import monai
    from monai.data import DataLoader, Dataset, list_data_collate
    from monai.inferers import sliding_window_inference
    from monai.losses import DiceCELoss
    from monai.networks.nets import UNet
    from monai import transforms as T
    return monai, DataLoader, Dataset, list_data_collate, sliding_window_inference, DiceCELoss, UNet, T


def device_cuda():
    assert torch.cuda.is_available(), "CUDA GPU not found - install a CUDA build of PyTorch / check the driver."
    torch.backends.cudnn.benchmark = True
    return torch.device("cuda")


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def make_model(device):
    UNet = get_monai()[6]
    return UNet(spatial_dims=3, in_channels=1, out_channels=3, channels=(16, 32, 64, 128, 256),
                strides=(2, 2, 2, 2), num_res_units=2, norm="instance").to(device)


def find_msd_root(arg):
    cands = [Path(arg)] if arg else [ROOT / "data" / "Task03_Liver", ROOT / "work_ablation" / "data" / "Task03_Liver"]
    for c in cands:
        if (c / "dataset.json").exists():
            return c
    raise FileNotFoundError(f"dataset.json not found in {[str(c) for c in cands]}; pass --msd-root or run "
                            f"`python -m surge3d.cli download-msd`")


def msd_cases(root):
    meta = json.load(open(root / "dataset.json"))
    return [dict(id=Path(t["image"]).name.replace(".nii.gz", ""), image=str(root / t["image"].replace("./", "")),
                 label=str(root / t["label"].replace("./", ""))) for t in meta["training"]]


def msd_split(cases):
    f = ROOT / "splits" / "split_105_13_13.json"
    if f.exists():
        sp = json.load(open(f))
        sp = {k: [v["id"] if isinstance(v, dict) else v for v in sp[k]] for k in ("train", "val", "test")}
    else:                                                       # same recipe as the repo: RandomState(42)
        ids = [c["id"] for c in cases]; perm = np.random.RandomState(42).permutation(len(ids)); ids = [ids[i] for i in perm]
        sp = dict(train=sorted(ids[:105]), val=sorted(ids[105:118]), test=sorted(ids[118:131]))
        f.parent.mkdir(parents=True, exist_ok=True); json.dump(sp, open(f, "w"), indent=1)
    by_id = {c["id"]: c for c in cases}
    return {k: [by_id[i] for i in v] for k, v in sp.items()}


def make_pre(modality):
    _, _, _, _, _, _, _, T = get_monai(); K = ["image", "label"]
    if modality == "ct":
        inten = T.ScaleIntensityRanged(keys="image", a_min=HU[0], a_max=HU[1], b_min=0.0, b_max=1.0, clip=True)
    else:                                                       # MRI / PET: no HU -> percentile normalisation (0.5-99.5 %)
        inten = T.ScaleIntensityRangePercentilesd(keys="image", lower=0.5, upper=99.5, b_min=0.0, b_max=1.0, clip=True)
    return T.Compose([T.LoadImaged(keys=K, image_only=True), T.EnsureChannelFirstd(keys=K),
                      T.Orientationd(keys=K, axcodes="RAS"),
                      T.Spacingd(keys=K, pixdim=(SPACING,) * 3, mode=("bilinear", "nearest")), inten])


def build_cache(cases, cache):
    cache.mkdir(parents=True, exist_ok=True); pre = make_pre("ct")
    for c in tqdm(cases, desc="preprocess (CT 2 mm cache)"):
        out = cache / f"{c['id']}.pt"
        if out.exists():
            continue
        d = pre({"image": c["image"], "label": c["label"]})
        torch.save({"image": d["image"].as_tensor().half(), "label": d["label"].as_tensor().to(torch.uint8)}, out)


def load_case(cache, c):
    d = torch.load(cache / f"{c['id']}.pt"); return dict(image=d["image"], label=d["label"], id=c["id"])


# ============================================================================== training
def dice_t(a, b):
    return float("nan") if b.sum() == 0 else float(2 * (a & b).sum() / (a.sum() + b.sum()))


@torch.no_grad()
def infer_probs(model, img, device):
    swi = get_monai()[4]
    with torch.autocast("cuda", dtype=torch.float16):
        logits = swi(img, (PATCH,) * 3, 4, model, overlap=0.5, mode="gaussian")
    return torch.softmax(logits.float(), 1)[0]


@torch.no_grad()
def validate(model, cache, vfiles, device):
    model.eval(); dl, dt = [], []
    for c in vfiles:
        d = load_case(cache, c); probs = infer_probs(model, d["image"].float()[None].to(device), device)
        pred, gt = probs.argmax(0), d["label"][0].to(device).long()
        dl.append(dice_t(pred == 1, gt == 1)); dt.append(dice_t(pred == 2, gt == 2))
    return float(np.nanmean(dl)), float(np.nanmean(dt))


def train(a):
    device = device_cuda(); set_seed(a.seed)
    _, DataLoader, Dataset, collate, _, DiceCELoss, _, T = get_monai()
    root = find_msd_root(a.msd_root); cases = msd_cases(root); files = msd_split(cases)
    cache = Path(a.cache) if a.cache else (ROOT / "work_ablation" / "cache" if (ROOT / "work_ablation" / "cache").exists()
                                           else ROOT / "work_randconv" / "cache")
    build_cache(cases, cache); print("cache:", cache, {k: len(v) for k, v in files.items()})
    train_data = [load_case(cache, c) for c in tqdm(files["train"], desc="load train to RAM")]
    K3 = ["image", "label"]
    tf = T.Compose([
        T.CastToTyped(keys=K3, dtype=(torch.float32, torch.long)), T.SpatialPadd(keys=K3, spatial_size=(PATCH,) * 3),
        T.RandCropByLabelClassesd(keys=K3, label_key="label", spatial_size=(PATCH,) * 3, ratios=[1, 1, 2],
                                  num_classes=3, num_samples=NUM_SAMPLES),
        T.RandFlipd(keys=K3, prob=0.5, spatial_axis=0), T.RandFlipd(keys=K3, prob=0.5, spatial_axis=1),
        T.RandFlipd(keys=K3, prob=0.5, spatial_axis=2),
        T.RandAffined(keys=K3, prob=0.2, rotate_range=(0.17,) * 3, scale_range=(0.1,) * 3,
                      mode=("bilinear", "nearest"), padding_mode="border"),
        T.RandScaleIntensityd(keys="image", factors=0.1, prob=0.5), T.RandShiftIntensityd(keys="image", offsets=0.1, prob=0.5),
        T.RandGaussianNoised(keys="image", prob=0.2, std=0.01)])
    ds = Dataset(train_data, tf); nw = 0 if os.name == "nt" else 2

    def loader(seed):
        tf.set_random_state(seed); g = torch.Generator(); g.manual_seed(seed)
        return DataLoader(ds, batch_size=1, shuffle=True, num_workers=nw, collate_fn=collate, generator=g,
                          persistent_workers=nw > 0)

    tag = f"RandConv_{a.variant}_s{a.seed}"; d = ROOT / "checkpoints" / tag; d.mkdir(parents=True, exist_ok=True)
    last, best_p = d / "last.pt", d / "best.pt"
    model = make_model(device); seg_loss = DiceCELoss(to_onehot_y=True, softmax=True, lambda_ce=1.0, lambda_dice=1.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs); scaler = torch.amp.GradScaler("cuda")
    rc = RandConv3d(KS_DEFAULT, mix=(a.variant == "mix"), p_orig=a.p_orig, standardize=not a.no_standardize).train()
    n_aug = 1 if a.lam == 0 else a.n_aug
    start, best, log = 0, -1.0, []
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"]); start, best, log = ck["epoch"] + 1, ck["best"], ck["log"]
        if start >= a.epochs:
            print(f"[{tag}] already trained"); return
        print(f"[{tag}] resuming from epoch {start}")
    json.dump(vars(a), open(d / "config.json", "w"), indent=1, default=str)
    dl = loader(a.seed + start)
    for ep in range(start, a.epochs):
        model.train(); t0 = time.time(); torch.cuda.reset_peak_memory_stats(); lt, lc = [], []
        for batch in dl:
            x, y = batch["image"].to(device), batch["label"].to(device)
            xs = torch.cat([rc(x) for _ in range(n_aug)])                   # n_aug random-conv views of the same patches
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(xs)
            views = logits.float().chunk(n_aug)
            l_task = seg_loss(views[0], y)                                  # task loss on the first view (Alg. 1)
            l_cons = consistency_kl(views) if n_aug > 1 else torch.zeros((), device=device)
            loss = l_task + a.lam * l_cons
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            lt.append(float(l_task)); lc.append(float(l_cons))
        sched.step()
        rec = dict(epoch=ep, task=float(np.mean(lt)), cons=float(np.mean(lc)), epoch_time=time.time() - t0,
                   peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9)
        if (ep + 1) % 10 == 0 or ep + 1 == a.epochs:
            vl, vt = validate(model, cache, files["val"], device)
            rec.update(val_liver=vl, val_tumour=vt, val_mean=float(np.nanmean([vl, vt])))
            if rec["val_mean"] > best:
                best = rec["val_mean"]; torch.save(model.state_dict(), best_p)
        log.append(rec)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), epoch=ep, best=best, log=log), last)
        print(f"[{tag}] ep {ep+1}/{a.epochs} task {rec['task']:.4f} cons {rec['cons']:.5f} {rec['epoch_time']:.0f}s "
              f"{rec['peak_mem_gb']:.1f}GB" + (f" | val liver {rec['val_liver']:.3f} tumour {rec['val_tumour']:.3f}" if "val_mean" in rec else ""))
    json.dump(log, open(d / "log.json", "w"), default=float)


# ============================================================================== evaluation
def surf_metrics(pred, gt, spacing, tol=2.0):
    if pred.sum() == 0 or gt.sum() == 0:
        return dict(hd95=np.nan, asd=np.nan, nsd=np.nan)
    u = np.argwhere(pred | gt); mn, mx = np.maximum(u.min(0) - 3, 0), u.max(0) + 4
    sl = tuple(slice(i, j) for i, j in zip(mn, mx)); p, g = pred[sl], gt[sl]
    sp_, sg = p & ~binary_erosion(p, border_value=1), g & ~binary_erosion(g, border_value=1)
    d_pg = distance_transform_edt(~sg, sampling=spacing)[sp_]; d_gp = distance_transform_edt(~sp_, sampling=spacing)[sg]
    both = np.concatenate([d_pg, d_gp])
    return dict(hd95=float(np.percentile(both, 95)), asd=float(both.mean()),
                nsd=float(((d_pg <= tol).sum() + (d_gp <= tol).sum()) / len(both)))


def ece_binary(p, y, nb=15):
    idx = (p * nb).clamp(max=nb - 1e-4).long()
    sp_ = torch.bincount(idx, weights=p, minlength=nb); sy = torch.bincount(idx, weights=y, minlength=nb)
    return float((sp_ - sy).abs().sum() / p.numel())


def discover_amos(root):
    """AMOS22 layout: images{Tr,Va,Ts}/amos_XXXX.nii.gz + labels{Tr,Va}/... ; ids >= 500 are MRI (verify for your subset)."""
    out = {"ct": [], "mri": []}
    for img in sorted(Path(root).rglob("amos_*.nii.gz")):
        if not img.parent.name.startswith("images"):
            continue
        lab = img.parent.parent / img.parent.name.replace("images", "labels") / img.name
        if not lab.exists():
            continue
        n = int(img.name.split("_")[1].split(".")[0])
        out["mri" if n >= 500 else "ct"].append(dict(id=img.name[:-7], image=str(img), label=str(lab), target=6))
    return out


def organ_metrics(probs, gt, case_id):
    """liver+tumour prediction vs binary organ ground truth (as in the SURGE-3D evaluation of AMOS / PET)."""
    pred = probs.argmax(0); organ = pred > 0
    r = dict(case=case_id, dice_organ=dice_t(organ, gt),
             iou_organ=float((organ & gt).sum() / max(float((organ | gt).sum()), 1.0)))
    r.update({f"{k}_organ": v for k, v in surf_metrics(organ.cpu().numpy(), gt.cpu().numpy(), SPACING).items()})
    roi = F.max_pool3d((organ | gt)[None, None].float(), 11, 1, 5)[0, 0] > 0
    r["ece_organ"] = ece_binary((1 - probs[0])[roi], gt[roi].float())
    return r, pred


def eval_cases(model, cases, modality, device, per_class=False):
    pre = make_pre(modality); rows = []
    for c in tqdm(cases, desc=f"eval {modality}", leave=False):
        d = pre({"image": c["image"], "label": c["label"]})
        img = d["image"].as_tensor().float()[None].to(device); lab = d["label"].as_tensor()[0].long().to(device)
        gt = (lab > 0) if c.get("target") is None else (lab == c["target"])
        r, pred = organ_metrics(infer_probs(model, img, device), gt, c["id"])
        if per_class:
            r["dice_liver"] = dice_t(pred == 1, lab == 1); r["dice_tumour"] = dice_t(pred == 2, lab == 2)
        rows.append(r)
    return pd.DataFrame(rows)


def pet_ids(cache_dir):
    f = ROOT / "splits" / "pet" / "enhancepet_eval_cases.json"      # written by `surge3d.cli pet-prepare`
    return json.load(open(f)) if f.exists() else sorted(p.stem for p in Path(cache_dir).glob("*.pt"))


def eval_pet_cache(model, cache_dir, which, device):
    """Reads the studies cached by `pet-prepare` (CT 2 mm grid, liver-ROI crop, CT-derived liver mask).
    which='pet' feeds the percentile-normalised PET, which='ct' feeds the CT of the same study."""
    rows = []
    for cid in tqdm(pet_ids(cache_dir), desc=f"eval pet-cache:{which}", leave=False):
        d = torch.load(Path(cache_dir) / f"{cid}.pt", weights_only=True)
        img = d[which].float()[None, None].to(device); gt = d["liver"].to(device) > 0
        rows.append(organ_metrics(infer_probs(model, img, device), gt, cid)[0])
    return pd.DataFrame(rows)


def evaluate(a):
    prefix = getattr(a, "method", "RandConv")        # other baseline scripts reuse this evaluation (e.g. SLAug)
    device = device_cuda(); (ROOT / "results").mkdir(exist_ok=True); runners = {}
    if "msd_test" in a.sets:
        cs = msd_split(msd_cases(find_msd_root(a.msd_root)))["test"]
        runners["msd_test"] = lambda m, cs=cs: eval_cases(m, cs, "ct", device, True)
    if {"amos_ct", "amos_mri"} & set(a.sets):
        am = discover_amos(a.amos_root); print({k: len(v) for k, v in am.items()}, "AMOS cases with labels found")
        if not (am["ct"] or am["mri"]):
            raise SystemExit(f"No AMOS cases with labels under {a.amos_root!r}. Expected files like images*/amos_0001.nii.gz with a "
                             f"matching labels*/amos_0001.nii.gz. Check --amos-root (list the folder with: dir {a.amos_root} -Recurse).")
        for k in ("ct", "mri"):
            if f"amos_{k}" in a.sets and am[k]:
                runners[f"amos_{k}"] = lambda m, cs=am[k], k=k: eval_cases(m, cs, k, device, False)
    for name, which in (("pet", "pet"), ("pet_ct", "ct")):
        if name in a.sets:
            if not list(Path(a.pet_cache).glob("*.pt")):
                raise SystemExit(f"No PET studies in {a.pet_cache!r}. Run: $env:PET_BUCKET='enhance-pet-1-6k'; python -m surge3d.cli pet-prepare --n 30")
            runners[name] = lambda m, w=which: eval_pet_cache(m, a.pet_cache, w, device)
    summary = []
    for seed in a.seeds:
        tag = f"{prefix}_{a.variant}_s{seed}"; ck = Path(a.ckpt) if a.ckpt else ROOT / "checkpoints" / tag / "best.pt"
        model = make_model(device); model.load_state_dict(torch.load(ck, map_location=device)); model.eval()
        for name, run in runners.items():
            df = run(model); df.to_csv(ROOT / "results" / f"{tag}_{name}_per_case.csv", index=False)
            m = df.drop(columns="case").mean(numeric_only=True); m["n_cases"] = len(df); m["set"] = name; m["seed"] = seed
            summary.append(m); print(f"[{tag}] {name} (n={len(df)}): " + ", ".join(f"{k} {m[k]:.4f}" for k in ("dice_organ", "hd95_organ", "ece_organ") if k in m))
        del model; torch.cuda.empty_cache()
    s = pd.DataFrame(summary); s.to_csv(ROOT / "results" / f"{prefix.lower()}_{a.variant}_summary_per_seed.csv", index=False)
    cols = [c for c in s.columns if c not in ("set", "seed", "n_cases")]
    agg = s.groupby("set")[cols].agg(["mean", "std"]); agg.to_csv(ROOT / "results" / f"{prefix.lower()}_{a.variant}_summary_mean_std.csv")
    print("\n", agg[[(c, f) for c in ("dice_organ", "hd95_organ", "ece_organ") if c in cols for f in ("mean", "std")]].round(4).to_string())


# ============================================================================== CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, default=0); t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--variant", choices=["mix", "img"], default="mix", help="RC_mix (default) or RC_img")
    t.add_argument("--p-orig", type=float, default=0.5, help="RC_img only: probability of keeping the original image")
    t.add_argument("--lam", type=float, default=10.0, help="consistency weight (paper: 10); 0 disables it")
    t.add_argument("--n-aug", type=int, default=3, help="augmented views per image for the consistency loss (paper: 3)")
    t.add_argument("--no-standardize", action="store_true"); t.add_argument("--msd-root"); t.add_argument("--cache")
    e = sub.add_parser("eval")
    e.add_argument("--seeds", type=int, nargs="+", default=[0]); e.add_argument("--variant", choices=["mix", "img"], default="mix")
    e.add_argument("--sets", nargs="+", default=["amos_ct", "amos_mri", "pet", "pet_ct"],
                   choices=["msd_test", "amos_ct", "amos_mri", "pet", "pet_ct"],
                   help="pet = PET channel of the PET/CT studies, pet_ct = CT of the same studies")
    e.add_argument("--amos-root", default=str(ROOT / "data")); e.add_argument("--pet-cache", default=str(ROOT / "cache" / "pet"))
    e.add_argument("--msd-root")
    e.add_argument("--ckpt", help="explicit checkpoint (single seed only)")
    a = ap.parse_args()
    {"selftest": lambda: selftest(), "train": lambda: train(a), "eval": lambda: evaluate(a)}[a.cmd]()


if __name__ == "__main__":
    main()