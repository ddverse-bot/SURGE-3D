"""In-domain calibration / boundary-loss baselines on MSD Task03 Liver CT.

Seven methods on the SAME 3D U-Net, split, preprocessing, epochs, patch sampler and seeds. The Dice term (DiceLoss, weight 1)
is identical in every row; only the pixel-wise term changes or a penalty is added:
  ce_dice | focal (gamma 3) | ls (alpha 0.1) | svls (sigma 2) | mbls (0.1 * margin penalty, m 10) | nacl (0.1, RECONSTRUCTION) |
  boundary (Kervadec-style signed-distance loss, weight ramps to 0.05 over 20 epochs).
These are re-implementations from the papers' descriptions, not the authors' code; the NACL penalty is the least certain one.
Verify against the official implementations and cite the code you actually use.

Protocols: same_split (your 105/13/13 split) or cv5 (5-fold patient-level CV on the 118 train+val volumes; every fold model is
tested on the same 13 held-out volumes). Each run is resumable and stored in baselines/<method>_<fold>_s<seed>/.
"""
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from monai.data import DataLoader, Dataset, list_data_collate
from monai.losses import DiceLoss
from monai.transforms import Compose, MapTransform
from scipy.ndimage import distance_transform_edt
from scipy.stats import wilcoxon
from torch.utils.data import RandomSampler
from tqdm.auto import tqdm

from .data import load_case, make_train_tf, prepare_msd
from .metrics import det_metrics, dice_t, ece_brier, surf_metrics
from .model import amp_ctx, infer_probs, is_cuda, load_weights, make_model
from .surge import multiclass_entropy

METHODS = ["ce_dice", "focal", "ls", "svls", "mbls", "nacl", "boundary"]
LABELS = {"ce_dice": "CE + Dice (baseline)", "focal": "Focal + Dice (CE replaced by focal)", "ls": "Label smoothing + Dice",
          "svls": "SVLS + Dice", "mbls": "MbLS + Dice", "nacl": "NACL + Dice", "boundary": "CE + Dice + boundary loss"}
HP = dict(focal_gamma=3.0, ls_alpha=0.1, svls_sigma=2.0, mbls_lam=0.1, mbls_m=10.0, nacl_lam=0.1, boundary_w=0.05, boundary_ramp=20)
METRICS = [("dice_liver", "Liver Dice", True, 3), ("dice_tumour", "Tumour Dice", True, 3), ("hd95", "HD95 (mm)", False, 2),
           ("nsd", "NSD", True, 3), ("ece", "ECE", False, 3), ("auroc", "Err.-det. AUROC", True, 3)]
_dice_loss = DiceLoss(to_onehot_y=True, softmax=True)


# ------------------------------------------------------------------ losses
def svls_kernel(sigma, k=3):
    ax = torch.arange(k, dtype=torch.float32) - (k // 2); zz, yy, xx = torch.meshgrid(ax, ax, ax, indexing="ij")
    g = torch.exp(-(zz ** 2 + yy ** 2 + xx ** 2) / (2 * sigma ** 2)); g = g / g.sum()
    g[k // 2, k // 2, k // 2] = 1.0 - g[k // 2, k // 2, k // 2]          # centre weight := sum of neighbour weights (SVLS)
    return g / g.sum()


def pixel_term(method, logits, y, hp):
    """Pixel-wise term (+ penalty); the Dice term is added by total_loss for every method. y: (B,1,D,H,W) long."""
    ce = F.cross_entropy(logits, y[:, 0])
    if method in ("ce_dice", "boundary"):
        return ce
    if method == "focal":
        lpt = F.log_softmax(logits, 1).gather(1, y); pt = lpt.exp()
        return (-(1 - pt) ** hp["focal_gamma"] * lpt).mean()
    if method == "ls":
        return F.cross_entropy(logits, y[:, 0], label_smoothing=hp["ls_alpha"])
    if method == "svls":
        C = logits.shape[1]; kern = svls_kernel(hp["svls_sigma"]).to(logits.device)[None, None]
        oh = F.one_hot(y[:, 0], C).permute(0, 4, 1, 2, 3).float()
        soft = F.conv3d(F.pad(oh, (1, 1, 1, 1, 1, 1), mode="replicate"), kern.expand(C, 1, 3, 3, 3).contiguous(), groups=C)
        return -(soft * F.log_softmax(logits, 1)).sum(1).mean()
    if method == "mbls":
        diff = logits.max(1, keepdim=True).values - logits
        return ce + hp["mbls_lam"] * F.relu(diff - hp["mbls_m"]).mean()
    if method == "nacl":      # RECONSTRUCTION: penalise deviation of each logit from the mean of its 3x3x3 neighbours
        z = F.pad(logits, (1, 1, 1, 1, 1, 1), mode="replicate"); nbm = (F.avg_pool3d(z, 3, 1) * 27 - logits) / 26.0
        return ce + hp["nacl_lam"] * ((logits - nbm) ** 2).mean()
    raise ValueError(method)


def total_loss(method, logits, y, epoch, hp, sdm=None):
    y = y.long(); logits = logits.float()
    loss = pixel_term(method, logits, y, hp) + _dice_loss(logits, y)
    if method == "boundary" and sdm is not None:
        w = hp["boundary_w"] * min(1.0, epoch / hp["boundary_ramp"])
        loss = loss + w * (F.softmax(logits, 1)[:, 1:] * sdm).mean()
    return loss


class AddSDMd(MapTransform):
    """Signed distance maps (negative inside, positive outside, in voxels, clipped to +-30) for liver and tumour -> 'sdm' (2,D,H,W)."""

    def __init__(self):
        super().__init__(keys=["label"])

    def __call__(self, data):
        d = dict(data); lab = torch.as_tensor(d["label"])[0].numpy(); out = []
        for c in (1, 2):
            m = lab == c
            if not m.any():
                out.append(np.full(m.shape, 30.0, dtype=np.float32)); continue
            out.append(np.clip(distance_transform_edt(~m) * (~m) - (distance_transform_edt(m) - 1) * m, -30, 30).astype(np.float32))
        d["sdm"] = torch.from_numpy(np.stack(out)); return d


# ------------------------------------------------------------------ folds, context, loaders
def fold_names(protocol, subset=None):
    names = ["orig"] if protocol == "same_split" else [f"f{k}" for k in range(5)]
    return [n for n in names if not subset or n in subset]


def make_folds(split, protocol, subset=None):
    test_ids = list(split["test"]); pool = sorted(split["train"] + split["val"])
    if protocol == "same_split":
        folds = {"orig": (list(split["train"]), list(split["val"]))}
    else:
        perm = np.random.RandomState(42).permutation(len(pool)); folds = {}
        for k, ch in enumerate(np.array_split(perm, 5)):
            chs = set(int(i) for i in ch); folds[f"f{k}"] = ([pool[i] for i in perm if int(i) not in chs], [pool[i] for i in sorted(chs)])
    return {k: v for k, v in folds.items() if not subset or k in subset}, test_ids


def build_ctx(cfg, paths, out_dir, protocol, fold_subset, epochs, iters, val_every, val_n, device, sizes=(105, 13, 13), hp=HP):
    split, files, cdir = prepare_msd(cfg, paths, sizes)
    folds, test_ids = make_folds(split, protocol, fold_subset)
    need = sorted(set(sum([v[0] + v[1] for v in folds.values()], []) + test_ids))
    by_id = {c["id"]: c for k in files for c in files[k]}
    A = {i: load_case(by_id[i], cdir) for i in tqdm(need, desc="load volumes to RAM")}
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    cfg = dict(cfg); cfg["epochs"] = epochs
    print({k: (len(v[0]), len(v[1])) for k, v in folds.items()}, "| test:", len(test_ids))
    return SimpleNamespace(cfg=cfg, device=device, ALL=A, folds=folds, test_ids=test_ids, out=out_dir, epochs=epochs, iters=iters,
                           val_every=val_every, val_n=val_n, hp=hp)


def make_loader(ctx, train_ids, method, seed):
    base = make_train_tf(ctx.cfg); tf = Compose([base, AddSDMd()]) if method == "boundary" else base; tf.set_random_state(seed)
    ds = Dataset([ctx.ALL[i] for i in train_ids], tf); g = torch.Generator(); g.manual_seed(seed); nw = ctx.cfg["num_workers"]
    return DataLoader(ds, batch_size=1, sampler=RandomSampler(ds, replacement=True, num_samples=ctx.iters, generator=g),
                      num_workers=nw, collate_fn=list_data_collate, persistent_workers=nw > 0)


# ------------------------------------------------------------------ evaluation + one run
@torch.no_grad()
def _validate(model, ids, ctx):
    model.eval(); dl, dt = [], []
    for cid in ids:
        d = ctx.ALL[cid]; probs = infer_probs(model, d["image"].float()[None].to(ctx.device), ctx.cfg["patch"], ctx.device)
        pred, gt = probs.argmax(0), d["label"][0].to(ctx.device).long()
        dl.append(dice_t(pred == 1, gt == 1)); dt.append(dice_t(pred == 2, gt == 2))
    return float(np.nanmean(dl)), float(np.nanmean(dt))


@torch.no_grad()
def eval_light(model, cid, ctx):
    d = ctx.ALL[cid]; dev = ctx.device
    probs = infer_probs(model, d["image"].float()[None].to(dev), ctx.cfg["patch"], dev); pred = probs.argmax(0); gt = d["label"][0].to(dev).long()
    r = dict(case=cid, dice_liver=dice_t(pred == 1, gt == 1), dice_tumour=dice_t(pred == 2, gt == 2))
    sm = surf_metrics((pred == 1).cpu().numpy(), (gt == 1).cpu().numpy(), ctx.cfg["spacing"]); r["hd95"], r["nsd"] = sm["hd95"], sm["nsd"]
    roi = F.max_pool3d(((pred > 0) | (gt > 0))[None, None].float(), 11, 1, 5)[0, 0] > 0
    r["ece"] = float(np.mean([ece_brier(probs[c][roi], (gt == c)[roi].float())[0] for c in (1, 2)]))
    r["auroc"] = det_metrics(multiclass_entropy(probs), pred != gt, roi, "roi")["auroc_roi"]
    return r


def run_one(method, fold, seed, ctx):
    name = f"{method}_{fold}_s{seed}"; d = ctx.out / name; d.mkdir(parents=True, exist_ok=True); res_f = d / "result.json"
    if res_f.exists():
        return json.load(open(res_f))
    dev, cfg = ctx.device, ctx.cfg; tr_ids, va_ids = ctx.folds[fold]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = make_model(dev); opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ctx.epochs); scaler = torch.amp.GradScaler("cuda", enabled=is_cuda(dev))
    last, best_p = d / "last.pt", d / "best.pt"; start, best, log = 0, -1.0, []
    if last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start, best, log = ck["epoch"] + 1, ck["best"], ck["log"]; print(f"[{name}] resuming from epoch {start}")
    loader = make_loader(ctx, tr_ids, method, seed + start); vids = va_ids[:ctx.val_n]
    for ep in range(start, ctx.epochs):
        model.train(); t0 = time.time(); ls = []
        for batch in loader:
            x, y = batch["image"].to(dev), batch["label"].to(dev); sdm = batch["sdm"].to(dev) if "sdm" in batch else None
            with amp_ctx(dev):
                logits = model(x)
            loss = total_loss(method, logits, y, ep, ctx.hp, sdm)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); ls.append(float(loss))
        sched.step(); rec = dict(epoch=ep, loss=float(np.mean(ls)), epoch_time=time.time() - t0)
        if (ep + 1) % ctx.val_every == 0 or ep + 1 == ctx.epochs:
            vl, vt = _validate(model, vids, ctx); rec.update(val_liver=vl, val_tumour=vt, val_mean=float(np.nanmean([vl, vt])))
            if rec["val_mean"] > best or not best_p.exists():
                best = rec["val_mean"] if rec["val_mean"] == rec["val_mean"] else best; torch.save(model.state_dict(), best_p)
        log.append(rec)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                        epoch=ep, best=best, log=log), last)
        print(f"[{name}] ep {ep + 1}/{ctx.epochs} loss {rec['loss']:.4f} {rec['epoch_time']:.0f}s" + (f" | val {rec['val_mean']:.3f}" if "val_mean" in rec else ""))
    load_weights(model, best_p, dev); model.eval()
    out = dict(method=method, fold=fold, seed=seed, best_val=best, train_time_min=sum(r["epoch_time"] for r in log) / 60,
               cases=[eval_light(model, cid, ctx) for cid in ctx.test_ids])
    json.dump(out, open(res_f, "w"), default=float); del model
    return out


def run_all(ctx, methods, seeds):
    print("runs:", len(methods) * len(ctx.folds) * len(seeds), "(resumable; finished runs are skipped)")
    for m in methods:
        for fold in ctx.folds:
            for s in seeds:
                r = run_one(m, fold, s, ctx); mm = pd.DataFrame(r["cases"]).mean(numeric_only=True)
                print("==>", m, fold, s, {k: round(float(v), 3) for k, v in mm.items()})


# ------------------------------------------------------------------ baselines table (CSV + LaTeX)
def build_table(out_dir, methods, fold_list, seeds, protocol="same_split"):
    out_dir = Path(out_dir)
    runs = [json.load(open(p)) for p in sorted(out_dir.glob("*/result.json"))]
    methods = [m for m in methods if any(r["method"] == m for r in runs)]
    if not methods:
        print(f"No result.json files under {out_dir}; run baselines-run first."); return pd.DataFrame()
    run_vals, case_vals = {}, {}
    for m in methods:
        rs = [r for r in runs if r["method"] == m and r["fold"] in fold_list and r["seed"] in seeds]
        for key, _, _, _ in METRICS:
            arr = np.array([[c[key] for c in r["cases"]] for r in rs], dtype=float)       # (runs, cases)
            run_vals[(m, key)] = np.nanmean(arr, axis=1); case_vals[(m, key)] = np.nanmean(arr, axis=0)
    rows = []
    for m in methods:
        row = {"method": LABELS[m], "n_runs": len(run_vals[(m, "dice_liver")])}
        for key, _, _, _ in METRICS:
            v = run_vals[(m, key)]; row[key + "_mean"] = float(np.nanmean(v)); row[key + "_std"] = float(np.nanstd(v, ddof=1)) if len(v) > 1 else np.nan
            if m != "ce_dice" and "ce_dice" in methods:
                a, b = case_vals[(m, key)], case_vals[("ce_dice", key)]; ok = ~(np.isnan(a) | np.isnan(b))
                row[key + "_p"] = wilcoxon(a[ok], b[ok]).pvalue if ok.sum() > 5 and not np.allclose(a[ok], b[ok]) else np.nan
        rows.append(row)
    df = pd.DataFrame(rows); df.to_csv(out_dir / "baselines_indomain.csv", index=False)
    pd.set_option("display.width", 220); print(df.round(4).to_string(index=False))

    def order(key, hib):
        mu = np.array([df.loc[i, key + "_mean"] for i in range(len(df))]); idx = np.argsort(-mu if hib else mu)
        return idx[0], (idx[1] if len(idx) > 1 else None)
    prot = (str(len(fold_list)) + "-fold patient-level cross-validation $\\times$ " + str(len(seeds)) + " seeds") if protocol == "cv5" \
        else ("the fixed 105/13/13 split, " + str(len(seeds)) + " seed(s)")
    cap = ("In-domain results on MSD Task03 Liver CT (" + prot + "; mean $\\pm$ std over runs; 13 held-out test volumes). All methods share the same 3D "
           "U-Net backbone, splits, preprocessing, epochs and seeds and keep the Dice term and its weight fixed. Best in \\textbf{bold}, second best "
           "\\underline{underlined}; $^\\dagger$ marks $p<0.05$ against the CE + Dice baseline (paired Wilcoxon over cases). HD95 in mm.")
    head = "Method & " + " & ".join(n + (" \\up" if h else " \\dn") for _, n, h, _ in METRICS) + " \\\\"
    L = ["\\begin{table}[t]", "\\centering", "\\caption{" + cap + "}", "\\label{tab:indomain}", "\\resizebox{\\textwidth}{!}{%",
         "\\begin{tabular}{l c c c c c c}", "\\toprule", head, "\\midrule"]
    best2 = {key: order(key, hib) for key, _, hib, _ in METRICS}
    for i, r in df.iterrows():
        cells = []
        for key, _, hib, nd in METRICS:
            mean, std = r[key + "_mean"], r[key + "_std"]
            s = ("%.*f $\\pm$ %.*f" % (nd, mean, nd, std)) if not np.isnan(std) else ("%.*f" % (nd, mean))
            if best2[key][0] == i:
                s = "\\textbf{" + s + "}"
            elif best2[key][1] == i:
                s = "\\underline{" + s + "}"
            p = r.get(key + "_p", np.nan)
            if not np.isnan(p) and p < 0.05:
                s += "$^\\dagger$"
            cells.append(s)
        L.append(r["method"] + " & " + " & ".join(cells) + " \\\\")
        if i == 0:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    (out_dir / "baselines_indomain.tex").write_text("\n".join(L)); print("\nWrote baselines_indomain.csv and baselines_indomain.tex to", out_dir)
    return df


# ------------------------------------------------------------------ qualitative figure
def qualitative(method, ctx, fold=None, seed=0):
    """All test cases as rows: image -> ground truth -> prediction -> entropy (jet), first fold of the run."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fold = fold or list(ctx.folds)[0]; ck = ctx.out / f"{method}_{fold}_s{seed}" / "best.pt"
    if not ck.exists():
        print("no checkpoint for", method); return
    model = make_model(ctx.device); load_weights(model, ck, ctx.device); model.eval(); ids = ctx.test_ids
    fig, axes = plt.subplots(len(ids), 4, figsize=(14, 3.3 * len(ids)), squeeze=False)
    fig.suptitle(f"{LABELS[method]} - MSD Liver test set ({fold}, seed {seed})", fontsize=16, fontweight="bold")
    for j, t in enumerate(["Image", "Ground truth", "Segmentation prediction", "Entropy map (jet)"]):
        axes[0, j].set_title(t, fontsize=13, fontweight="bold")
    for i, cid in enumerate(ids):
        d = ctx.ALL[cid]; gt = d["label"][0]; img = d["image"][0].float()
        zz = int(torch.nonzero(gt == 2)[:, 2].float().mean()) if (gt == 2).any() else (int(torch.nonzero(gt == 1)[:, 2].float().mean()) if (gt == 1).any() else gt.shape[2] // 2)
        probs = infer_probs(model, d["image"].float()[None].to(ctx.device), ctx.cfg["patch"], ctx.device)
        pred, ent = probs.argmax(0).cpu(), multiclass_entropy(probs).cpu()
        for j, (im, cm, vr) in enumerate([(img[:, :, zz], "gray", None), (gt[:, :, zz].float(), "viridis", (0, 2)),
                                          (pred[:, :, zz].float(), "viridis", (0, 2)), (ent[:, :, zz], "jet", (0, 1))]):
            axes[i, j].imshow(np.rot90(im.numpy()), cmap=cm, **({} if vr is None else dict(vmin=vr[0], vmax=vr[1]))); axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
        axes[i, 0].set_ylabel(f"{cid}\nz = {zz}", fontsize=10)
    plt.tight_layout(); path = ctx.out / f"qualitative_{method}.png"; plt.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)
    print("saved", path); del model


# ------------------------------------------------------------------ smoke test
def run_baselines_smoke(workdir=None, keep=False):
    import shutil
    import tempfile
    from .config import Paths, get_cfg
    from .smoke import build_synthetic_data
    work = Path(workdir or tempfile.mkdtemp(prefix="surge3d_baselines_smoke_")); paths = Paths(work).make()
    cfg = get_cfg(patch=32, num_samples=2, num_workers=0)
    print("[1/4] loss functions: finite + differentiable for all 7 methods")
    torch.manual_seed(0); y = torch.randint(0, 3, (1, 1, 16, 16, 16)); sdm = torch.randn(1, 2, 16, 16, 16)
    for m in METHODS:
        lg = torch.randn(1, 3, 16, 16, 16, requires_grad=True); l = total_loss(m, lg, y, 5, HP, sdm)
        l.backward(); assert torch.isfinite(l) and torch.isfinite(lg.grad).all(), m
    k = svls_kernel(2.0); assert abs(float(k.sum()) - 1.0) < 1e-5 and float(k[1, 1, 1]) > 0
    print("[2/4] synthetic MSD data + 1 tiny run per method (2 epochs, boundary uses signed distance maps)")
    build_synthetic_data(paths.data); out = work / "baselines"
    ctx = build_ctx(cfg, paths, out, "same_split", None, 2, 2, 1, 1, "cpu", sizes=(4, 1, 1))
    run_all(ctx, METHODS, [0])
    print("[3/4] baselines CSV + LaTeX")
    df = build_table(out, METHODS, ["orig"], [0]); assert len(df) == 7 and (out / "baselines_indomain.tex").exists()
    print("[4/4] qualitative figure")
    qualitative("ce_dice", ctx, seed=0); assert (out / "qualitative_ce_dice.png").exists()
    if not keep and workdir is None:
        shutil.rmtree(work, ignore_errors=True)
    print("\nBASELINES SMOKE TEST PASSED")
    return True
