"""3D-SURGE E2 on 3D OCT (single lesion class): model, SURGE, bootstrapped envelope, training, evaluation.

Differences to the MSD pipeline (same as the OCT notebook): 2-class U-Net, Dice+CE without background, distances
scaled per axis by cfg["vox"], and NO E1: the envelope (C0, beta3) is fitted from the same network at the end of a
plain CE+Dice warm-up on TRAINING volumes only, then frozen. Best-checkpoint selection only once SURGE is active.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.networks.nets import UNet
from monai.transforms import Compose, RandCropByPosNegLabeld, SpatialPadd
from tqdm.auto import tqdm

from .metrics import det_metrics, dice_t, ece_brier, surf_metrics
from .model import amp_ctx, is_cuda, load_weights
from .oct_data import K2, get_eval_case, make_oct_train_loader
from .surge import binary_entropy, envelope, surface_voxels


def make_oct_model(device="cpu"):
    return UNet(spatial_dims=3, in_channels=1, out_channels=2, channels=(16, 32, 64, 128, 256),
                strides=(2, 2, 2, 2), num_res_units=2, norm="instance").to(device)


def make_oct_seg_loss():
    return DiceCELoss(to_onehot_y=True, softmax=True, include_background=False, batch=True, lambda_ce=1.0, lambda_dice=1.0)


# ------------------------------------------------------------------ SURGE (single class, anisotropic voxels)
def surge_terms_oct(p_c, pred_mask, radii, K, vox, tube_w, min_pts):
    with torch.no_grad():
        idx = surface_voxels(pred_mask).nonzero(); n = idx.shape[0]
        if n < min_pts:
            return None
        if n > K:
            idx = idx[torch.randperm(n, device=idx.device)[:K]]
        pts = idx.float() * torch.as_tensor(vox, dtype=torch.float32, device=idx.device)
        Dm = torch.cdist(pts, pts); Ns = [(Dm <= r).float() for r in radii]
    U = binary_entropy(p_c)
    Ubar = F.avg_pool3d(U[None, None], 2 * tube_w + 1, 1, tube_w, count_include_pad=False)[0, 0]
    u = Ubar[idx[:, 0], idx[:, 1], idx[:, 2]]; tot = u.sum() + 1e-8
    return [(N.sum(1) / idx.shape[0], (N @ u) / tot) for N in Ns]


def surge_loss_oct(logits, env, S, radii, vox):
    probs = torch.softmax(logits.float(), 1); pred = probs.argmax(1)
    B, total = logits.shape[0], logits.new_zeros(()).float(); C0, beta = env
    for b in range(B):
        terms = surge_terms_oct(probs[b, 1], (pred[b] == 1).detach(), radii, S["K"], vox, S["tube_w"], S["min_pts"])
        if terms is None:
            continue
        omega = 1.0 / len(terms)
        for alpha, q in terms:
            total = total + omega * (torch.relu(q - envelope(alpha, C0, beta)) ** 2).mean()
    return total / B


# ------------------------------------------------------------------ envelope from the warm-up model
def fit_envelope_oct(alpha, q, quantile, nbins=10):
    la = np.log(np.clip(alpha, 1e-8, None)); edges = np.linspace(la.min(), la.max() + 1e-9, nbins + 1); xs, ys = [], []
    for i in range(nbins):
        sel = (la >= edges[i]) & (la < edges[i + 1])
        if sel.sum() >= 20:
            xs.append(la[sel].mean()); ys.append(np.log(np.quantile(q[sel], quantile) + 1e-8))
    if len(xs) < 3:
        return None
    beta, logC = np.polyfit(xs, ys, 1)
    return float(min(np.exp(logC), 1.0)), float(np.clip(beta, 0.05, 3.0))


def collect_pairs_oct(model, recs, cache_dir, cfg, radii, device):
    P, S = cfg["patch"], cfg["surge"]
    crop = Compose([SpatialPadd(keys=K2, spatial_size=(P, P, P)),
                    RandCropByPosNegLabeld(keys=K2, label_key="label", spatial_size=(P, P, P), pos=1, neg=0, num_samples=S["env_patches"])])
    crop.set_random_state(123); A, Q = [], []; was = model.training; model.eval()
    for r in tqdm(recs, desc="collect (alpha, q)", leave=False):
        x, y = get_eval_case(r, cache_dir)
        for pch in crop(dict(image=x, label=y)):
            with torch.no_grad(), amp_ctx(device):
                logits = model(pch["image"][None].to(device))
            probs = torch.softmax(logits.float(), 1)[0]; pred = probs.argmax(0)
            terms = surge_terms_oct(probs[1], pred == 1, radii, S["K"], cfg["vox"], S["tube_w"], S["min_pts"])
            if terms is None:
                continue
            for a, q in terms:
                A.append(a.cpu()); Q.append(q.cpu())
    model.train(was)
    return None if not A else (torch.cat(A).numpy(), torch.cat(Q).numpy())


def fit_and_save_env(model, recs, path, cache_dir, cfg, radii, device):
    pairs = collect_pairs_oct(model, recs, cache_dir, cfg, radii, device)
    if pairs is None or len(pairs[0]) < cfg["surge"]["min_env_pairs"]:
        return None
    env = fit_envelope_oct(*pairs, cfg["surge"]["quantile"])
    if env is None:
        return None
    json.dump(dict(C0=env[0], beta3=env[1], n_pairs=int(len(pairs[0])), volumes=[r["id"] for r in recs]), open(path, "w"))
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        a, q = pairs; plt.figure(figsize=(5, 4)); plt.scatter(a, q, s=2, alpha=0.2); xs = np.linspace(a.min(), a.max(), 50)
        plt.plot(xs, env[0] * xs ** env[1], "r", label="frozen envelope"); plt.xscale("log"); plt.yscale("log")
        plt.xlabel("alpha"); plt.ylabel("q"); plt.legend(); plt.title(Path(path).stem); plt.savefig(Path(path).with_suffix(".png"), dpi=150); plt.close()
    except Exception as e:
        print("envelope plot skipped:", repr(e))
    return env


# ------------------------------------------------------------------ inference, validation, training
@torch.no_grad()
def infer_probs_oct(model, img, cfg, device):
    P = cfg["patch"]
    with amp_ctx(device):
        logits = sliding_window_inference(img, (P, P, P), 4, model, overlap=cfg["eval_overlap"], mode="gaussian")
    return torch.softmax(logits.float(), 1)[0]


@torch.no_grad()
def validate_oct(model, recs, cache_dir, cfg, device):
    model.eval(); out = []
    for r in recs:
        x, y = get_eval_case(r, cache_dir)
        pred = infer_probs_oct(model, x[None].to(device), cfg, device).argmax(0) == 1
        out.append(dice_t(pred, y[0].to(device) > 0))
    return float(np.nanmean(out))


def run_name(disease, lam, seed):
    return f"{disease}_E2_lam{lam:g}_s{seed}"


def train_oct(disease, lam, seed, cfg, files, cache_dir, P, device, env_init=None):
    """Resumable. env_init=(C0, beta3) skips the bootstrapped fit (used by the smoke test only)."""
    S, radii, vox = cfg["surge"], cfg["radii_by_disease"][disease], cfg["vox"]
    torch.manual_seed(seed); np.random.seed(seed)
    name = run_name(disease, lam, seed)
    d = P.ckpt / name; d.mkdir(parents=True, exist_ok=True)
    last, best_p, env_p = d / "last.pt", d / "best.pt", P.env / f"{name}.json"
    model = make_oct_model(device); seg_loss = make_oct_seg_loss()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"]); scaler = torch.amp.GradScaler("cuda", enabled=is_cuda(device))
    start, best, log = 0, -1.0, []
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, log = ck["epoch"] + 1, ck["best"], ck["log"]; print(f"[{name}] resuming from epoch {start}")
    env = None
    if env_p.exists():
        j = json.load(open(env_p)); env = (j["C0"], j["beta3"])
    elif env_init is not None:
        env = tuple(env_init); json.dump(dict(C0=env[0], beta3=env[1], note="preset (smoke test)"), open(env_p, "w"))
    json.dump(dict(cfg=cfg, seed=seed, lam=lam, disease=disease), open(d / "config.json", "w"), default=str, indent=1)
    loader = make_oct_train_loader(files[disease]["train"], cache_dir, cfg, seed + start)
    for ep in range(start, cfg["epochs"]):
        if ep >= S["warmup_epochs"] and env is None and (ep - S["warmup_epochs"]) % 5 == 0:
            env = fit_and_save_env(model, files[disease]["train"], env_p, cache_dir, cfg, radii, device)
            print(f"[{name}] envelope fit at epoch {ep}:", "FAILED, retrying later" if env is None else f"C0={env[0]:.3f} beta3={env[1]:.3f} (frozen)")
        model.train(); t0 = time.time(); ls, lseg, lsg = [], [], []
        surge_on = (ep >= S["warmup_epochs"]) and env is not None
        for batch in loader:
            x, y = batch["image"].to(device), batch["label"].to(device)
            with amp_ctx(device):
                logits = model(x)
            l_seg = seg_loss(logits.float(), y); loss = l_seg
            if surge_on:
                l_s = surge_loss_oct(logits, env, S, radii, vox); loss = loss + lam * l_s; lsg.append(float(l_s))
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            ls.append(float(loss)); lseg.append(float(l_seg))
        sched.step()
        rec = dict(epoch=ep, loss=float(np.mean(ls)), seg=float(np.mean(lseg)), surge=float(np.mean(lsg)) if lsg else 0.0,
                   surge_on=surge_on, epoch_time=time.time() - t0)
        if (ep + 1) % cfg["val_interval"] == 0 or ep + 1 == cfg["epochs"]:
            vd = validate_oct(model, files[disease]["val"], cache_dir, cfg, device); rec.update(val_dice=vd)
            if surge_on and vd > best:
                best = vd; torch.save(model.state_dict(), best_p)
        log.append(rec)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep, best=best, log=log), last)
        print(f"[{name}] ep {ep + 1}/{cfg['epochs']} loss {rec['loss']:.4f} seg {rec['seg']:.4f} surge {rec['surge']:.5f} "
              f"{rec['epoch_time']:.0f}s" + (f" | val Dice {rec['val_dice']:.3f}" if "val_dice" in rec else ""))
    json.dump(log, open(d / "log.json", "w"), default=float)
    assert best_p.exists(), "no checkpoint selected after SURGE became active; check the envelope fit"
    return log


# ------------------------------------------------------------------ lambda selection + test evaluation
def select_final(disease, lams, seed, cfg, files, cache_dir, P, device):
    """-> (checkpoint path, (C0, beta3), selection dict). Selection among `lams` by validation Dice (cached)."""
    sel_file = P.results / f"selected_lambda_{disease}.json"
    if sel_file.exists():
        sel = json.load(open(sel_file))
    else:
        rows = []
        for lam in lams:
            name = run_name(disease, lam, seed); m = make_oct_model(device); load_weights(m, P.ckpt / name / "best.pt", device); m.eval()
            rows.append(dict(lam=lam, name=name, val_dice=validate_oct(m, files[disease]["val"], cache_dir, cfg, device))); del m
        vdf = pd.DataFrame(rows); print(vdf.to_string(index=False)); vdf.to_csv(P.results / f"lambda_selection_val_{disease}.csv", index=False)
        sel = vdf.sort_values("val_dice", ascending=False).iloc[0].to_dict(); json.dump(sel, open(sel_file, "w"))
    j = json.load(open(P.env / f"{sel['name']}.json"))
    return P.ckpt / sel["name"] / "best.pt", (j["C0"], j["beta3"]), sel


@torch.no_grad()
def eval_case_oct(model, rec, env, cache_dir, cfg, radii, device):
    vox = cfg["vox"]
    x, y = get_eval_case(rec, cache_dir); img = x[None].to(device); gt = y[0].to(device) > 0
    if is_cuda(device): torch.cuda.synchronize()
    t0 = time.time(); probs = infer_probs_oct(model, img, cfg, device)
    if is_cuda(device): torch.cuda.synchronize()
    t_inf = time.time() - t0
    pred = probs.argmax(0) == 1; pl = probs[1]
    r = dict(case=rec["id"], disease=rec["disease"], patient=rec["patient"], inference_s=t_inf, gt_vox=int(gt.sum()), pred_vox=int(pred.sum()))
    r["dice"] = dice_t(pred, gt); r["iou"] = float((pred & gt).sum()) / max(float((pred | gt).sum()), 1.0)
    tp = float((pred & gt).sum()); r["precision"] = tp / max(float(pred.sum()), 1.0); r["recall"] = tp / max(float(gt.sum()), 1.0)
    r["vol_err_rel"] = (r["pred_vox"] - r["gt_vox"]) / max(r["gt_vox"], 1)
    r.update(surf_metrics(pred.cpu().numpy(), gt.cpu().numpy(), vox, tol=max(vox)))
    fg = pred | gt; roi = F.max_pool3d(fg[None, None].float(), 7, 1, 3)[0, 0] > 0
    if roi.any():
        r["ece"], r["brier"] = ece_brier(pl[roi], gt[roi].float())
    else:
        r["ece"] = r["brier"] = np.nan
    U, E = binary_entropy(pl), (pred != gt)
    band = F.max_pool3d(surface_voxels(fg)[None, None].float(), 7, 1, 3)[0, 0] > 0
    r.update(det_metrics(U, E, roi, "roi")); r.update(det_metrics(U, E, band, "band"))
    torch.manual_seed(0); S = cfg["surge"]
    terms = surge_terms_oct(pl, pred, radii, S["K_eval"], vox, S["tube_w"], S["min_pts"])
    if terms is not None:
        C0, beta = env; vr, vm = [], []
        for k, (alpha, q) in enumerate(terms):
            r[f"rho_s{k}"] = float(q.max()); b = envelope(alpha, C0, beta)
            vr.append(float((q > b).float().mean())); vm.append(float(torch.relu(q - b).mean()))
        r["viol_rate"], r["viol_mag"] = float(np.mean(vr)), float(np.mean(vm))
    return r


def boot_ci(df, col, n=2000, seed=0):
    d = df[df[col].notna()]
    if d.patient.nunique() < 3:
        return (np.nan, np.nan)
    g = d.groupby("patient")[col].agg(["sum", "count"]); rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(g), (n, len(g)))
    means = g["sum"].values[idx].sum(1) / g["count"].values[idx].sum(1)
    return tuple(np.percentile(means, [2.5, 97.5]))


COLS = ["dice", "iou", "precision", "recall", "hd95", "asd", "nsd", "vol_err_rel", "ece", "brier",
        "auroc_roi", "auprc_roi", "auroc_band", "viol_rate", "viol_mag"]


def run_oct_eval(diseases, lams, seed, cfg, files, cache_dir, P, device, qualitative=False, cross=False):
    finals, summ = {}, {}
    pd.set_option("display.width", 200)
    for d in diseases:
        ckpt, env, sel = select_final(d, lams, seed, cfg, files, cache_dir, P, device); finals[d] = ckpt
        print(d, "selected:", sel, "| frozen envelope:", env)
        radii = cfg["radii_by_disease"][d]
        m = make_oct_model(device); load_weights(m, ckpt, device); m.eval()
        out = P.results / f"per_volume_test_{d}.csv"
        rows = pd.read_csv(out).to_dict("records") if out.exists() else []; done = {r["case"] for r in rows}
        for rec in tqdm([r for r in files[d]["test"] if r["id"] not in done], desc=f"{d} test"):
            rows.append(eval_case_oct(m, rec, env, cache_dir, cfg, radii, device)); pd.DataFrame(rows).to_csv(out, index=False)
        df = pd.DataFrame(rows)
        t = pd.DataFrame({c: (df[c].mean(), df[c].std(), *boot_ci(df, c)) for c in COLS if c in df}, index=["mean", "std", "ci_lo", "ci_hi"]).T
        t.insert(0, "n_volumes", len(df)); t.to_csv(P.results / f"summary_test_{d}.csv"); summ[d] = t
        r_ = np.corrcoef(df.gt_vox, df.pred_vox)[0, 1] if len(df) > 2 else np.nan
        print(f"\n=== {d} internal test ({len(df)} volumes, {df.patient.nunique()} patients) | lesion-volume Pearson r = {r_:.4f} | distances in {cfg['unit']} ===")
        print(t.round(4).to_string())
        if qualitative:
            save_qualitative(m, files[d]["test"][:3], cache_dir, cfg, device, P.results / f"qualitative_{d}.png", d)
        del m
    if cross and len(diseases) == 2:
        a, b = diseases
        for src, dst in ((a, b), (b, a)):
            m = make_oct_model(device); load_weights(m, finals[src], device); m.eval()
            print(f"{src} model evaluated on {dst} test set - mean Dice: {validate_oct(m, files[dst]['test'], cache_dir, cfg, device):.4f}"); del m
    return summ


def save_qualitative(model, recs, cache_dir, cfg, device, path, disease):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(recs), 4, figsize=(16, 4 * len(recs)), squeeze=False)
    for i, rec in enumerate(recs):
        x, y = get_eval_case(rec, cache_dir); gt = y[0].numpy() > 0
        pr = infer_probs_oct(model, x[None].to(device), cfg, device)
        pred = (pr.argmax(0) == 1).cpu().numpy(); ent = binary_entropy(pr[1]).cpu().numpy()
        z = int(np.argwhere(gt)[:, 0].mean()) if gt.any() else gt.shape[0] // 2      # B-scan through the lesion (axis 0)
        for a, (t, im, cm, kw) in zip(ax[i], [("OCT B-scan", x[0].numpy()[z], "gray", {}), ("ground truth", gt[z], "gray", {}),
                                               ("E2 prediction", pred[z], "gray", {}), ("entropy", ent[z], "jet", dict(vmin=0, vmax=1))]):
            a.imshow(im, cmap=cm, **kw); a.set_title(f"{disease} {rec['id']}: {t}", fontsize=9); a.axis("off")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close(fig)
