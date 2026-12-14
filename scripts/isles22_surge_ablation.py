from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from tqdm.auto import tqdm

from monai.data import DataLoader, Dataset, list_data_collate
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.networks.nets import DynUNet
from monai.transforms import (
    Compose, CastToTyped, SpatialPadd, RandCropByPosNegLabeld,
    RandAffined, RandFlipd, RandGaussianNoised, RandGaussianSmoothd,
    RandAdjustContrastd, RandScaleIntensityd, RandShiftIntensityd,
)

VARIANTS = [
    "single_scale", "two_scales", "geodesic", "radius_env",
    "beta0", "beta1", "beta2", "agg_max", "agg_lse",
    "no_norm", "plain_entropy", "shuffled_env",
]

DEFAULTS = dict(
    seed=1, patch=96, num_samples=2, batch_size=1, iters_per_epoch=100,
    epochs=100, warmup_epochs=10, val_interval=10, num_workers=2,
    lr=3e-4, weight_decay=1e-5, lambda_surge=10.0,
    spacing=2.0, radii_mm=[6.0, 12.0, 24.0], tube_width=2,
    surface_samples=1024, min_surface_points=32, envelope_quantile=0.95,
    envelope_patches_per_volume=4, min_envelope_pairs=200,
    eval_overlap=0.5, eval_sw_batch=4,
)

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def load_split(split_path: Path, cache_dir: Path):
    split = json.loads(split_path.read_text(encoding="utf-8"))
    result = {}
    for part in ("train", "val", "test"):
        ids = split.get(part, [])
        cases = []
        for cid in ids:
            p = cache_dir / f"{cid}.pt"
            if p.exists():
                cases.append({"id": cid, "path": p})
            else:
                raise FileNotFoundError(f"Missing cached case {p}")
        result[part] = cases
    if not result["train"] or not result["val"] or not result["test"]:
        raise RuntimeError("Train, validation and test partitions must all be non-empty.")
    return result

def load_case(case):
    d = torch.load(case["path"], map_location="cpu", weights_only=False)
    x = d["image"].float()
    y = d["label"].long()
    if x.ndim != 4 or x.shape[0] != 2:
        raise ValueError(f"{case['id']}: expected image (2,D,H,W), got {tuple(x.shape)}")
    if y.ndim == 3:
        y = y.unsqueeze(0)
    return {"image": x, "label": y, "id": case["id"]}

def make_train_transform(cfg):
    p = cfg["patch"]
    keys = ["image", "label"]
    return Compose([
        CastToTyped(keys=keys, dtype=(torch.float32, torch.long)),
        SpatialPadd(keys=keys, spatial_size=(p, p, p)),
        RandCropByPosNegLabeld(
            keys=keys, label_key="label", spatial_size=(p, p, p),
            pos=2, neg=1, num_samples=cfg["num_samples"]),
        RandAffined(
            keys=keys, prob=0.3, rotate_range=(0.35,)*3,
            scale_range=(0.15,)*3, mode=("bilinear", "nearest"),
            padding_mode="border"),
        RandFlipd(keys=keys, prob=0.5, spatial_axis=0),
        RandFlipd(keys=keys, prob=0.5, spatial_axis=1),
        RandFlipd(keys=keys, prob=0.5, spatial_axis=2),
        RandGaussianNoised(keys="image", prob=0.15, std=0.05),
        RandGaussianSmoothd(
            keys="image", prob=0.1, sigma_x=(0.5, 1.0),
            sigma_y=(0.5, 1.0), sigma_z=(0.5, 1.0)),
        RandAdjustContrastd(keys="image", prob=0.15, gamma=(0.7, 1.5)),
        RandScaleIntensityd(keys="image", factors=0.25, prob=0.15),
        RandShiftIntensityd(keys="image", offsets=0.1, prob=0.15),
    ])

def make_loader(cases, cfg, seed):
    tfm = make_train_transform(cfg)
    tfm.set_random_state(seed)
    ds = Dataset([load_case(c) for c in cases], tfm)
    gen = torch.Generator().manual_seed(seed)
    sampler = torch.utils.data.RandomSampler(
        ds, replacement=True, num_samples=cfg["iters_per_epoch"], generator=gen)
    return DataLoader(
        ds, batch_size=cfg["batch_size"], sampler=sampler,
        num_workers=cfg["num_workers"], collate_fn=list_data_collate,
        persistent_workers=cfg["num_workers"] > 0)

def make_model(device):
    return DynUNet(
        spatial_dims=3, in_channels=2, out_channels=2,
        kernel_size=[3, 3, 3, 3, 3],
        strides=[1, 2, 2, 2, 2],
        upsample_kernel_size=[2, 2, 2, 2],
        norm_name=("INSTANCE", {"affine": True}),
        deep_supervision=True, deep_supr_num=2, res_block=True,
    ).to(device)

SEG_LOSS = DiceCELoss(
    to_onehot_y=True, softmax=True, include_background=False,
    batch=True, lambda_ce=1.0, lambda_dice=1.0)

def segmentation_loss(output, target):
    if output.ndim == 6:
        weights = [1.0, 0.5, 0.25][:output.shape[1]]
        loss = sum(w * SEG_LOSS(output[:, i].float(), target)
                   for i, w in enumerate(weights)) / sum(weights)
        return loss, output[:, 0]
    return SEG_LOSS(output.float(), target), output

def entropy_binary(p, eps=1e-7):
    p = p.clamp(eps, 1-eps)
    return -(p*torch.log(p) + (1-p)*torch.log(1-p)) / math.log(2.0)

def surface_voxels(mask):
    m = mask[None, None].float()
    eroded = -F.max_pool3d(-m, 3, 1, 1)
    return ((m-eroded) > 0.5)[0, 0]

def sample_surface(pred_mask, k, min_points):
    idx = surface_voxels(pred_mask).nonzero()
    if idx.shape[0] < min_points:
        return None
    if idx.shape[0] > k:
        idx = idx[torch.randperm(idx.shape[0], device=idx.device)[:k]]
    return idx

def geodesic_distance(points, radius_mm, spacing):
    """Approximate surface geodesic distances on a kNN graph of sampled surface points."""
    xyz = points.detach().cpu().numpy().astype(np.float64) * spacing
    n = len(xyz)
    if n <= 1:
        return np.zeros((n, n), dtype=np.float32)
    # Build a sparse graph from each point's 12 nearest Euclidean neighbours.
    diff = xyz[:, None, :] - xyz[None, :, :]
    d = np.sqrt((diff * diff).sum(-1))
    k = min(12, n-1)
    graph = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        nn = np.argpartition(d[i], k)[:k+1]
        nn = nn[nn != i][:k]
        graph[i, nn] = d[i, nn]
    graph = np.maximum(graph, graph.T)
    dist = dijkstra(csr_matrix(graph), directed=False, limit=radius_mm)
    return np.asarray(dist, dtype=np.float32)

def scale_terms(prob_fg, pred_mask, radii, cfg, geodesic=False):
    idx = sample_surface(pred_mask, cfg["surface_samples"], cfg["min_surface_points"])
    if idx is None:
        return None
    # Entropy is locally averaged around the predicted boundary.
    u = entropy_binary(prob_fg)
    w = cfg["tube_width"]
    ubar = F.avg_pool3d(
        u[None, None], 2*w+1, 1, w, count_include_pad=False)[0, 0]
    u_pts = ubar[idx[:, 0], idx[:, 1], idx[:, 2]]
    total_u = u_pts.sum() + 1e-8
    if geodesic:
        dmat = geodesic_distance(idx, max(radii), cfg["spacing"])
        dmat = torch.as_tensor(dmat, device=idx.device)
    else:
        pts = idx.float() * cfg["spacing"]
        dmat = torch.cdist(pts, pts)
    terms = []
    for radius in radii:
        neigh = (dmat <= radius).float()
        alpha = neigh.sum(1) / max(len(idx), 1)
        q = (neigh @ u_pts) / total_u
        terms.append((alpha, q))
    return terms

def fit_envelope(model, train_cases, cfg, device):
    """Fit one empirical envelope using training cases only."""
    model.eval()
    crop = Compose([
        SpatialPadd(keys=["image", "label"], spatial_size=(cfg["patch"],)*3),
        RandCropByPosNegLabeld(
            keys=["image", "label"], label_key="label",
            spatial_size=(cfg["patch"],)*3, pos=1, neg=0,
            num_samples=cfg["envelope_patches_per_volume"]),
    ])
    crop.set_random_state(cfg["seed"] + 901)
    alphas, qs = [], []
    with torch.no_grad():
        for case in tqdm(train_cases, desc="Fit envelope (train only)"):
            d = load_case(case)
            for patch in crop({"image": d["image"], "label": d["label"]}):
                x = patch["image"][None].to(device)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    out = model(x)
                _, logits = segmentation_loss(out, patch["label"][None].to(device))
                probs = torch.softmax(logits.float(), 1)[0]
                pred = probs.argmax(0) == 1
                terms = scale_terms(
                    probs[1], pred, cfg["radii_mm"], cfg, geodesic=False)
                if terms is None:
                    continue
                for a, q in terms:
                    alphas.append(a.cpu().numpy())
                    qs.append(q.cpu().numpy())
    if not alphas:
        raise RuntimeError(
            "No usable predicted surfaces for envelope fitting. "
            "Try reducing min_surface_points or checking the warm-up model.")
    a = np.concatenate(alphas)
    q = np.concatenate(qs)
    loga = np.log(np.clip(a, 1e-8, None))
    edges = np.linspace(loga.min(), loga.max()+1e-9, 11)
    xs, ys = [], []
    for i in range(10):
        take = (loga >= edges[i]) & (loga < edges[i+1])
        if take.sum() >= 20:
            xs.append(loga[take].mean())
            ys.append(np.log(np.quantile(q[take], cfg["envelope_quantile"])+1e-8))
    if len(xs) < 3:
        raise RuntimeError("Insufficient populated bins to fit the SURGE envelope.")
    beta, log_c0 = np.polyfit(xs, ys, 1)
    return (float(min(np.exp(log_c0), 1.0)),
            float(np.clip(beta, 0.05, 3.0)),
            int(len(a)))

def envelope(alpha, c0, beta):
    return c0 * alpha.clamp_min(1e-8).pow(beta)

def variant_spec(name, cfg):
    radii = list(cfg["radii_mm"])
    spec = dict(radii=radii, geodesic=False, beta=None, agg="mean",
                normalize=True, plain_entropy=False, shuffle=False,
                radius_env=False)
    if name == "single_scale":
        spec["radii"] = [radii[1]]
    elif name == "two_scales":
        spec["radii"] = [radii[0], radii[2]]
    elif name == "geodesic":
        spec["geodesic"] = True
    elif name == "radius_env":
        spec["radius_env"] = True
    elif name == "beta0":
        spec["beta"] = 0.0
    elif name == "beta1":
        spec["beta"] = 1.0
    elif name == "beta2":
        spec["beta"] = 2.0
    elif name == "agg_max":
        spec["agg"] = "max"
    elif name == "agg_lse":
        spec["agg"] = "lse"
    elif name == "no_norm":
        spec["normalize"] = False
    elif name == "plain_entropy":
        spec["plain_entropy"] = True
    elif name == "shuffled_env":
        spec["shuffle"] = True
    return spec

def surge_regularizer(logits, env, name, cfg):
    spec = variant_spec(name, cfg)
    probs = torch.softmax(logits.float(), 1)
    pred = probs.argmax(1)
    losses = []
    # fit_envelope returns (C0, beta, n_pairs); only the first two
    # values define the frozen envelope. Cached envelopes may contain just
    # (C0, beta), so slicing supports both representations.
    c0, beta_env = env[:2]
    for b in range(logits.shape[0]):
        terms = scale_terms(
            probs[b, 1], pred[b] == 1, spec["radii"], cfg,
            geodesic=spec["geodesic"])
        if terms is None:
            continue
        per_scale = []
        for si, (alpha, q) in enumerate(terms):
            if spec["plain_entropy"]:
                # Control: penalise mean boundary entropy, without a fitted envelope.
                per_scale.append(q.mean())
                continue
            beta = beta_env if spec["beta"] is None else spec["beta"]
            bound = envelope(alpha, c0, beta)
            if spec["radius_env"]:
                # Scale-specific envelope intercept: retain fitted slope, rescale
                # the bound by the relative radius to distinguish each scale.
                bound = bound * (spec["radii"][si] / max(cfg["radii_mm"]))
            if spec["shuffle"]:
                bound = bound[torch.randperm(bound.numel(), device=bound.device)]
            if spec["normalize"]:
                violation = torch.relu(q - bound)
            else:
                # Remove the alpha-normalisation from the concentration statistic.
                violation = torch.relu(q - bound) * alpha.clamp_min(1e-8)
            per_scale.append(violation.square().mean())
        stack = torch.stack(per_scale)
        if spec["agg"] == "max":
            losses.append(stack.max())
        elif spec["agg"] == "lse":
            losses.append(torch.logsumexp(stack, dim=0) - math.log(len(stack)))
        else:
            losses.append(stack.mean())
    if not losses:
        return logits.new_zeros(())
    return torch.stack(losses).mean()

@torch.no_grad()
def infer_probs(model, image, cfg):
    p = cfg["patch"]
    logits = sliding_window_inference(
        image, (p,p,p), cfg["eval_sw_batch"], model,
        overlap=cfg["eval_overlap"], mode="gaussian")
    return torch.softmax(logits.float(), 1)[0]

@torch.no_grad()
def validate(model, cases, cfg, device):
    model.eval()
    scores = []
    for c in cases:
        d = load_case(c)
        probs = infer_probs(model, d["image"][None].to(device), cfg)
        pred = probs.argmax(0) == 1
        gt = d["label"][0].to(device) > 0
        denom = pred.sum() + gt.sum()
        scores.append(float(2*(pred & gt).sum()/denom) if gt.any() else float("nan"))
    return float(np.nanmean(scores))

def train_epoch(model, loader, optimizer, scaler, cfg, device, env, variant):
    model.train()
    rec = {"loss": [], "seg": [], "surge": []}
    use_surge = env is not None and cfg["lambda_surge"] > 0
    for batch in loader:
        x = batch["image"].to(device)
        y = batch["label"].to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            out = model(x)
        seg, main_logits = segmentation_loss(out, y)
        loss = seg
        surge_value = torch.zeros((), device=device)
        if use_surge:
            surge_value = surge_regularizer(main_logits, env, variant, cfg)
            loss = loss + cfg["lambda_surge"] * surge_value
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
        scaler.step(optimizer)
        scaler.update()
        rec["loss"].append(float(loss.detach()))
        rec["seg"].append(float(seg.detach()))
        rec["surge"].append(float(surge_value.detach()))
    return {k: float(np.mean(v)) if v else 0.0 for k,v in rec.items()}

def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")

def train_shared_warmup(cases, cfg, out_dir, device):
    ckpt = out_dir / "shared_warmup.pt"
    log_path = out_dir / "shared_warmup_log.json"
    if ckpt.exists():
        print(f"Using existing shared warm-up: {ckpt}")
        return torch.load(ckpt, map_location=device, weights_only=False)["model"]
    seed_everything(cfg["seed"])
    model = make_model(device)
    loader = make_loader(cases["train"], cfg, cfg["seed"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["warmup_epochs"])
    scaler = torch.amp.GradScaler("cuda")
    logs = []
    for ep in range(cfg["warmup_epochs"]):
        t0 = time.time()
        tr = train_epoch(model, loader, opt, scaler, cfg, device, None, "full")
        sched.step()
        val = validate(model, cases["val"], cfg, device)
        logs.append(dict(epoch=ep+1, **tr, val_dice=val, seconds=time.time()-t0))
        print(f"[warm-up] {ep+1}/{cfg['warmup_epochs']} seg={tr['seg']:.4f} val_dice={val:.4f}")
        torch.save({"model": model.state_dict(), "epoch": ep+1}, ckpt)
        save_json(log_path, logs)
    return model.state_dict()

def run_variant(name, init_state, env, cases, cfg, out_dir, device):
    run_dir = out_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / "best.pt"
    last_path = run_dir / "last.pt"
    log_path = run_dir / "log.json"
    if best_path.exists() and (run_dir / "result.json").exists():
        print(f"[{name}] already complete; skipping.")
        return json.loads((run_dir / "result.json").read_text())
    seed_everything(cfg["seed"] + (VARIANTS.index(name) if name in VARIANTS else len(VARIANTS)) + 1)
    model = make_model(device)
    model.load_state_dict(init_state)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"]-cfg["warmup_epochs"])
    scaler = torch.amp.GradScaler("cuda")
    variant_seed = cfg["seed"] + (VARIANTS.index(name) if name in VARIANTS else len(VARIANTS)) + 101
    loader = make_loader(cases["train"], cfg, variant_seed)
    start, best, logs = 0, -1.0, []
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        start, best, logs = state["epoch"]+1, state["best"], state["logs"]
        print(f"[{name}] resume at epoch {start+cfg['warmup_epochs']}")
    for local_ep in range(start, cfg["epochs"]-cfg["warmup_epochs"]):
        ep = cfg["warmup_epochs"] + local_ep
        t0 = time.time()
        tr = train_epoch(model, loader, opt, scaler, cfg, device, env, name)
        sched.step()
        rec = dict(epoch=ep+1, **tr, seconds=time.time()-t0)
        if (ep+1) % cfg["val_interval"] == 0 or ep+1 == cfg["epochs"]:
            vd = validate(model, cases["val"], cfg, device)
            rec["val_dice"] = vd
            if np.isfinite(vd) and vd > best:
                best = vd
                torch.save(model.state_dict(), best_path)
        logs.append(rec)
        torch.save({"model":model.state_dict(), "optimizer":opt.state_dict(),
                    "scheduler":sched.state_dict(), "epoch":local_ep,
                    "best":best, "logs":logs}, last_path)
        print(f"[{name}] epoch {ep+1}/{cfg['epochs']} loss={tr['loss']:.4f} "
              f"seg={tr['seg']:.4f} surge={tr['surge']:.5f}" +
              (f" val_dice={rec['val_dice']:.4f}" if "val_dice" in rec else ""))
    if not best_path.exists():
        raise RuntimeError(f"{name}: no validation checkpoint selected.")
    save_json(log_path, logs)
    # Test is only touched after best checkpoint selection.
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False))
    test_dice = []
    model.eval()
    for c in tqdm(cases["test"], desc=f"test {name}"):
        d = load_case(c)
        probs = infer_probs(model, d["image"][None].to(device), cfg)
        pred = probs.argmax(0) == 1
        gt = d["label"][0].to(device) > 0
        den = pred.sum()+gt.sum()
        test_dice.append(float(2*(pred & gt).sum()/den) if gt.any() else float("nan"))
    result = dict(
        variant=name, best_val_dice=float(best),
        test_dice_mean=float(np.nanmean(test_dice)),
        test_dice_std=float(np.nanstd(test_dice, ddof=1)) if np.sum(np.isfinite(test_dice)) > 1 else float("nan"),
        n_test_cases=len(test_dice), envelope_C0=env[0], envelope_beta=env[1])
    save_json(run_dir / "result.json", result)
    pd.DataFrame({"case_id":[c["id"] for c in cases["test"]], "dice":test_dice}).to_csv(run_dir/"test_per_case.csv", index=False)
    return result

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, required=True,
                    help="Directory containing <case_id>.pt files (e.g. .../sp2.0)")
    ap.add_argument("--split-file", type=Path, required=True,
                    help="Existing split_isles22.json from your ISLES pipeline")
    ap.add_argument("--out-dir", type=Path, default=Path("results/isles22_surge_ablation"))
    ap.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--warmup-epochs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--iters-per-epoch", type=int, default=100)
    ap.add_argument("--spacing", type=float, default=2.0)
    ap.add_argument("--lambda-surge", type=float, default=10.0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("CUDA requested but unavailable.")
    device = torch.device(args.device)
    cfg = dict(DEFAULTS)
    cfg.update(seed=args.seed, epochs=args.epochs, warmup_epochs=args.warmup_epochs,
               num_workers=args.workers, iters_per_epoch=args.iters_per_epoch,
               spacing=args.spacing, lambda_surge=args.lambda_surge)
    if cfg["epochs"] <= cfg["warmup_epochs"]:
        raise ValueError("--epochs must exceed --warmup-epochs.")
    cache_dir = args.cache_dir.expanduser().resolve()
    split_file = args.split_file.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = load_split(split_file, cache_dir)
    # Guard against accidental case overlap.
    ids = {k:{c["id"] for c in v} for k,v in cases.items()}
    assert not (ids["train"] & ids["val"] or ids["train"] & ids["test"] or ids["val"] & ids["test"])
    save_json(out_dir/"config.json", cfg)
    print("Cases:", {k:len(v) for k,v in cases.items()})
    print("Variants:", args.variants)
    print("Device:", device)
    # A single common warm-up checkpoint ensures all variants start identically.
    init_state = train_shared_warmup(cases, cfg, out_dir, device)
    warmup_model = make_model(device)
    warmup_model.load_state_dict(init_state)
    env_path = out_dir/"envelope_train_only.json"
    if env_path.exists():
        env_j = json.loads(env_path.read_text())
        env = (float(env_j["C0"]), float(env_j["beta"]))
    else:
        env = fit_envelope(warmup_model, cases["train"], cfg, device)
        save_json(env_path, dict(C0=env[0], beta=env[1], n_pairs=env[2],
                                 fitted_on="training partition only"))
    print(f"Frozen envelope: C0={env[0]:.5f}, beta={env[1]:.4f}; fitted on train only")
    del warmup_model
    rows = []
    for name in args.variants:
        rows.append(run_variant(name, init_state, env, cases, cfg, out_dir, device))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    # Full SURGE reference is the ordinary three-scale / fitted-beta / mean-aggregation model.
    # Train it as a separate run so it is directly comparable to the ablation branches.
    if "full" not in args.variants:
        rows.append(run_variant("full", init_state, env, cases, cfg, out_dir, device))
    table = pd.DataFrame(rows)
    table.to_csv(out_dir/"ablation_results.csv", index=False)
    table.to_latex(out_dir/"ablation_results.tex", index=False, float_format="%.4f")
    print("\n", table.to_string(index=False))
    print("\nSaved results to:", out_dir)

if __name__ == "__main__":
    main()


