from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_erosion, distance_transform_edt
from monai.data import DataLoader, Dataset, list_data_collate
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.networks.nets import DynUNet
from monai.transforms import (
    Compose, CastToTyped, SpatialPadd, RandCropByLabelClassesd,
    RandFlipd, RandAffined, RandGaussianNoised, RandScaleIntensityd,
    RandShiftIntensityd,
)
from torch.amp import GradScaler, autocast


# ------------------------------ configuration ------------------------------

DEFAULT = dict(lam=10.0, tube_mm=2.0, K=1024, q=0.95, warm=10)
GROUP_VALUES = {
    "lambda": ("lam", [1.0, 3.0, 10.0, 30.0]),
    "tube": ("tube_mm", [1.0, 2.0, 4.0]),
    "K": ("K", [512, 1024, 2048]),
    "quantile": ("q", [0.90, 0.95, 0.99]),
    "warmup": ("warm", [10, 25, 40]),
}
WARMUPS = [10, 25, 40]
RADII_MM = (6.0, 12.0, 24.0)  # ISLES lesion boundary scales


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--split-file", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--iters-per-epoch", type=int, default=100)
    p.add_argument("--patch", type=int, default=96)
    p.add_argument("--num-samples", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--val-interval", type=int, default=10)
    p.add_argument("--spacing-mm", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--groups", nargs="+", default=list(GROUP_VALUES),
                   choices=list(GROUP_VALUES))
    p.add_argument("--force-baseline", action="store_true")
    return p.parse_args()


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split(split_path: Path, cache_dir: Path):
    split = json.loads(split_path.read_text())
    result = {}
    for part in ("train", "val", "test"):
        ids = split[part]
        cases = []
        for cid in ids:
            path = cache_dir / f"{cid}.pt"
            if not path.exists():
                raise FileNotFoundError(f"Missing cached case: {path}")
            cases.append({"id": str(cid), "path": str(path)})
        result[part] = cases
    return result


def load_case(rec):
    d = torch.load(rec["path"], map_location="cpu", weights_only=False)
    image = torch.as_tensor(d["image"]).float()
    label = torch.as_tensor(d["label"]).long()
    if image.ndim != 4 or image.shape[0] != 2:
        raise ValueError(f"{rec['id']}: expected image [2,D,H,W], got {tuple(image.shape)}")
    if label.ndim == 4 and label.shape[0] == 1:
        label = label[0]
    if label.ndim != 3:
        raise ValueError(f"{rec['id']}: expected label [D,H,W] or [1,D,H,W]")
    label = (label > 0).long()
    return {"image": image, "label": label.unsqueeze(0), "id": rec["id"]}


class CachedDataset(Dataset):
    def __init__(self, records, transform=None):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        d = load_case(self.records[index])
        return self.transform(d) if self.transform else d


def build_train_loader(records, args, seed):
    keys = ["image", "label"]
    tfm = Compose([
        CastToTyped(keys=keys, dtype=(torch.float32, torch.long)),
        SpatialPadd(keys=keys, spatial_size=(args.patch,) * 3),
        RandCropByLabelClassesd(
            keys=keys, label_key="label", spatial_size=(args.patch,) * 3,
            ratios=[1, 2], num_classes=2, num_samples=args.num_samples,
        ),
        RandFlipd(keys=keys, prob=0.5, spatial_axis=0),
        RandFlipd(keys=keys, prob=0.5, spatial_axis=1),
        RandFlipd(keys=keys, prob=0.5, spatial_axis=2),
        RandAffined(keys=keys, prob=0.2, rotate_range=(0.17,)*3,
                    scale_range=(0.1,)*3, mode=("bilinear", "nearest"),
                    padding_mode="border"),
        RandScaleIntensityd(keys="image", factors=0.1, prob=0.5),
        RandShiftIntensityd(keys="image", offsets=0.1, prob=0.5),
        RandGaussianNoised(keys="image", prob=0.2, std=0.01),
    ])
    tfm.set_random_state(seed)
    ds = CachedDataset(records, tfm)
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=1, shuffle=True, num_workers=args.num_workers,
                      collate_fn=list_data_collate, generator=gen,
                      persistent_workers=args.num_workers > 0)


def build_model(device):
    # Match the ISLES project DynUNet configuration.
    return DynUNet(
        spatial_dims=3, in_channels=2, out_channels=2,
        kernel_size=[(3, 3, 3)] * 5,
        strides=[(1, 1, 1), (2, 2, 2), (2, 2, 2), (2, 2, 2), (2, 2, 2)],
        upsample_kernel_size=[(2, 2, 2)] * 4,
        norm_name=("INSTANCE", {"affine": True}),
        deep_supervision=True, deep_supr_num=3,
        res_block=True,
    ).to(device)


def main_logits(output):
    if isinstance(output, (tuple, list)):
        output = output[0]

    # DynUNet deep supervision:
    # [B, deep_supervision_heads, C, D, H, W]
    if output.ndim == 6:
        output = output[:, 0]

    return output

def seg_loss_fn(logits, target):
    return DiceCELoss(to_onehot_y=True, softmax=True)(logits, target)


def surface_voxels(mask):
    m = mask[None, None].float()
    eroded = -F.max_pool3d(-m, 3, 1, 1)
    return ((m - eroded) > 0.5)[0, 0]


def binary_entropy(p, eps=1e-7):
    p = p.clamp(eps, 1 - eps)
    return -(p * p.log() + (1 - p) * (1 - p).log()) / math.log(2.0)


def surge_terms(p_lesion, pred_mask, radius_mm, K, tube_mm, spacing, min_pts=64):
    """Return (alpha, q) pairs for each physical radius; geometry is detached."""
    with torch.no_grad():
        idx = surface_voxels(pred_mask).nonzero()
        n = idx.shape[0]
        if n < min_pts:
            return None
        if n > K:
            idx = idx[torch.randperm(n, device=idx.device)[:K]]
        pts = idx.float() * spacing
        dist = torch.cdist(pts, pts)
        neigh = [(dist <= r).float() for r in radius_mm]
        alpha = [a.sum(1) / idx.shape[0] for a in neigh]
    # Convert physical tube half-width to voxel half-width (isotropic cache).
    half = max(1, int(round(tube_mm / spacing)))
    u = binary_entropy(p_lesion)
    ubar = F.avg_pool3d(u[None, None], 2 * half + 1, 1, half,
                        count_include_pad=False)[0, 0]
    # Keep this gather differentiable: SURGE must backpropagate through local entropy.
    sampled_u = ubar[idx[:, 0], idx[:, 1], idx[:, 2]]
    total = sampled_u.sum() + 1e-8
    q = [(a @ sampled_u) / total for a in neigh]
    return list(zip(alpha, q))


def envelope(x, c0, beta):
    return c0 * x.clamp_min(1e-8).pow(beta)


def fit_envelope(pairs, quantile, nbins=10):
    if not pairs:
        return (1.0, 1.0)
    x = torch.cat([a.detach().cpu() for a, _ in pairs]).numpy()
    q = torch.cat([b.detach().cpu() for _, b in pairs]).numpy()
    lx = np.log(np.clip(x, 1e-8, None))
    edges = np.linspace(lx.min(), lx.max() + 1e-9, nbins + 1)
    xs, ys = [], []
    for i in range(nbins):
        sel = (lx >= edges[i]) & (lx < edges[i + 1])
        if sel.sum() >= 20:
            xs.append(float(lx[sel].mean()))
            ys.append(float(np.log(np.quantile(q[sel], quantile) + 1e-8)))
    if len(xs) < 3:
        return (1.0, 1.0)
    beta, logc = np.polyfit(xs, ys, 1)
    return (float(min(np.exp(logc), 1.0)), float(np.clip(beta, 0.05, 3.0)))


@torch.no_grad()
def infer_probs(model, image, args, device):
    model.eval()
    x = image.unsqueeze(0).to(device)
    use_amp = args.amp and device.type == "cuda"
    with autocast(device_type=device.type, enabled=use_amp):
        out = sliding_window_inference(
            x, roi_size=(args.patch,) * 3, sw_batch_size=4,
            predictor=model, overlap=0.5, mode="gaussian",
        )
    return torch.softmax(main_logits(out).float(), dim=1)[0]


def dice_score(pred, gt):
    denom = pred.sum() + gt.sum()
    if denom == 0:
        return float("nan")
    return float(2.0 * (pred & gt).sum() / denom)


@torch.no_grad()
def validate(model, records, args, device):
    vals = []
    for rec in records:
        d = load_case(rec)
        probs = infer_probs(model, d["image"], args, device)
        pred = probs.argmax(0).cpu()
        gt = d["label"][0].cpu().bool()
        vals.append(dice_score(pred.bool(), gt))
    return float(np.nanmean(vals))


def make_optimizer(model, args):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = GradScaler("cuda", enabled=args.amp and torch.cuda.is_available())
    return opt, sched, scaler


def run_epoch(model, loader, opt, scaler, args, device, env=None, lam=0.0,
              tube_mm=DEFAULT["tube_mm"], K=DEFAULT["K"]):
    model.train()
    losses, surges = [], []
    for step, batch in enumerate(loader):
        if step >= args.iters_per_epoch:
            break
        x = batch["image"].to(device)
        y = batch["label"].to(device)
        print("BATCH IMAGE:", tuple(x.shape))
        print("BATCH LABEL:", tuple(y.shape))
        use_amp = args.amp and device.type == "cuda"
        opt.zero_grad(set_to_none=True)
        with autocast(device_type=device.type, enabled=use_amp):
            out = model(x)
            logits = main_logits(out)
            print("RAW MODEL OUTPUT:", tuple(out.shape))
            print("SELECTED LOGITS:", tuple(logits.shape))
        loss_seg = seg_loss_fn(logits.float(), y)
        loss = loss_seg
        surge_value = 0.0
        if env is not None:
            probs = torch.softmax(logits.float(), dim=1)
            total = logits.new_zeros((), dtype=torch.float32)
            count = 0
            for b in range(probs.shape[0]):
                terms = surge_terms(
                    probs[b, 1], (probs[b, 1] >= probs[b, 0]).detach(),
                    RADII_MM, K, tube_mm, args.spacing_mm,
                )
                if terms is None:
                    continue
                c0, beta = env
                for alpha, q in terms:
                    total = total + torch.relu(q - envelope(alpha, c0, beta)).square().mean()
                    count += 1
            surge_value = float((total / max(count, 1)).detach())
            loss = loss_seg + lam * total / max(count, 1)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(float(loss.detach()))
        if env is not None:
            surges.append(surge_value)
    if not losses:
        raise RuntimeError("No training batches were produced.")
    return float(np.mean(losses)), float(np.mean(surges)) if surges else 0.0


def save_state(path, model, opt, sched, scaler, epoch, best, log):
    torch.save({
        "model": model.state_dict(), "opt": opt.state_dict(),
        "sched": sched.state_dict(), "scaler": scaler.state_dict(),
        "epoch": epoch, "best": best, "log": log,
    }, path)


def load_state(path, model, opt=None, sched=None, scaler=None, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    if opt is not None:
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
    return ck


def train_plain_baseline(records, args, device, out):
    """Train a 100-epoch plain CE+Dice baseline and save warm-up states."""
    base = out / "baseline"
    base.mkdir(parents=True, exist_ok=True)
    best_path, last_path = base / "best.pt", base / "last.pt"
    warm_dir = base / "warm"
    warm_dir.mkdir(exist_ok=True)
    warm_paths = {w: warm_dir / f"warm_{w}.pt" for w in WARMUPS}
    if best_path.exists() and all(p.exists() for p in warm_paths.values()) and not args.force_baseline:
        print(f"[baseline] reusing {best_path}")
        return best_path, warm_paths

    model = build_model(device)
    opt, sched, scaler = make_optimizer(model, args)
    start, best, log = 0, -1.0, []
    if last_path.exists() and not args.force_baseline:
        ck = load_state(last_path, model, opt, sched, scaler, device)
        start, best, log = ck["epoch"] + 1, ck["best"], ck["log"]
        print(f"[baseline] resuming at epoch {start}")
    for ep in range(start, args.epochs):
        loader = build_train_loader(records, args, args.seed + ep)
        loss, _ = run_epoch(model, loader, opt, scaler, args, device)
        sched.step()
        rec = {"epoch": ep + 1, "loss": loss}
        if (ep + 1) % args.val_interval == 0 or ep + 1 == args.epochs:
            val = validate(model, SPLITS["val"], args, device)
            rec["val_lesion_dice"] = val
            if val > best:
                best = val
                torch.save(model.state_dict(), best_path)
        log.append(rec)
        save_state(last_path, model, opt, sched, scaler, ep, best, log)
        if ep + 1 in warm_paths:
            torch.save({
                "model": model.state_dict(), "opt": opt.state_dict(),
                "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                "epoch": ep, "best": best, "log": copy.deepcopy(log),
            }, warm_paths[ep + 1])
        print(f"[baseline] epoch {ep+1}/{args.epochs} loss={loss:.4f}" +
              (f" val_dice={rec['val_lesion_dice']:.4f}" if "val_lesion_dice" in rec else ""))
    return best_path, warm_paths


@torch.no_grad()
def collect_envelope_pairs(model, records, args, device, tube_mm, K):
    pairs = []
    model.eval()
    for rec in records:
        d = load_case(rec)
        probs = infer_probs(model, d["image"], args, device)
        pred = probs.argmax(0) == 1
        terms = surge_terms(probs[1], pred, RADII_MM, K, tube_mm, args.spacing_mm)
        if terms:
            pairs.extend(terms)
    return pairs


def build_envelopes(baseline_path, records, args, device, out, variants):
    env_path = out / "envelopes.json"
    if env_path.exists():
        saved = json.loads(env_path.read_text())
        expected = {variant_name(v) for v in variants.values()}
        if all(k in saved for k in expected):
            print("[envelopes] reusing saved envelopes")
            return {k: tuple(saved[k]) for k in saved}
    model = build_model(device)
    model.load_state_dict(torch.load(baseline_path, map_location=device, weights_only=True))
    model.eval()
    # The reference baseline is evaluated on a fixed subset of training + all validation cases.
    env_records = records["train"][:30] + records["val"]
    envs = {}
    combos = sorted({(v["tube_mm"], v["K"], v["q"]) for v in variants.values()})
    for tube_mm, K, quantile in combos:
        pairs = collect_envelope_pairs(model, env_records, args, device, tube_mm, K)
        env = fit_envelope(pairs, quantile)
        key = variant_name(dict(DEFAULT, tube_mm=tube_mm, K=K, q=quantile))
        envs[key] = env
        print(f"[envelope] tube={tube_mm:g}mm K={K} q={quantile:g}: C0={env[0]:.5f}, beta={env[1]:.4f}")
    env_path.write_text(json.dumps({k: list(v) for k, v in envs.items()}, indent=2))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return envs


def variant_name(v):
    return f"lam{v['lam']:g}_tube{v['tube_mm']:g}mm_K{v['K']}_q{v['q']:g}_w{v['warm']}"


def make_variants(groups):
    variants = {}
    for group in groups:
        key, values = GROUP_VALUES[group]
        for value in values:
            v = dict(DEFAULT)
            v[key] = value
            variants[variant_name(v)] = v
    return variants


def surface_metrics(pred, gt, spacing):
    if not pred.any() or not gt.any():
        return float("nan")
    pts = np.argwhere(pred | gt)
    lo = np.maximum(pts.min(0) - 3, 0)
    hi = np.minimum(pts.max(0) + 4, np.array(pred.shape))
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    a, b = pred[sl], gt[sl]
    sa = a & ~binary_erosion(a, border_value=1)
    sb = b & ~binary_erosion(b, border_value=1)
    if not sa.any() or not sb.any():
        return float("nan")
    dab = distance_transform_edt(~sb, sampling=(spacing,) * 3)[sa]
    dba = distance_transform_edt(~sa, sampling=(spacing,) * 3)[sb]
    return float(np.percentile(np.concatenate([dab, dba]), 95))


def ece_binary(prob, target, bins=15):
    prob = prob.reshape(-1).float()
    target = target.reshape(-1).float()
    idx = torch.clamp((prob * bins).long(), max=bins - 1)
    ece = torch.zeros((), device=prob.device)
    for b in range(bins):
        mask = idx == b
        if mask.any():
            ece += mask.float().mean() * (prob[mask].mean() - target[mask].mean()).abs()
    return float(ece)


@torch.no_grad()
def evaluate_test(model, records, args, device, env_ref):
    rows = []
    for rec in records:
        d = load_case(rec)
        probs = infer_probs(model, d["image"], args, device)
        pred = probs.argmax(0) == 1
        gt = d["label"][0].to(device).bool()
        dice = dice_score(pred, gt)
        hd95 = surface_metrics(pred.cpu().numpy(), gt.cpu().numpy(), args.spacing_mm)
        ece = ece_binary(probs[1], gt)
        terms = surge_terms(probs[1], pred, RADII_MM, DEFAULT["K"],
                            DEFAULT["tube_mm"], args.spacing_mm)
        violation = float("nan")
        if terms:
            c0, beta = env_ref
            rates = [float((q > envelope(a, c0, beta)).float().mean()) for a, q in terms]
            violation = float(np.mean(rates))
        rows.append({"case": rec["id"], "lesion_dice": dice, "lesion_hd95_mm": hd95,
                     "lesion_ece": ece, "envelope_violation_rate": violation})
    return rows


def run_variant(name, v, env, warm_paths, records, args, device, out, env_ref):
    d = out / "variants" / name
    d.mkdir(parents=True, exist_ok=True)
    result_path, last_path, best_path = d / "result.json", d / "last.pt", d / "best.pt"
    if result_path.exists():
        print(f"[{name}] result exists; skipping")
        return json.loads(result_path.read_text())

    model = build_model(device)
    opt, sched, scaler = make_optimizer(model, args)
    start, best, log = 0, -1.0, []
    if last_path.exists():
        ck = load_state(last_path, model, opt, sched, scaler, device)
        start, best, log = ck["epoch"] + 1, ck["best"], ck["log"]
        print(f"[{name}] resuming at epoch {start}")
    else:
        ck = load_state(warm_paths[v["warm"]], model, opt, sched, scaler, device)
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start = ck["epoch"] + 1

    for ep in range(start, args.epochs):
        loader = build_train_loader(records["train"], args, args.seed + ep)
        loss, surge = run_epoch(model, loader, opt, scaler, args, device,
                                env=env, lam=v["lam"], tube_mm=v["tube_mm"], K=v["K"])
        sched.step()
        rec = {"epoch": ep + 1, "loss": loss, "surge": surge}
        if (ep + 1) % args.val_interval == 0 or ep + 1 == args.epochs:
            val = validate(model, records["val"], args, device)
            rec["val_lesion_dice"] = val
            if val > best:
                best = val
                torch.save(model.state_dict(), best_path)
        log.append(rec)
        save_state(last_path, model, opt, sched, scaler, ep, best, log)
        print(f"[{name}] epoch {ep+1}/{args.epochs} loss={loss:.4f} surge={surge:.5f}" +
              (f" val_dice={rec['val_lesion_dice']:.4f}" if "val_lesion_dice" in rec else ""))

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    test_rows = evaluate_test(model, records["test"], args, device, env_ref)
    pd.DataFrame(test_rows).to_csv(d / "per_case_test.csv", index=False)
    df = pd.DataFrame(test_rows)
    result = {
        "variant": v, "best_val_lesion_dice": best,
        "test_lesion_dice": float(df["lesion_dice"].mean()),
        "test_lesion_hd95_mm": float(df["lesion_hd95_mm"].mean()),
        "test_lesion_ece": float(df["lesion_ece"].mean()),
        "test_envelope_violation_rate": float(df["envelope_violation_rate"].mean()),
    }
    result_path.write_text(json.dumps(result, indent=2))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main():
    global SPLITS
    args = parse_args()
    seed_all(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    cache_dir, split_path, out = Path(args.cache_dir), Path(args.split_file), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records = load_split(split_path, cache_dir)
    SPLITS = records
    print("ISLES-2022 cases:", {k: len(v) for k, v in records.items()})
    print("Device:", device, "| cache:", cache_dir)
    print("Default:", DEFAULT, "| groups:", args.groups)

    baseline_path, warm_paths = train_plain_baseline(records["train"], args, device, out)
    variants = make_variants(args.groups)
    envs = build_envelopes(baseline_path, records, args, device, out, variants)
    default_key = variant_name(DEFAULT)
    if default_key not in envs:
        # Ensure the default estimator/envelope exists even if only a subset of groups was selected.
        default_variant = {default_key: dict(DEFAULT)}
        extra = build_envelopes(baseline_path, records, args, device, out, default_variant)
        envs.update(extra)
    env_ref = envs[default_key]

    results = []
    for name, v in variants.items():
        env_key = variant_name(dict(DEFAULT, tube_mm=v["tube_mm"], K=v["K"], q=v["q"]))
        result = run_variant(name, v, envs[env_key], warm_paths, records,
                             args, device, out, env_ref)
        results.append(result)
    df = pd.DataFrame([{
        "variant": r["variant"],
        "lambda": r["variant"]["lam"],
        "tube_mm": r["variant"]["tube_mm"],
        "K": r["variant"]["K"],
        "quantile": r["variant"]["q"],
        "warmup_epochs": r["variant"]["warm"],
        "best_val_lesion_dice": r["best_val_lesion_dice"],
        "test_lesion_dice": r["test_lesion_dice"],
        "test_lesion_hd95_mm": r["test_lesion_hd95_mm"],
        "test_lesion_ece": r["test_lesion_ece"],
        "test_envelope_violation_rate": r["test_envelope_violation_rate"],
    } for r in results])
    df.to_csv(out / "isles22_surge_hyperparameter_sensitivity.csv", index=False)
    print("\nSensitivity results:")
    print(df.to_string(index=False))
    print("\nSaved:", out / "isles22_surge_hyperparameter_sensitivity.csv")


if __name__ == "__main__":
    main()
