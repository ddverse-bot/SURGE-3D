import argparse
import json
import math
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from scipy.ndimage import binary_erosion, distance_transform_edt
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
    Spacingd, ResampleToMatchd,
)
from monai.networks.nets import DynUNet
from monai.inferers import sliding_window_inference
from tqdm.auto import tqdm

SPACING = 2.0
PATCH = (96, 96, 96)
TTA_FLIPS = [(), (2,), (3,), (4,)]
EVAL_OVERLAP = 0.5
METHODS = ["ce_dice", "focal", "ls", "svls", "mbls", "nacl", "boundary"]
LABELS = {
    "SURGE3D": "SURGE-3D",
    "ce_dice": "CE + Dice",
    "focal": "Focal + Dice",
    "ls": "Label smoothing + Dice",
    "svls": "SVLS + Dice",
    "mbls": "MbLS + Dice",
    "nacl": "NACL reconstruction + Dice",
    "boundary": "CE + Dice + boundary",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--soop-dir", type=Path, required=True)
    p.add_argument("--baseline-root", type=Path, required=True)
    p.add_argument("--surge-root", type=Path, required=True,
                   help="Root containing E2_dwi-adc_lam10_f0_s<seed> directories.")
    p.add_argument("--surge-checkpoint-name", default="last.pt",
                   choices=["last.pt", "best.pt"],
                   help="Use the same checkpoint policy across all SURGE seeds.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--limit-cases", type=int, default=0,
                   help="Optional quick test; 0 evaluates every complete case.")
    return p.parse_args()


def make_model(device):
    return DynUNet(
        spatial_dims=3, in_channels=2, out_channels=2,
        kernel_size=[3, 3, 3, 3, 3],
        strides=[1, 2, 2, 2, 2],
        upsample_kernel_size=[2, 2, 2, 2],
        norm_name=("INSTANCE", {"affine": True}),
        deep_supervision=True, deep_supr_num=2, res_block=True,
    ).to(device)


def discover_cases(root):
    masks = sorted(root.glob(
        "derivatives/lesion_masks/sub-*/dwi/*_space-TRACE_desc-lesionAcute_mask.nii*"
    ))
    cases, missing = [], []
    for mask in masks:
        subject = mask.parents[1].name
        dwi_dir = root / subject / "dwi"
        trace = dwi_dir / f"{subject}_rec-TRACE_dwi.nii.gz"
        adc = dwi_dir / f"{subject}_rec-ADC_dwi.nii.gz"
        if trace.is_file() and adc.is_file() and mask.is_file() and mask.stat().st_size:
            cases.append({"id": subject, "trace": str(trace),
                          "adc": str(adc), "label": str(mask)})
        else:
            missing.append(subject)
    if missing:
        print(f"[note] {len(missing)} mask subjects skipped: missing TRACE/ADC/mask.")
    if not cases:
        raise RuntimeError("No complete SOOP TRACE + ADC + acute-mask cases found.")
    return cases


def make_transform():
    keys = ["trace", "adc", "label"]
    return Compose([
        LoadImaged(keys=keys, image_only=True),
        EnsureChannelFirstd(keys=keys),
        Orientationd(keys=keys, axcodes="RAS"),
        Spacingd(keys=["trace"], pixdim=(SPACING, SPACING, SPACING), mode="bilinear"),
        ResampleToMatchd(
            keys=["adc", "label"], key_dst="trace",
            mode=("bilinear", "nearest"),
        ),
    ])


def zscore_channel(x, brain):
    valid = brain & (x > 0)
    v = x[valid if int(valid.sum()) > 1000 else brain]
    if v.numel() == 0:
        raise ValueError("No valid voxels available for intensity normalization.")
    mu, sd = float(v.mean()), float(v.std())
    return ((x - mu) / (sd + 1e-6)).clamp(-5, 5) * brain


def preprocess_case(case, transform):
    d = transform({
        "trace": case["trace"], "adc": case["adc"], "label": case["label"]
    })
    trace = d["trace"].as_tensor()[0].float()
    adc = d["adc"].as_tensor()[0].float()
    gt = d["label"].as_tensor()[0] > 0.5

    brain = (trace > 0) | (adc > 0)
    if int(brain.sum()) < 1000:
        raise ValueError(f"{case['id']}: fewer than 1,000 brain voxels.")
    if not bool(gt.any()):
        raise ValueError(f"{case['id']}: acute mask is empty after resampling.")

    # Match ISLES cache preprocessing: crop brain bbox with 4-voxel margin,
    # then per-channel per-subject z-score within brain, clipped to [-5, 5].
    idx = torch.nonzero(brain)
    mn = (idx.min(0).values - 4).clamp(min=0)
    mx = torch.minimum(idx.max(0).values + 5, torch.tensor(brain.shape))
    sl = tuple(slice(int(a), int(b)) for a, b in zip(mn, mx))
    trace, adc, gt, brain = trace[sl], adc[sl], gt[sl], brain[sl]

    image = torch.stack([
        zscore_channel(trace, brain),
        zscore_channel(adc, brain),
    ]).float()
    return image, gt.bool()


def load_weights(path, model, device, baseline=False):
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    obj = torch.load(path, map_location=device, weights_only=False)

    # Baseline last.pt is a resumable training bundle; model state is obj["model"].
    # SURGE best.pt is a raw state_dict (also tolerate common wrapper keys).
    if isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
        state = obj["model"]
    elif isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        state = obj["state_dict"]
    else:
        state = obj

    if not isinstance(state, dict):
        raise TypeError(f"Unrecognized checkpoint structure: {path}")
    if state and all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model


@torch.inference_mode()
def infer_probs(model, image, device):
    model.eval()
    acc = None
    for dims in TTA_FLIPS:
        x = torch.flip(image, dims) if dims else image
        with torch.autocast("cuda", dtype=torch.float16,
                            enabled=(device.type == "cuda")):
            logits = sliding_window_inference(
                x, PATCH, 4, model, overlap=EVAL_OVERLAP, mode="gaussian"
            )
        probs = torch.softmax(logits.float(), dim=1)
        if dims:
            probs = torch.flip(probs, dims)
        acc = probs if acc is None else acc + probs
    return (acc / len(TTA_FLIPS))[0]


def surface_metrics(pred, gt, spacing=(SPACING, SPACING, SPACING), tol=2.0):
    if not pred.any() or not gt.any():
        return {"hd95_mm": np.nan, "asd_mm": np.nan, "nsd_2mm": np.nan}
    union = np.argwhere(pred | gt)
    mn = np.maximum(union.min(0) - 3, 0)
    mx = np.minimum(union.max(0) + 4, np.array(pred.shape))
    sl = tuple(slice(int(a), int(b)) for a, b in zip(mn, mx))
    a, b = pred[sl], gt[sl]
    sa = a & ~binary_erosion(a, border_value=1)
    sb = b & ~binary_erosion(b, border_value=1)
    d_ab = distance_transform_edt(~sb, sampling=spacing)[sa]
    d_ba = distance_transform_edt(~sa, sampling=spacing)[sb]
    both = np.concatenate([d_ab, d_ba])
    return {
        "hd95_mm": float(np.percentile(both, 95)),
        "asd_mm": float(both.mean()),
        "nsd_2mm": float(((d_ab <= tol).sum() + (d_ba <= tol).sum()) / len(both)),
    }


def lesion_f1(pred, gt):
    # One-to-one matching prevents a single component matching multiple lesions.
    structure = np.ones((3, 3, 3), dtype=bool)
    gl, ng = ndi.label(gt, structure)
    pl, npred = ndi.label(pred, structure)
    if ng == 0 and npred == 0:
        return 1.0
    if ng == 0 or npred == 0:
        return 0.0

    overlap = np.zeros((ng, npred), dtype=np.int64)
    both = (gl > 0) & (pl > 0)
    if both.any():
        pairs = np.stack((gl[both] - 1, pl[both] - 1), axis=1)
        np.add.at(overlap, (pairs[:, 0], pairs[:, 1]), 1)

    from scipy.optimize import linear_sum_assignment
    rows, cols = linear_sum_assignment(-overlap)
    tp = int((overlap[rows, cols] > 0).sum())
    fp, fn = npred - tp, ng - tp
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def ece_brier(prob, target, n_bins=15):
    if prob.numel() == 0:
        return np.nan, np.nan
    idx = (prob * n_bins).clamp(max=n_bins - 1e-4).long()
    counts = torch.bincount(idx, minlength=n_bins).float()
    sum_p = torch.bincount(idx, weights=prob, minlength=n_bins)
    sum_y = torch.bincount(idx, weights=target, minlength=n_bins)
    nonempty = counts > 0
    bin_gap = (sum_p[nonempty] / counts[nonempty] -
               sum_y[nonempty] / counts[nonempty]).abs()
    ece = (bin_gap * counts[nonempty]).sum() / counts.sum().clamp_min(1)
    brier = ((prob - target) ** 2).mean()
    return float(ece), float(brier)


def detection_metrics(uncertainty, error, mask, tag, max_voxels=1_000_000):
    u, e = uncertainty[mask], error[mask].float()
    if u.numel() > max_voxels:
        # Deterministic, evenly spaced subsampling for reproducible metrics.
        idx = torch.linspace(0, u.numel() - 1, max_voxels,
                             device=u.device).long()
        u, e = u[idx], e[idx]
    u, e = u.cpu().numpy(), e.cpu().numpy()
    if len(e) == 0 or e.sum() == 0 or e.sum() == len(e):
        return {f"auroc_{tag}": np.nan, f"auprc_{tag}": np.nan}
    from sklearn.metrics import roc_auc_score, average_precision_score
    return {
        f"auroc_{tag}": float(roc_auc_score(e, u)),
        f"auprc_{tag}": float(average_precision_score(e, u)),
    }


def surface_voxels(mask):
    m = mask[None, None].float()
    eroded = -F.max_pool3d(-m, 3, 1, 1)
    return ((m - eroded) > 0.5)[0, 0]


@torch.inference_mode()
def evaluate_one(model, image, gt_cpu, case_id, run_name, device):
    image = image[None].to(device)
    gt = gt_cpu.to(device)
    probs = infer_probs(model, image, device)
    lesion_prob = probs[1]
    pred = probs.argmax(0) == 1
    gt_ml = float(gt.sum()) * (SPACING ** 3) / 1000.0
    pred_ml = float(pred.sum()) * (SPACING ** 3) / 1000.0
    tp = float((pred & gt).sum())
    denom = float(pred.sum() + gt.sum())
    dice = (2 * tp / denom) if denom > 0 else np.nan
    union = float((pred | gt).sum())

    pred_np = pred.cpu().numpy()
    gt_np = gt.cpu().numpy()
    row = {
        "run": run_name,
        "method": LABELS.get(run_name.split("_seed")[0], run_name),
        "case": case_id,
        "dice": float(dice),
        "iou": float(tp / union) if union else np.nan,
        "precision": float(tp / max(float(pred.sum()), 1.0)),
        "recall": float(tp / max(float(gt.sum()), 1.0)),
        "lesion_f1": lesion_f1(pred_np, gt_np),
        "gt_ml": gt_ml,
        "pred_ml": pred_ml,
        "abs_vol_diff_ml": abs(pred_ml - gt_ml),
    }
    row.update(surface_metrics(pred_np, gt_np))

    roi = F.max_pool3d((pred | gt)[None, None].float(), 7, 1, 3)[0, 0] > 0
    row["ece"], row["brier"] = ece_brier(lesion_prob[roi], gt[roi].float())
    uncertainty = -(lesion_prob.clamp(1e-7, 1 - 1e-7) *
                    torch.log(lesion_prob.clamp(1e-7, 1 - 1e-7)) +
                    (1 - lesion_prob).clamp(1e-7, 1) *
                    torch.log((1 - lesion_prob).clamp(1e-7, 1))) / math.log(2.0)
    error = pred != gt
    band = F.max_pool3d(
        surface_voxels(pred | gt)[None, None].float(), 7, 1, 3
    )[0, 0] > 0
    row.update(detection_metrics(uncertainty, error, roi, "roi"))
    row.update(detection_metrics(uncertainty, error, band, "band"))
    return row


def summarize(per_case):
    metric_cols = [
        "dice", "iou", "precision", "recall", "lesion_f1",
        "abs_vol_diff_ml", "hd95_mm", "asd_mm", "nsd_2mm",
        "ece", "brier", "auroc_roi", "auprc_roi", "auroc_band", "auprc_band",
    ]
    rows = []
    for run, df in per_case.groupby("run", sort=False):
        row = {"run": run, "method": LABELS.get(run.split("_seed")[0], run),
               "n_cases": int(df["case"].nunique())}
        for col in metric_cols:
            if col in df:
                row[col + "_mean"] = float(df[col].mean())
                row[col + "_std_subjects"] = float(df[col].std())
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cases = discover_cases(args.soop_dir)
    if args.limit_cases > 0:
        cases = cases[:args.limit_cases]
    print(f"SOOP complete cases: {len(cases)}")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    transform = make_transform()
    processed, skipped = [], []
    for case in tqdm(cases, desc="SOOP preprocessing"):
        try:
            image, gt = preprocess_case(case, transform)
            processed.append((case["id"], image, gt))
        except Exception as exc:
            skipped.append({"case": case["id"], "reason": repr(exc)})
            print(f"[skip] {case['id']}: {exc}")
    if not processed:
        raise RuntimeError("No SOOP cases survived preprocessing.")

    runs = []
    # Baseline last.pt files, all requested methods/seeds.
    for method in args.methods:
        for seed in args.seeds:
            ckpt = args.baseline_root / method / f"seed_{seed}" / "last.pt"
            if not ckpt.is_file():
                raise FileNotFoundError(
                    f"Missing baseline checkpoint: {ckpt}. "
                    "No checkpoint is silently substituted."
                )
            runs.append((f"{method}_seed{seed}", ckpt, True))

    # SURGE-3D checkpoints for every requested seed.
    for seed in args.seeds:
        run_dir = args.surge_root / "checkpoints" / f"E2_dwi-adc_lam10_f0_s{seed}"
        ckpt = run_dir / args.surge_checkpoint_name
        if not ckpt.is_file():
            raise FileNotFoundError(
                f"Missing SURGE checkpoint: {ckpt}. "
                "No checkpoint is silently substituted."
            )
        runs.append((f"SURGE3D_seed{seed}", ckpt, False))

    all_rows = []
    run_rows = []
    for run_name, ckpt, is_baseline in runs:
        print(f"\n===== Evaluating {run_name} =====")
        model = make_model(device)
        load_weights(ckpt, model, device, baseline=is_baseline)
        model.eval()
        run_rows_this = []
        for case_id, image, gt in tqdm(processed, desc=run_name):
            row = evaluate_one(model, image, gt, case_id, run_name, device)
            all_rows.append(row)
            run_rows_this.append(row)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"{run_name}: mean Dice = {np.nanmean([r['dice'] for r in run_rows_this]):.4f}")

    per_case = pd.DataFrame(all_rows)
    per_case.to_csv(args.out_dir / "soop_per_case_all_runs.csv", index=False)

    per_run = summarize(per_case)
    per_run.to_csv(args.out_dir / "soop_per_run_summary.csv", index=False)

    # Across-seed summary for each baseline: mean and SD of the five
    # per-seed SOOP subject means (not pooled voxel-level estimates).
    baseline_rows = []
    grouped_models = [(method, LABELS[method], method + "_seed")
                      for method in args.methods]
    grouped_models.append(("SURGE3D", LABELS["SURGE3D"], "SURGE3D_seed"))
    for method, display_name, prefix in grouped_models:
        sub = per_run[per_run["run"].str.startswith(prefix)]
        row = {"method": display_name, "n_seeds": len(sub)}
        for metric in ["dice", "iou", "precision", "recall", "lesion_f1",
                       "abs_vol_diff_ml", "hd95_mm", "asd_mm", "nsd_2mm",
                       "ece", "brier", "auroc_roi", "auprc_roi",
                       "auroc_band", "auprc_band"]:
            col = metric + "_mean"
            if col in sub:
                vals = pd.to_numeric(sub[col], errors="coerce").dropna()
                row[metric + "_mean_over_seeds"] = float(vals.mean()) if len(vals) else np.nan
                row[metric + "_std_over_seeds"] = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
        baseline_rows.append(row)
    pd.DataFrame(baseline_rows).to_csv(
        args.out_dir / "soop_across_seed_summary.csv", index=False
    )

    (args.out_dir / "soop_skipped_cases.json").write_text(
        json.dumps(skipped, indent=2), encoding="utf-8"
    )
    config = {
        "soop_dir": str(args.soop_dir.resolve()),
        "baseline_root": str(args.baseline_root.resolve()),
        "surge_root": str(args.surge_root.resolve()),
        "surge_checkpoint_policy": args.surge_checkpoint_name,
        "baseline_checkpoint_policy": "last.pt; weights loaded from checkpoint['model']",
        "spacing_mm": SPACING, "patch": PATCH, "tta_flips": TTA_FLIPS,
        "eval_overlap": EVAL_OVERLAP, "postprocessing": "none",
        "n_cases_discovered": len(cases), "n_cases_evaluated": len(processed),
        "methods": args.methods, "seeds": args.seeds, "device": str(device),
    }
    (args.out_dir / "evaluation_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    print("\nSaved outputs:")
    for name in [
        "soop_per_case_all_runs.csv", "soop_per_run_summary.csv",
        "soop_across_seed_summary.csv", "soop_skipped_cases.json",
        "evaluation_config.json",
    ]:
        print(" -", args.out_dir / name)
    print("\nPer-run summary:")
    print(per_run[["run", "n_cases", "dice_mean", "iou_mean", "hd95_mm_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
