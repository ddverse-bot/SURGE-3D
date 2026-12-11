from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    auc,
    precision_recall_curve,
    roc_curve,
)

from surge3d.config import Paths, get_cfg, resolve_device
from surge3d.data import cache_cases, load_case
from surge3d.evaluate import resolve_set
from surge3d.metrics import dice_t, ece_brier, surf_metrics
from surge3d.model import infer_probs, load_weights, make_model
from surge3d.pet_data import load_pet, pet_paths
from surge3d.surge import binary_entropy, multiclass_entropy, surface_voxels


# ---------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------

LOSS_METHODS = [
    "CE+Dice",
    "Focal+Dice",
    "LabelSmoothing+Dice",
    "SVLS+Dice",
    "MbLS+Dice",
    "NACL+Dice",
    "BoundaryLoss",
]

DG_METHODS = [
    "RandConv",
    "SLAug",
    "MixStyle-3D",
    "FourierAM-3D",
    "SURGE-3D",
]

METHODS = LOSS_METHODS + DG_METHODS

DATASETS = ["msd_test", "amos_ct", "amos_mri", "fdg_pet"]

# Loss baselines: three seeds currently available.
LOSS_SEEDS = [0, 1, 2]

# DG baselines: use the five-seed set. Missing checkpoints are skipped.
DG_SEEDS = [0, 1, 2, 3, 4]

# Checkpoint filenames are relative to the project root.
# FourierAM-3D assumes the folder convention shown below; if your training
# script used another folder/file name, edit this one entry to match it.
# Loss-function checkpoints were downloaded from Colab to the user's
# Windows Downloads folder. Path.home() resolves to C:\\Users\\<user>.
LOSS_CKPT_DIR = Path.home() / "Downloads" / "chkpts"

CKPT_TEMPLATES = {
    # Loss-function baselines (evaluate best checkpoints).
    "CE+Dice": str(LOSS_CKPT_DIR / "ce_dice_orig_s{seed}_best.pt"),
    "Focal+Dice": str(LOSS_CKPT_DIR / "focal_orig_s{seed}_best.pt"),
    "LabelSmoothing+Dice": str(LOSS_CKPT_DIR / "ls_orig_s{seed}_best.pt"),
    "SVLS+Dice": str(LOSS_CKPT_DIR / "svls_orig_s{seed}_best.pt"),
    "MbLS+Dice": str(LOSS_CKPT_DIR / "mbls_orig_s{seed}_best.pt"),
    "NACL+Dice": str(LOSS_CKPT_DIR / "nacl_orig_s{seed}_best.pt"),
    "BoundaryLoss": str(LOSS_CKPT_DIR / "boundary_orig_s{seed}_best.pt"),

    # Domain-generalisation baselines.
    "RandConv": "checkpoints/RandConv_mix_s{seed}/last.pt",
    "SLAug": "checkpoints/SLAug_full_s{seed}/last.pt",
    "MixStyle-3D": "checkpoints/MixStyle3D_s{seed}/last.pt",
    "FourierAM-3D": "checkpoints/FourierAM3D_s{seed}/best.pt",

    # Proposed method.
    "SURGE-3D": "checkpoints/E2_s{seed}/best.pt",
}

MAX_CURVE_VOXELS_PER_CASE = 150_000
BAND_KERNEL = 7
ROI_KERNEL = 11
GRID_SIZE = 1001


# ---------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------

def dilate(mask: torch.Tensor, kernel: int) -> torch.Tensor:
    """3-D binary dilation using max pooling."""
    return (
        F.max_pool3d(
            mask[None, None].float(),
            kernel_size=kernel,
            stride=1,
            padding=kernel // 2,
        )[0, 0] > 0
    )


def stable_seed(seed: int, dataset: str, case_id: str) -> int:
    """Stable seed across Python processes."""
    payload = f"{seed}|{dataset}|{case_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def bounded_sample(
    scores: np.ndarray,
    labels: np.ndarray,
    n: int,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically subsample score/label pairs to bound curve memory."""
    if len(scores) <= n:
        return scores, labels
    rng = np.random.default_rng(random_seed)
    idx = rng.choice(len(scores), size=n, replace=False)
    return scores[idx], labels[idx]


def _safe_binary_metrics(
    organ_pred: torch.Tensor,
    gt_organ: torch.Tensor,
    spacing,
) -> dict:
    out = {"dice": float(dice_t(organ_pred, gt_organ))}
    union_count = float((organ_pred | gt_organ).sum())
    out["iou"] = (
        float((organ_pred & gt_organ).sum()) / union_count
        if union_count > 0 else np.nan
    )
    surface = surf_metrics(
        organ_pred.detach().cpu().numpy(),
        gt_organ.detach().cpu().numpy(),
        spacing,
    )
    out["hd95"] = surface.get("hd95", np.nan)
    out["nsd"] = surface.get("nsd", np.nan)
    return out


# ---------------------------------------------------------------------
# Per-case evaluation: MSD and AMOS
# ---------------------------------------------------------------------

def case_metrics_and_curve(
    model,
    d,
    cfg,
    device,
    mode: str,
    dataset: str,
    seed: int,
    case_id: str,
):
    """One inference pass for segmentation, calibration and boundary error scores."""
    image = d["image"].float()[None].to(device)
    gt = d["label"][0].to(device).long()

    with torch.no_grad():
        probs = infer_probs(model, image, cfg["patch"], device)
        pred = probs.argmax(0)

    if mode == "msd":
        gt_organ = gt > 0
        organ_pred = pred > 0

        # Multiclass voxel error: a wrong foreground class is also an error.
        error = pred != gt
        uncertainty = multiclass_entropy(probs)

        # Foreground probability and binary foreground target for calibration.
        p_cal = (1.0 - probs[0]).clamp(0, 1)
        y_cal = gt_organ
        spacing = cfg["spacing"]

    elif mode == "amos":
        # AMOS liver evaluation uses label 1 as the reference liver class.
        gt_organ = gt == 1
        organ_pred = pred > 0

        error = organ_pred != gt_organ
        p_cal = (1.0 - probs[0]).clamp(0, 1)
        y_cal = gt_organ
        uncertainty = binary_entropy(p_cal)
        spacing = cfg["spacing"]

    else:
        raise ValueError(f"Unsupported non-PET evaluation mode: {mode}")

    out = {"case": case_id}
    out.update(_safe_binary_metrics(organ_pred, gt_organ, spacing))

    roi = dilate(organ_pred | gt_organ, ROI_KERNEL)
    out["ece"], out["brier"] = ece_brier(
        p_cal[roi],
        y_cal[roi].float(),
    )

    # Error detection is evaluated in a band around the predicted surface.
    band = dilate(surface_voxels(organ_pred), BAND_KERNEL)
    scores = uncertainty[band].detach().float().cpu().numpy()
    labels = error[band].detach().bool().cpu().numpy().astype(np.uint8)

    scores, labels = bounded_sample(
        scores,
        labels,
        MAX_CURVE_VOXELS_PER_CASE,
        stable_seed(seed, dataset, case_id),
    )
    return out, scores, labels


# ---------------------------------------------------------------------
# Per-case evaluation: FDG-PET
# ---------------------------------------------------------------------

def pet_case_metrics_and_curve(model, d, cfg, device, arm, seed, case_id):
    image = d[arm].float()[None, None].to(device)
    gt = d["liver"].to(device).bool()

    with torch.no_grad():
        probs = infer_probs(model, image, cfg["patch"], device)
        pred = probs.argmax(0)

    organ_pred = pred > 0
    p_org = (probs[1] + probs[2]).clamp(0, 1)
    uncertainty = binary_entropy(p_org)
    error = organ_pred != gt

    out = {"case": case_id}
    out.update(_safe_binary_metrics(organ_pred, gt, cfg["spacing"]))

    roi = dilate(organ_pred | gt, ROI_KERNEL)
    out["ece"], out["brier"] = ece_brier(
        p_org[roi],
        gt[roi].float(),
    )

    band = dilate(surface_voxels(organ_pred), BAND_KERNEL)
    scores = uncertainty[band].detach().float().cpu().numpy()
    labels = error[band].detach().bool().cpu().numpy().astype(np.uint8)

    scores, labels = bounded_sample(
        scores,
        labels,
        MAX_CURVE_VOXELS_PER_CASE,
        stable_seed(seed, "fdg_pet", case_id),
    )
    return out, scores, labels


# ---------------------------------------------------------------------
# ROC and precision-recall curves
# ---------------------------------------------------------------------

def make_curves(y_true, scores):
    y_true = np.asarray(y_true, dtype=np.uint8)
    scores = np.asarray(scores, dtype=np.float64)

    # ROC/AUPRC are undefined if the pooled sample contains only one class.
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return None

    fpr, tpr, _ = roc_curve(y_true, scores)
    precision, recall, _ = precision_recall_curve(y_true, scores)

    return {
        "fpr": fpr,
        "tpr": tpr,
        "roc_auc": float(auc(fpr, tpr)),
        "recall": recall,
        "precision": precision,
        "auprc": float(average_precision_score(y_true, scores)),
    }


def interpolate_seed_curves(seed_curves):
    """Interpolate each seed curve, then calculate mean and seed-level SD."""
    x = np.linspace(0.0, 1.0, GRID_SIZE)
    roc_y, pr_y, roc_auc_values, pr_auc_values = [], [], [], []

    for curve in seed_curves:
        roc_y.append(np.interp(x, curve["fpr"], curve["tpr"]))

        # sklearn returns recall in descending order.
        recall = curve["recall"][::-1]
        precision = curve["precision"][::-1]
        pr_y.append(np.interp(x, recall, precision))

        roc_auc_values.append(curve["roc_auc"])
        pr_auc_values.append(curve["auprc"])

    def sample_std(values):
        return (
            float(np.std(values, ddof=1))
            if len(values) > 1 else 0.0
        )

    return {
        "x": x,
        "roc_mean": np.mean(roc_y, axis=0),
        "roc_std": (
            np.std(roc_y, axis=0, ddof=1)
            if len(roc_y) > 1 else np.zeros_like(x)
        ),
        "pr_mean": np.mean(pr_y, axis=0),
        "pr_std": (
            np.std(pr_y, axis=0, ddof=1)
            if len(pr_y) > 1 else np.zeros_like(x)
        ),
        "roc_auc_mean": float(np.mean(roc_auc_values)),
        "roc_auc_std": sample_std(roc_auc_values),
        "auprc_mean": float(np.mean(pr_auc_values)),
        "auprc_std": sample_std(pr_auc_values),
        "n_seeds": len(seed_curves),
    }


def plot_domain_curves(curve_results, metric, out_path, methods, datasets):
    """Four domain panels, with one method line and seed SD shading."""
    n_domains = len(datasets)
    ncols = 2
    nrows = int(np.ceil(n_domains / ncols))

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(14, 5.5 * nrows),
        squeeze=False,
        constrained_layout=True,
    )
    axes = axes.ravel()

    for ax, dataset in zip(axes, datasets):
        for method in methods:
            result = curve_results.get((method, dataset))
            if result is None:
                continue

            x = result["x"]

            if metric == "roc":
                y = result["roc_mean"]
                sd = result["roc_std"]
                label = (
                    f'{method} (AUROC '
                    f'{result["roc_auc_mean"]:.3f}±'
                    f'{result["roc_auc_std"]:.3f})'
                )
                ax.plot(x, y, linewidth=1.8, label=label)
                ax.fill_between(
                    x,
                    np.clip(y - sd, 0, 1),
                    np.clip(y + sd, 0, 1),
                    alpha=0.12,
                )
                ax.plot(
                    [0, 1], [0, 1],
                    linestyle="--",
                    linewidth=1,
                    color="grey",
                )
                ax.set_xlabel("False Positive Rate")
                ax.set_ylabel("True Positive Rate")
                ax.set_title(f"ROC — {dataset}")

            else:
                y = result["pr_mean"]
                sd = result["pr_std"]
                label = (
                    f'{method} (AUPRC '
                    f'{result["auprc_mean"]:.3f}±'
                    f'{result["auprc_std"]:.3f})'
                )
                ax.plot(x, y, linewidth=1.8, label=label)
                ax.fill_between(
                    x,
                    np.clip(y - sd, 0, 1),
                    np.clip(y + sd, 0, 1),
                    alpha=0.12,
                )
                ax.set_xlabel("Recall")
                ax.set_ylabel("Precision")
                ax.set_title(f"Precision–Recall — {dataset}")

            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7, loc="best")

    for ax in axes[n_domains:]:
        ax.set_visible(False)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------
# Tables and aggregation
# ---------------------------------------------------------------------

def format_pm(mean, std, digits=3):
    if pd.isna(mean):
        return "—"
    if pd.isna(std):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def build_tables(per_seed, out_dir, methods, datasets):
    metric_specs = {
        "dice": ("Dice", 3),
        "hd95": ("HD95 (mm)", 2),
        "nsd": ("NSD", 3),
        "ece": ("ECE", 3),
    }

    # per_seed already contains one mean per case-set/seed/method/domain.
    grouped = (
        per_seed.groupby(["method", "dataset"])
        .agg({metric: ["mean", "std"] for metric in metric_specs})
        .reset_index()
    )
    grouped.columns = [
        "_".join(col).strip("_") if isinstance(col, tuple) else col
        for col in grouped.columns
    ]
    grouped.to_csv(out_dir / "aggregate_metrics.csv", index=False)

    workbook_path = out_dir / "main_results.xlsx"
    with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
        for metric, (display_name, digits) in metric_specs.items():
            rows = []
            for method in methods:
                row = {"Method": method}
                for dataset in datasets:
                    values = per_seed.loc[
                        (per_seed["method"] == method)
                        & (per_seed["dataset"] == dataset),
                        metric,
                    ].dropna()

                    row[dataset] = format_pm(
                        values.mean() if len(values) else np.nan,
                        values.std(ddof=1) if len(values) > 1 else np.nan,
                        digits,
                    )
                rows.append(row)

            pd.DataFrame(rows).to_excel(
                writer,
                sheet_name=metric.upper(),
                index=False,
            )

    return grouped



# ---------------------------------------------------------------------
# Qualitative visualisation: first case from each dataset
# ---------------------------------------------------------------------

def _first_available_checkpoint(paths, method, seeds):
    """Return the first available checkpoint (lowest requested seed)."""
    template = CKPT_TEMPLATES.get(method)
    if template is None:
        return None, None

    for seed in seeds:
        checkpoint = paths.root / template.format(seed=seed)
        if not checkpoint.exists() and checkpoint.name in {"best.pt", "last.pt"}:
            alternative_name = (
                "last.pt" if checkpoint.name == "best.pt" else "best.pt"
            )
            alternative = checkpoint.with_name(alternative_name)
            if alternative.exists():
                checkpoint = alternative
        if checkpoint.exists():
            return seed, checkpoint
    return None, None


def qualitative_case_arrays(model, data, cfg, device, dataset):
    """Infer one volume and return image, GT, prediction and entropy volumes."""
    with torch.no_grad():
        if dataset == "fdg_pet":
            image_volume = data["pet"].float()
            image = image_volume[None, None].to(device)
            gt_volume = data["liver"].bool()
            probs = infer_probs(model, image, cfg["patch"], device)
            pred_volume = probs.argmax(0) > 0
            p_org = (probs[1] + probs[2]).clamp(0, 1)
            entropy_volume = binary_entropy(p_org)
        else:
            image_volume = data["image"].float()
            image = image_volume[None].to(device)
            label = data["label"][0].long()
            probs = infer_probs(model, image, cfg["patch"], device)
            pred = probs.argmax(0)

            if dataset == "msd_test":
                gt_volume = label > 0
                entropy_volume = multiclass_entropy(probs)
            else:
                gt_volume = label == 1
                p_org = (1.0 - probs[0]).clamp(0, 1)
                entropy_volume = binary_entropy(p_org)

            pred_volume = pred > 0

    # Images are [C,D,H,W] for MSD/AMOS and [D,H,W] for PET.
    image_np = image_volume.detach().float().cpu().numpy()
    if image_np.ndim == 4:
        image_np = image_np[0]
    elif image_np.ndim == 2:
        image_np = image_np[None, ...]
    elif image_np.ndim != 3:
        raise ValueError(
            f"Unexpected image shape for {dataset}: {image_np.shape}"
        )

    gt_np = gt_volume.detach().bool().cpu().numpy()
    pred_np = pred_volume.detach().bool().cpu().numpy()
    entropy_np = entropy_volume.detach().float().cpu().numpy()

    # Use the axial slice containing the largest amount of reference
    # foreground. This is deterministic and avoids an empty central slice.
    foreground_per_slice = gt_np.reshape(gt_np.shape[0], -1).sum(axis=1)
    z_index = (
        int(np.argmax(foreground_per_slice))
        if foreground_per_slice.max() > 0
        else int(gt_np.shape[0] // 2)
    )

    image_slice = image_np[z_index]
    lo, hi = np.percentile(image_slice, [1, 99])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(np.min(image_slice)), float(np.max(image_slice))
    if hi <= lo:
        hi = lo + 1.0

    return {
        "image": image_slice,
        "gt": gt_np[z_index],
        "pred": pred_np[z_index],
        "entropy": np.clip(entropy_np[z_index], 0.0, 1.0),
        "vmin": lo,
        "vmax": hi,
        "z_index": z_index,
        "case_id": str(data.get("id", "first_case")),
    }


def plot_qualitative_dataset(dataset, visual_rows, out_path):
    """One row per method; columns are image, GT, prediction and entropy."""
    if not visual_rows:
        return

    nrows = len(visual_rows)
    fig, axes = plt.subplots(
        nrows,
        4,
        figsize=(15, max(3.2 * nrows, 4.0)),
        squeeze=False,
        constrained_layout=True,
    )
    column_titles = ["Image", "Ground truth", "Segmentation prediction", "Entropy (jet)"]

    for row_index, item in enumerate(visual_rows):
        panels = [
            (item["image"], "gray", item["vmin"], item["vmax"]),
            (item["gt"].astype(np.uint8), "gray", 0, 1),
            (item["pred"].astype(np.uint8), "gray", 0, 1),
            (item["entropy"], "jet", 0, 1),
        ]

        for col_index, (array, cmap, vmin, vmax) in enumerate(panels):
            ax = axes[row_index, col_index]
            im = ax.imshow(array, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.axis("off")
            if row_index == 0:
                ax.set_title(column_titles[col_index], fontsize=11)
            if col_index == 3:
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

        axes[row_index, 0].set_ylabel(
            f'{item["method"]}\nseed {item["seed"]}\n'
            f'{item["case_id"]}, z={item["z_index"]}',
            rotation=0,
            ha="right",
            va="center",
            labelpad=85,
            fontsize=8,
        )

    fig.suptitle(
        f"Qualitative comparison — {dataset} — first evaluation case",
        fontsize=14,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate SURGE-3D and baseline checkpoints across domains."
    )
    parser.add_argument("--root", default=None, help="SURGE-3D project root")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHODS,
        default=METHODS,
        help="Methods to evaluate (default: all configured methods).",
    )
    parser.add_argument(
        "--loss-seeds",
        nargs="+",
        type=int,
        default=LOSS_SEEDS,
        help="Seeds for loss-function baselines.",
    )
    parser.add_argument(
        "--dg-seeds",
        nargs="+",
        type=int,
        default=DG_SEEDS,
        help="Seeds for DG baselines and SURGE-3D.",
    )
    parser.add_argument(
        "--skip-pet",
        action="store_true",
        help="Skip FDG-PET evaluation.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.max_cases is not None and args.max_cases < 1:
        raise SystemExit("--max-cases must be a positive integer.")

    root = Path(args.root).resolve() if args.root else None
    paths = Paths(root).make()
    cfg = get_cfg()
    device = resolve_device(args.device)

    out_dir = paths.results / "comparison"
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("Project root:", paths.root)
    print("Device:", device)
    print("Output:", out_dir)

    # Prepare/cache the non-PET evaluation sets once.
    set_info = {}
    for dataset in ["msd_test", "amos_ct", "amos_mri"]:
        info = resolve_set(dataset, cfg, paths)
        cases = (
            info["cases"][:args.max_cases]
            if args.max_cases is not None
            else info["cases"]
        )

        cache_cases(
            cases,
            info["cache"],
            cfg,
            info["modality"],
            info["label_fn"],
            desc=f"prepare {dataset}",
        )
        info["cases"] = cases
        set_info[dataset] = info

    # Resolve cached PET studies, if requested.
    pet_info = None
    pet_ids = []
    if not args.skip_pet:
        pet_info = pet_paths(paths)
        split_file = pet_info.splits / "enhancepet_eval_cases.json"

        if split_file.exists():
            with open(split_file, "r", encoding="utf-8") as f:
                pet_ids = json.load(f)
        else:
            pet_ids = sorted(p.stem for p in pet_info.cache.glob("*.pt"))

        pet_ids = [
            case_id for case_id in pet_ids
            if (pet_info.cache / f"{case_id}.pt").exists()
        ]

        if args.max_cases is not None:
            pet_ids = pet_ids[:args.max_cases]

        if not pet_ids:
            warnings.warn(
                "No cached PET studies found; FDG-PET will be skipped. "
                "Run `python -m surge3d.cli pet-prepare` first."
            )

    per_case_rows = []
    curve_results = {}

    for method in args.methods:
        method_seeds = (
            args.loss_seeds if method in LOSS_METHODS else args.dg_seeds
        )

        template = CKPT_TEMPLATES.get(method)
        if template is None:
            warnings.warn(f"No checkpoint template configured for {method}; skipping.")
            continue

        for seed in method_seeds:
            checkpoint = paths.root / template.format(seed=seed)

            # Some training runs save best.pt, others last.pt. If the
            # configured filename is absent, try the counterpart in the
            # same seed directory before skipping the run.
            if not checkpoint.exists() and checkpoint.name in {"best.pt", "last.pt"}:
                alternative_name = (
                    "last.pt" if checkpoint.name == "best.pt" else "best.pt"
                )
                alternative = checkpoint.with_name(alternative_name)
                if alternative.exists():
                    checkpoint = alternative

            if not checkpoint.exists():
                warnings.warn(
                    f"Missing checkpoint; skipping {method}, seed {seed}: "
                    f"{checkpoint}"
                )
                continue

            print(f"\n=== {method} | seed {seed} ===")
            print("Checkpoint:", checkpoint)

            model = make_model(device)
            load_weights(model, checkpoint, device)
            model.eval()

            # MSD and AMOS.
            for dataset, info in set_info.items():
                all_scores = []
                all_labels = []

                for case in info["cases"]:
                    data = load_case(case, info["cache"])
                    result, scores, labels = case_metrics_and_curve(
                        model=model,
                        d=data,
                        cfg=cfg,
                        device=device,
                        mode=info["mode"],
                        dataset=dataset,
                        seed=seed,
                        case_id=str(data["id"]),
                    )
                    result.update(
                        method=method,
                        seed=seed,
                        dataset=dataset,
                    )
                    per_case_rows.append(result)
                    all_scores.append(scores)
                    all_labels.append(labels)

                pooled_scores = (
                    np.concatenate(all_scores)
                    if all_scores else np.array([], dtype=float)
                )
                pooled_labels = (
                    np.concatenate(all_labels)
                    if all_labels else np.array([], dtype=np.uint8)
                )

                curve = make_curves(pooled_labels, pooled_scores)
                if curve is not None:
                    curve_results.setdefault(
                        (method, dataset), []
                    ).append((seed, curve))

            # FDG-PET: PET image arm only (zero-shot PET evaluation).
            if pet_ids and pet_info is not None:
                all_scores = []
                all_labels = []

                for case_id in pet_ids:
                    data = load_pet(case_id, pet_info.cache)
                    result, scores, labels = pet_case_metrics_and_curve(
                        model=model,
                        d=data,
                        cfg=cfg,
                        device=device,
                        arm="pet",
                        seed=seed,
                        case_id=str(case_id),
                    )
                    result.update(
                        method=method,
                        seed=seed,
                        dataset="fdg_pet",
                    )
                    per_case_rows.append(result)
                    all_scores.append(scores)
                    all_labels.append(labels)

                pooled_scores = (
                    np.concatenate(all_scores)
                    if all_scores else np.array([], dtype=float)
                )
                pooled_labels = (
                    np.concatenate(all_labels)
                    if all_labels else np.array([], dtype=np.uint8)
                )

                curve = make_curves(pooled_labels, pooled_scores)
                if curve is not None:
                    curve_results.setdefault(
                        (method, "fdg_pet"), []
                    ).append((seed, curve))

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if not per_case_rows:
        raise SystemExit(
            "No evaluation results were produced. Check checkpoint paths, "
            "dataset paths/caches, and the selected methods/seeds."
        )

    # Per-case output.
    per_case = pd.DataFrame(per_case_rows)
    per_case.to_csv(out_dir / "per_case_metrics.csv", index=False)

    # First average cases within each seed, then aggregate across seeds.
    metric_columns = ["dice", "iou", "hd95", "nsd", "ece", "brier"]
    per_seed = (
        per_case.groupby(["method", "seed", "dataset"])[metric_columns]
        .mean()
        .reset_index()
    )
    per_seed.to_csv(out_dir / "per_seed_metrics.csv", index=False)

    build_tables(
        per_seed,
        out_dir,
        methods=args.methods,
        datasets=DATASETS if not args.skip_pet else DATASETS[:-1],
    )

    # Mean curves and seed-to-seed SD.
    final_curves = {}
    curve_rows = []

    for (method, dataset), seed_curve_items in curve_results.items():
        seed_curve_items = sorted(seed_curve_items, key=lambda item: item[0])
        summary = interpolate_seed_curves(
            [curve for _, curve in seed_curve_items]
        )
        final_curves[(method, dataset)] = summary

        curve_rows.append({
            "method": method,
            "dataset": dataset,
            "AUROC_mean": summary["roc_auc_mean"],
            "AUROC_std": summary["roc_auc_std"],
            "AUPRC_mean": summary["auprc_mean"],
            "AUPRC_std": summary["auprc_std"],
            "n_seeds": summary["n_seeds"],
        })

    pd.DataFrame(curve_rows).to_csv(
        out_dir / "curve_auc_summary.csv",
        index=False,
    )

    datasets_for_plots = DATASETS if not args.skip_pet else DATASETS[:-1]
    plot_domain_curves(
        final_curves,
        "roc",
        figures_dir / "roc_curves.png",
        args.methods,
        datasets_for_plots,
    )
    plot_domain_curves(
        final_curves,
        "pr",
        figures_dir / "pr_curves.png",
        args.methods,
        datasets_for_plots,
    )

    # Qualitative panels: one fixed first case per dataset, evaluated with
    # the first available seed checkpoint for each method. This keeps the
    # visual comparison compact while ensuring every method is represented.
    qualitative_dir = figures_dir / "qualitative"
    qualitative_dir.mkdir(parents=True, exist_ok=True)
    qualitative_rows = {dataset: [] for dataset in datasets_for_plots}

    for method in args.methods:
        method_seeds = (
            args.loss_seeds if method in LOSS_METHODS else args.dg_seeds
        )
        visual_seed, visual_checkpoint = _first_available_checkpoint(
            paths, method, method_seeds
        )
        if visual_checkpoint is None:
            print(f"[qualitative] No checkpoint available for {method}; skipped.")
            continue

        print(
            f"[qualitative] {method}: seed {visual_seed} "
            f"({visual_checkpoint.name})"
        )
        model = make_model(device)
        load_weights(model, visual_checkpoint, device)
        model.eval()

        for dataset, info in set_info.items():
            if not info["cases"]:
                continue
            first_case = info["cases"][0]
            data = load_case(first_case, info["cache"])
            arrays = qualitative_case_arrays(
                model, data, cfg, device, dataset
            )
            arrays.update(method=method, seed=visual_seed)
            qualitative_rows[dataset].append(arrays)

        if pet_ids and pet_info is not None:
            first_pet_id = pet_ids[0]
            pet_data = load_pet(first_pet_id, pet_info.cache)
            arrays = qualitative_case_arrays(
                model, pet_data, cfg, device, "fdg_pet"
            )
            arrays.update(method=method, seed=visual_seed)
            qualitative_rows["fdg_pet"].append(arrays)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for dataset, rows in qualitative_rows.items():
        if rows:
            out_path = qualitative_dir / f"{dataset}_qualitative.png"
            plot_qualitative_dataset(dataset, rows, out_path)
            print("Qualitative figure:", out_path)

    print("\nEvaluation completed.")
    print("Per-case metrics:", out_dir / "per_case_metrics.csv")
    print("Per-seed metrics:", out_dir / "per_seed_metrics.csv")
    print("Aggregate metrics:", out_dir / "aggregate_metrics.csv")
    print("Excel tables:", out_dir / "main_results.xlsx")
    print("Curve AUC summary:", out_dir / "curve_auc_summary.csv")
    print("ROC curves:", figures_dir / "roc_curves.png")
    print("PR curves:", figures_dir / "pr_curves.png")


if __name__ == "__main__":
    main()
