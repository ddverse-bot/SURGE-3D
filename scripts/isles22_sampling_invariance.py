import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from tqdm.auto import tqdm

from monai.inferers import sliding_window_inference
from monai.networks.nets import DynUNet


# Keep the estimator settings aligned with the uploaded MSD notebook.
K_LIST = (512, 1024, 2048, 4096)
DEFAULT_K = 1024
SPACINGS = (1.5, 3.0)
DEFAULT_SPACING = 2.0
RADII_MM = (6.0, 12.0, 24.0)
TUBE_MM = 4.0
DRAWS = 10
MIN_SURFACE_POINTS = 32
PATCH = (96, 96, 96)
SW_BATCH_SIZE = 4
OVERLAP = 0.5


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", type=Path, required=True,
                   help="ISLES preprocessed cache directory containing <case-id>.pt")
    p.add_argument("--split-file", type=Path, required=True,
                   help="The exact split_isles22.json used for the model")
    p.add_argument("--checkpoint", type=Path, required=True,
                   help="Selected ISLES DynUNet checkpoint (.pt/.pth)")
    p.add_argument("--out-dir", type=Path, required=True,
                   help="Separate output directory for this estimator study")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--spacing", type=float, default=DEFAULT_SPACING,
                   help="Voxel spacing (mm) of the cached model inputs; default 2.0")
    p.add_argument("--patch", type=int, default=96)
    p.add_argument("--sw-batch-size", type=int, default=SW_BATCH_SIZE)
    p.add_argument("--overlap", type=float, default=OVERLAP)
    p.add_argument("--draws", type=int, default=DRAWS)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--limit-test", type=int, default=0,
                   help="Optional smoke-test limit; 0 means all test cases")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_model(device):
    # Architecture copied from the ISLES-2022 DWI+ADC DynUNet pipeline.
    return DynUNet(
        spatial_dims=3,
        in_channels=2,
        out_channels=2,
        kernel_size=[3, 3, 3, 3, 3],
        strides=[1, 2, 2, 2, 2],
        upsample_kernel_size=[2, 2, 2, 2],
        norm_name=("INSTANCE", {"affine": True}),
        deep_supervision=True,
        deep_supr_num=2,
        res_block=True,
    ).to(device)


def extract_state_dict(payload):
    if isinstance(payload, dict):
        for key in ("model", "state_dict", "model_state_dict", "network"):
            if key in payload and isinstance(payload[key], dict):
                return payload[key]
    return payload


def load_model(checkpoint, device):
    model = make_model(device)
    try:
        payload = torch.load(checkpoint, map_location=device, weights_only=False)
    except TypeError:
        payload = torch.load(checkpoint, map_location=device)
    state = extract_state_dict(payload)
    # Handle DataParallel checkpoints.
    if isinstance(state, dict) and state and all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def load_case(cache_dir, case_id):
    path = cache_dir / f"{case_id}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Cached case not found: {path}")
    try:
        d = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        d = torch.load(path, map_location="cpu")
    if "image" not in d or "label" not in d:
        raise KeyError(f"{path} must contain 'image' and 'label'; found {list(d)}")
    image = torch.as_tensor(d["image"]).float()
    label = torch.as_tensor(d["label"])
    if image.ndim != 4 or image.shape[0] != 2:
        raise ValueError(f"{case_id}: expected image shape (2,D,H,W), got {tuple(image.shape)}")
    if label.ndim == 3:
        label = label.unsqueeze(0)
    if label.ndim != 4:
        raise ValueError(f"{case_id}: expected label shape (1,D,H,W) or (D,H,W), got {tuple(label.shape)}")
    return image, (label[0] > 0)


@torch.inference_mode()
def infer_probs(model, image, device, patch, sw_batch_size, overlap):
    x = image.unsqueeze(0).to(device, non_blocking=True)
    use_amp = device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        logits = sliding_window_inference(
            x, roi_size=(patch, patch, patch), sw_batch_size=sw_batch_size,
            predictor=model, overlap=overlap, mode="gaussian",
        )
    # In eval mode DynUNet should return full-resolution logits (B,C,D,H,W).
    if isinstance(logits, (tuple, list)):
        logits = logits[0]
    if logits.ndim == 6:
        logits = logits[:, 0]
    if logits.ndim != 5 or logits.shape[1] != 2:
        raise RuntimeError(f"Unexpected inference output shape: {tuple(logits.shape)}")
    return torch.softmax(logits.float(), dim=1)[0].cpu()


def surface_voxels(mask):
    """Boundary voxels of a bool (D,H,W) mask; volume edges are not surfaces."""
    m = mask[None, None].float()
    eroded = -F.max_pool3d(-m, kernel_size=3, stride=1, padding=1)
    return ((m - eroded) > 0.5)[0, 0]


def binary_entropy(p, eps=1e-7):
    p = p.clamp(eps, 1.0 - eps)
    return -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p)) / math.log(2.0)


def resample_prediction(probs, spacing_from, spacing_to):
    """Match the source notebook: trilinear probabilities, nearest-neighbour mask."""
    if abs(spacing_from - spacing_to) < 1e-8:
        pred = probs.argmax(0)
        return probs, pred
    scale = spacing_from / spacing_to
    p = F.interpolate(
        probs.unsqueeze(0), scale_factor=scale, mode="trilinear",
        align_corners=False, recompute_scale_factor=False,
    )[0]
    pred0 = probs.argmax(0).float()[None, None]
    pred = F.interpolate(
        pred0, scale_factor=scale, mode="nearest",
        recompute_scale_factor=False,
    )[0, 0].long()
    # Interpolation can introduce tiny numerical deviations from sum=1.
    p = p / p.sum(0, keepdim=True).clamp_min(1e-8)
    return p, pred


def concentration_draw(p_lesion, pred_mask, radius_mm, k, spacing_mm, draw_seed):
    """
    One random surface draw. Returns max q at each physical radius.
    alpha_i = neighbourhood surface fraction; q_i = neighbourhood entropy mass.
    rho_s = max_i(q_i).
    """
    idx = surface_voxels(pred_mask).nonzero()
    n = int(idx.shape[0])
    if n < MIN_SURFACE_POINTS:
        return None
    if n > k:
        gen = torch.Generator(device=idx.device)
        gen.manual_seed(int(draw_seed))
        chosen = torch.randperm(n, generator=gen, device=idx.device)[:k]
        idx = idx[chosen]

    points_mm = idx.float() * float(spacing_mm)
    distances = torch.cdist(points_mm, points_mm)
    neighbourhoods = [(distances <= r).float() for r in radius_mm]

    uncertainty = binary_entropy(p_lesion)
    tube_vox = max(1, int(round(TUBE_MM / spacing_mm)))
    width = 2 * tube_vox + 1
    smoothed = F.avg_pool3d(
        uncertainty[None, None], kernel_size=width, stride=1,
        padding=tube_vox, count_include_pad=False,
    )[0, 0]
    local_u = smoothed[idx[:, 0], idx[:, 1], idx[:, 2]]
    total_u = local_u.sum() + 1e-8

    max_q = []
    for nbh in neighbourhoods:
        q = (nbh @ local_u) / total_u
        max_q.append(float(q.max().item()))
    return max_q


def setting_rows():
    rows = [(f"K={k}" + (" (default)" if k == DEFAULT_K else ""),
             k, DEFAULT_SPACING) for k in K_LIST]
    rows.extend((f"Spacing={s:g} mm", DEFAULT_K, s) for s in SPACINGS)
    return rows


def build_summary(per_case, draws):
    settings = setting_rows()
    default_name = next(name for name, k, sp in settings
                        if k == DEFAULT_K and abs(sp - DEFAULT_SPACING) < 1e-8)
    summary = []
    for name, k, sp in settings:
        current = per_case[(name, k, sp)]
        baseline = per_case[(default_name, DEFAULT_K, DEFAULT_SPACING)]
        common = sorted(set(current) & set(baseline))
        if not common:
            continue
        mat = np.stack([current[v].mean(axis=0) for v in common])
        base = np.stack([baseline[v].mean(axis=0) for v in common])
        rel = (np.abs(mat - base) / np.maximum(base, 1e-12)).mean(axis=0) * 100.0
        cvs = []
        for v in common:
            arr = current[v]
            if arr.shape[0] > 1:
                cvs.append(arr.std(axis=0, ddof=1) / np.maximum(arr.mean(axis=0), 1e-12))
            else:
                cvs.append(np.full(arr.shape[1], np.nan))
        cv = np.nanmean(np.stack(cvs), axis=0) * 100.0
        row = {"setting": name, "K": k, "spacing_mm": sp, "n_cases": len(common)}
        for j, radius in enumerate(RADII_MM):
            row[f"rho_r{radius:g}_mean"] = float(mat[:, j].mean())
            row[f"rho_r{radius:g}_sd_cases"] = float(mat[:, j].std(ddof=1)) if len(common) > 1 else np.nan
            row[f"relative_change_r{radius:g}_pct"] = float(rel[j])
            row[f"sampling_cv_r{radius:g}_pct"] = float(cv[j])
        row["max_relative_change_pct"] = 0.0 if name == default_name else float(np.nanmax(rel))
        row["max_sampling_cv_pct"] = float(np.nanmax(cv))
        summary.append(row)
    return pd.DataFrame(summary)


def make_latex(df):
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Sampling invariance of the ISLES-2022 lesion-boundary concentration estimator. The same model predictions are reused for all settings. Relative change is paired by case against the default setting ($K=1024$, 2\,mm), then maximised over radii.}",
        r"\label{tab:isles22_sampling_invariance}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Setting & $\rho_{6\,mm}$ & $\rho_{12\,mm}$ & $\rho_{24\,mm}$ \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        cells = []
        for r in RADII_MM:
            cells.append(
                f"{row[f'rho_r{r:g}_mean']:.3f} $\\pm$ "
                f"{row[f'rho_r{r:g}_sd_cases']:.3f}"
            )
        lines.append(f"{row['setting']} & " + " & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if not args.cache_dir.is_dir():
        raise FileNotFoundError(f"Cache directory not found: {args.cache_dir}")
    if not args.split_file.is_file():
        raise FileNotFoundError(f"Split file not found: {args.split_file}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if args.spacing <= 0 or args.draws < 2:
        raise ValueError("--spacing must be positive and --draws must be at least 2.")

    split = json.loads(args.split_file.read_text(encoding="utf-8"))
    if "test" not in split or not split["test"]:
        raise ValueError("Split JSON must contain a non-empty 'test' list.")
    test_ids = list(split["test"])
    if args.limit_test > 0:
        test_ids = test_ids[:args.limit_test]
    missing = [case_id for case_id in test_ids
               if not (args.cache_dir / f"{case_id}.pt").is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} test cache files are missing. Examples: {missing[:5]}. "
            "Pass the directory containing <case-id>.pt files, not its parent."
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")
    print(f"Test cases: {len(test_ids)}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Cache: {args.cache_dir}")
    print(f"Estimator settings: K={K_LIST}; spacing={DEFAULT_SPACING}, {SPACINGS} mm")
    print(f"Radii (mm): {RADII_MM}; draws/setting/case: {args.draws}")
    model = load_model(args.checkpoint, device)

    per_case = {}
    for name, k, spacing in setting_rows():
        per_case[(name, k, spacing)] = {}

    case_rows = []
    for case_id in tqdm(test_ids, desc="ISLES-2022 sampling invariance"):
        image, _label = load_case(args.cache_dir, case_id)
        # One inference per case: all K/spacing settings reuse this prediction.
        probs_2mm = infer_probs(
            model, image, device, args.patch, args.sw_batch_size, args.overlap
        )
        for name, k, spacing in setting_rows():
            probs, pred = resample_prediction(probs_2mm, args.spacing, spacing)
            lesion_p = probs[1]
            lesion_mask = pred == 1
            draws_out = []
            for draw in range(args.draws):
                # Same deterministic draw schedule across cases/settings.
                draw_seed = args.seed + 1000003 * draw + 97 * k + int(round(spacing * 100))
                value = concentration_draw(
                    lesion_p, lesion_mask, RADII_MM, k, spacing, draw_seed
                )
                if value is not None:
                    draws_out.append(value)
            if draws_out:
                arr = np.asarray(draws_out, dtype=np.float64)
                per_case[(name, k, spacing)][case_id] = arr
                row = {
                    "case": case_id, "setting": name, "K": k,
                    "spacing_mm": spacing, "n_valid_draws": len(draws_out),
                }
                for j, radius in enumerate(RADII_MM):
                    row[f"rho_r{radius:g}_mean"] = float(arr[:, j].mean())
                    row[f"rho_r{radius:g}_sd_draws"] = float(arr[:, j].std(ddof=1)) if len(arr) > 1 else np.nan
                case_rows.append(row)
        del probs_2mm
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not case_rows:
        raise RuntimeError(
            "No valid predicted lesion surfaces were found. Check checkpoint, "
            "cache, spacing, and whether the model predicts lesions on test cases."
        )

    case_df = pd.DataFrame(case_rows)
    case_csv = args.out_dir / "isles22_sampling_invariance_per_case.csv"
    case_df.to_csv(case_csv, index=False)

    summary = build_summary(per_case, args.draws)
    summary_csv = args.out_dir / "isles22_sampling_invariance_summary.csv"
    summary.to_csv(summary_csv, index=False)
    latex_path = args.out_dir / "isles22_sampling_invariance.tex"
    latex_path.write_text(make_latex(summary), encoding="utf-8")

    # Plot mean concentration by setting, with between-case standard deviation.
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(summary))
    for radius in RADII_MM:
        ax.errorbar(
            x, summary[f"rho_r{radius:g}_mean"],
            yerr=summary[f"rho_r{radius:g}_sd_cases"],
            marker="o", capsize=3, label=f"r={radius:g} mm",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(summary["setting"], rotation=30, ha="right")
    ax.set_ylabel(r"Maximum concentration $\rho_s$")
    ax.set_title("ISLES-2022: sampling and voxel-spacing invariance")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out_dir / "isles22_sampling_invariance.png", dpi=180)
    plt.close(fig)

    print("\n===== SUMMARY =====")
    cols = ["setting", "n_cases", "max_relative_change_pct", "max_sampling_cv_pct"]
    print(summary[cols].round(3).to_string(index=False))
    print(f"\nSaved:\n  {case_csv}\n  {summary_csv}\n  {latex_path}\n"
          f"  {args.out_dir / 'isles22_sampling_invariance.png'}")
    print("\nNote: this is a post-hoc estimator robustness study, not a model-training ablation.")


if __name__ == "__main__":
    main()
