"""Evaluate the trained E2 model on MSD internal test (13), AMOS CT and AMOS MRI."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from .data import amos_cases, amos_liver, cache_cases, get_split, load_case, msd_cases
from .metrics import eval_case
from .model import infer_probs, load_weights, make_model
from .surge import multiclass_entropy

SETS = ("amos_ct", "amos_mri", "msd_test")
KEY_METRICS = ["dice_organ", "iou_organ", "hd95_organ", "asd_organ", "nsd_organ", "dice_liver", "dice_tumour",
               "ece_organ", "ece_liver", "brier_organ", "auroc_band", "auprc_band", "viol_rate_liver"]


def resolve_set(name, cfg, paths, amos_dir=None):
    """-> dict(cases, modality, mode, cache, label_fn). Raises a helpful error if data is missing."""
    if name == "msd_test":
        split, files = get_split(msd_cases(paths.data), paths.split_file)
        return dict(cases=files["test"], modality="ct", mode="msd", cache=paths.cache_dir(cfg, "msd"), label_fn=None)
    if name in ("amos_ct", "amos_mri"):
        mod = name.split("_")[1]
        amos = amos_cases(amos_dir or paths.data / "amos22")
        if not amos[mod]:
            raise FileNotFoundError(f"No labelled AMOS {mod.upper()} cases under {amos_dir or paths.data / 'amos22'}. "
                                    f"Run: python -m surge3d.cli download-amos --n-ct 5 --n-mri 5")
        return dict(cases=amos[mod], modality=mod, mode="amos", cache=paths.cache_dir(cfg, name), label_fn=amos_liver)
    raise ValueError(f"unknown set {name}; choose from {SETS}")


def save_qualitative(model, d, cfg, device, path, title):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    probs = infer_probs(model, d["image"].float()[None].to(device), cfg["patch"], device)
    pred, ent = probs.argmax(0).cpu(), multiclass_entropy(probs).cpu()
    gt = d["label"][0]; zz = int(torch.nonzero(gt > 0)[:, 2].float().mean()) if (gt > 0).any() else gt.shape[2] // 2
    fig, ax = plt.subplots(1, 4, figsize=(16, 4))
    for a, (t, im, cm, vr) in zip(ax, [("image", d["image"][0, :, :, zz].float(), "gray", None),
                                       ("GT", gt[:, :, zz], "viridis", (0, 2)), ("E2 pred", pred[:, :, zz], "viridis", (0, 2)),
                                       ("E2 entropy", ent[:, :, zz], "magma", (0, 1))]):
        a.imshow(np.rot90(im.numpy()), cmap=cm, **({} if vr is None else dict(vmin=vr[0], vmax=vr[1])))
        a.set_title(f"{t} | {title}"); a.axis("off")
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close(fig)


def run_eval(cfg, paths, sets, ckpt, device, env=None, max_cases=None, out_dir=None, amos_dir=None, qualitative=False):
    out_dir = Path(out_dir or paths.results); out_dir.mkdir(parents=True, exist_ok=True)
    model = make_model(device); load_weights(model, ckpt, device); model.eval()
    rows = []
    for name in sets:
        s = resolve_set(name, cfg, paths, amos_dir)
        cases = s["cases"][:max_cases] if max_cases else s["cases"]
        if s["mode"] == "amos":   # (msd_test cases are cached during training / `prepare`)
            cache_cases(cases, s["cache"], cfg, s["modality"], s["label_fn"], desc=f"preprocess {name}")
        else:
            cache_cases(cases, s["cache"], cfg, s["modality"], None, desc=f"preprocess {name}")
        for c in tqdm(cases, desc=f"eval {name}"):
            r = eval_case(model, load_case(c, s["cache"]), cfg, device, env, s["mode"]); r["dataset"] = name; rows.append(r)
        if qualitative and cases:
            save_qualitative(model, load_case(cases[0], s["cache"]), cfg, device, out_dir / f"qualitative_{name}.png", name)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_case_metrics.csv", index=False)
    metrics = [c for c in df.columns if c not in ("case", "dataset")]
    summ = df.groupby("dataset")[metrics].agg(["mean", "std"])
    summ.to_csv(out_dir / "summary_mean_std.csv")
    show = [m for m in KEY_METRICS if m in df.columns]
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 50)
    print("\n=== E2 results (mean over cases; n per set below) ===")
    print(df.groupby("dataset")[show].mean().round(4).assign(n=df.groupby("dataset").size()).to_string())
    print(f"\nPer-case + summary CSVs written to {out_dir}")
    return df
