"""Test the trained E2 (MSD Task03 liver, CT) on ENHANCE.PET studies - NO training, fitting or fine-tuning.

Two arms with the SAME frozen model: CT arm (the PET/CT's CT; in-modality sanity check) and PET arm (zero-shot, PET
rescaled with 0.5-99.5 percentiles). The predicted liver mask (pred > 0, i.e. liver+tumour) is compared with the dataset's
CT-derived liver label, and applied to the PET grid for liver volume (mL) and uptake statistics (mean/median/SD/P90 inside
the mask eroded by 2 voxels). PET units are whatever the dataset stores; percentage uptake errors are unit-independent.
"""
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .metrics import det_metrics, dice_t, ece_brier, surf_metrics
from .model import infer_probs, is_cuda, load_weights, make_model
from .pet_data import load_pet
from .surge import binary_entropy, envelope, surface_voxels, surge_terms


def pet_stats(raw, mask, spacing):
    if int(mask.sum()) == 0:
        return dict(vol_ml=0.0, mean=np.nan, median=np.nan, sd=np.nan, p90=np.nan)
    er = (-F.max_pool3d(-mask[None, None].float(), 5, 1, 2)[0, 0]) > 0.5
    v = raw[er if int(er.sum()) > 200 else mask]
    return dict(vol_ml=float(mask.sum()) * spacing ** 3 / 1000.0, mean=float(v.mean()), median=float(v.median()),
                sd=float(v.std()) if v.numel() > 1 else np.nan, p90=float(torch.quantile(v[:2_000_000].float(), 0.9)))


@torch.no_grad()
def eval_pet_case(model, d, cid, arm, env, cfg, device):
    S, sp = cfg["surge"], cfg["spacing"]
    x = d[arm].float()[None, None].to(device); gt = d["liver"].to(device).bool(); raw = d["pet_raw"].to(device)
    if is_cuda(device): torch.cuda.synchronize()
    t0 = time.time(); probs = infer_probs(model, x, cfg["patch"], device)
    if is_cuda(device): torch.cuda.synchronize()
    t_inf = time.time() - t0
    pred = probs.argmax(0); organ = pred > 0; po = (probs[1] + probs[2]).clamp(0, 1)
    r = dict(case=cid, arm=arm, inference_s=t_inf)
    for name, a in (("organ", organ), ("liverclass", pred == 1)):
        r[f"dice_{name}"] = dice_t(a, gt); r[f"iou_{name}"] = float((a & gt).sum()) / max(float((a | gt).sum()), 1)
        r.update({f"{k}_{name}": v for k, v in surf_metrics(a.cpu().numpy(), gt.cpu().numpy(), sp).items()})
    roi = F.max_pool3d((organ | gt)[None, None].float(), 11, 1, 5)[0, 0] > 0
    r["ece_organ"], r["brier_organ"] = ece_brier(po[roi], gt[roi].float())
    U, E = binary_entropy(po), (organ != gt)
    band = F.max_pool3d(surface_voxels(organ)[None, None].float(), 7, 1, 3)[0, 0] > 0
    r.update(det_metrics(U, E, roi, "roi")); r.update(det_metrics(U, E, band, "band"))
    if env and 1 in env:                                           # area envelope of the liver class, as in training
        torch.manual_seed(0)
        terms = surge_terms(po, organ, S["radii"][1], S["K_eval"], sp, S["tube_w"], S["min_pts"])
        if terms is not None:
            C0, beta = env[1]
            r["viol_rate_organ"] = float(np.mean([float((q > envelope(a, C0, beta)).float().mean()) for a, q in terms]))
            r["viol_mag_organ"] = float(np.mean([float(torch.relu(q - envelope(a, C0, beta)).mean()) for a, q in terms]))
    sp_, sr_ = pet_stats(raw, organ, sp), pet_stats(raw, gt, sp)
    r.update({f"{k}_pred": v for k, v in sp_.items()}); r.update({f"{k}_ref": v for k, v in sr_.items()})
    r["vol_err_pct"] = 100 * (sp_["vol_ml"] - sr_["vol_ml"]) / max(sr_["vol_ml"], 1e-6)
    r["mean_err_pct"] = 100 * (sp_["mean"] - sr_["mean"]) / (abs(sr_["mean"]) + 1e-9) if np.isfinite(sp_["mean"]) else np.nan
    return r, organ


def export_region(d, mask, tag, cid, out_dir, margin=5):
    """Cropped, masked liver-region PET (raw units) + mask as NIfTI on the CT 2 mm grid."""
    m_ = mask.cpu(); idx = torch.nonzero(m_)
    if idx.numel() == 0:
        return
    mn = (idx.min(0).values - margin).clamp(min=0); mx = torch.minimum(idx.max(0).values + margin + 1, torch.tensor(m_.shape))
    sl = tuple(slice(int(a), int(b)) for a, b in zip(mn, mx))
    aff = d["affine"].copy(); aff[:3, 3] = (d["affine"] @ np.array([*mn.tolist(), 1.0]))[:3]
    mm = m_[sl].numpy().astype(np.uint8); pet = d["pet_raw"][sl].numpy()
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image((pet * mm).astype(np.float32), aff), str(out_dir / f"{cid}_{tag}_PET_liver.nii.gz"))
    nib.save(nib.Nifti1Image(mm, aff), str(out_dir / f"{cid}_{tag}_mask.nii.gz"))


def run_pet_eval(cfg, P, ckpt, env, device, arms=("ct", "pet"), max_cases=None, export=False, tag="E2"):
    ids = json.load(open(P.splits / "enhancepet_eval_cases.json")) if (P.splits / "enhancepet_eval_cases.json").exists() \
        else sorted(p.stem for p in P.cache.glob("*.pt"))
    ids = [i for i in ids if (P.cache / f"{i}.pt").exists()][:max_cases]
    if not ids:
        raise SystemExit(f"no cached PET studies in {P.cache}. Run: python -m surge3d.cli pet-prepare")
    model = make_model(device); load_weights(model, ckpt, device); model.eval()
    rows = []
    for cid in tqdm(ids, desc=f"{tag} on ENHANCE.PET"):
        d = load_pet(cid, P.cache)
        for arm in arms:
            r, organ = eval_pet_case(model, d, cid, arm, env, cfg, device); r["model"] = tag; rows.append(r)
            if export and arm == "pet":
                export_region(d, organ, tag, cid, P.results / "liver_region")
        if export:
            export_region(d, d["liver"].bool(), "reference", cid, P.results / "liver_region")
    df = pd.DataFrame(rows); P.results.mkdir(parents=True, exist_ok=True)
    df.to_csv(P.results / "per_case_metrics.csv", index=False)
    pm = [c for c in df.columns if c not in ("case", "arm", "model")]
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
    means = df.groupby("arm")[pm].mean().T; means.to_csv(P.results / "arm_means.csv")
    print(f"\n=== {tag}: per-arm means over {len(ids)} studies (distances in mm) ===")
    print(means.loc[[m for m in ("dice_organ", "iou_organ", "hd95_organ", "asd_organ", "nsd_organ", "dice_liverclass", "ece_organ",
                                  "auroc_band", "vol_err_pct", "mean_err_pct", "viol_rate_organ") if m in means.index]].round(4).to_string())
    if "pet" in arms:
        s = df[df.arm == "pet"]
        print("\nPET-arm liver-region errors vs reference mask:",
              {"|vol err| %": round(float(np.nanmean(np.abs(s.vol_err_pct))), 2), "|mean uptake err| %": round(float(np.nanmean(np.abs(s.mean_err_pct))), 2),
               "typical reference-liver PET value": round(float(s.mean_ref.median()), 3)})
    print(f"\nWrote per_case_metrics.csv and arm_means.csv to {P.results}")
    return df
