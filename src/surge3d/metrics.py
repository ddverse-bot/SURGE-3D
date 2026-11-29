"""Segmentation / boundary / calibration / uncertainty metrics (ported from the notebook).

Two evaluation modes:
  msd   : 3-class (bg/liver/tumour) ground truth -> liver, tumour and organ (liver+tumour) metrics.
  amos  : AMOS provides a whole-liver label only (no tumour). The model's liver+tumour prediction (pred > 0)
          is compared with the AMOS liver, so metrics are reported for `organ`.
"""
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_erosion, distance_transform_edt
from sklearn.metrics import average_precision_score, roc_auc_score

from .model import infer_probs
from .surge import binary_entropy, envelope, multiclass_entropy, surface_voxels, surge_terms


def dice_t(a, b):
    s = a.sum() + b.sum()
    return float("nan") if (b.sum() == 0) else float(2 * (a & b).sum() / s)


def surf_metrics(pred, gt, spacing, tol=2.0):
    if pred.sum() == 0 or gt.sum() == 0:
        return dict(hd95=np.nan, asd=np.nan, nsd=np.nan)
    u = np.argwhere(pred | gt); mn, mx = np.maximum(u.min(0) - 3, 0), u.max(0) + 4
    sl = tuple(slice(a, b) for a, b in zip(mn, mx))
    a, b = pred[sl], gt[sl]
    sa, sb = a & ~binary_erosion(a, border_value=1), b & ~binary_erosion(b, border_value=1)
    d_ab = distance_transform_edt(~sb, sampling=spacing)[sa]
    d_ba = distance_transform_edt(~sa, sampling=spacing)[sb]
    both = np.concatenate([d_ab, d_ba])
    return dict(hd95=float(np.percentile(both, 95)), asd=float(both.mean()),
                nsd=float(((d_ab <= tol).sum() + (d_ba <= tol).sum()) / len(both)))


def ece_brier(p, y, nb=15):
    idx = (p * nb).clamp(max=nb - 1e-4).long()
    sp_ = torch.bincount(idx, weights=p, minlength=nb); sy = torch.bincount(idx, weights=y, minlength=nb)
    return float((sp_ - sy).abs().sum() / p.numel()), float(((p - y) ** 2).mean())


def det_metrics(U, E, m, tag, nmax=1_000_000):
    u, e = U[m], E[m].float()
    if u.numel() > nmax:
        sel = torch.randperm(u.numel(), device=u.device)[:nmax]; u, e = u[sel], e[sel]
    u, e = u.cpu().numpy(), e.cpu().numpy()
    if e.sum() == 0 or e.sum() == len(e):
        return {f"auroc_{tag}": np.nan, f"auprc_{tag}": np.nan}
    return {f"auroc_{tag}": roc_auc_score(e, u), f"auprc_{tag}": average_precision_score(e, u)}


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def eval_case(model, d, cfg, device, env=None, mode="msd"):
    S, sp = cfg["surge"], cfg["spacing"]
    img = d["image"].float()[None].to(device); gt = d["label"][0].to(device).long()
    _sync(device); t0 = time.time()
    probs = infer_probs(model, img, cfg["patch"], device)
    _sync(device); t_inf = time.time() - t0
    pred = probs.argmax(0); r = dict(case=d["id"], inference_s=t_inf)

    if mode == "msd":
        gt_organ = gt > 0
        targets = dict(liver=(pred == 1, gt == 1), tumour=(pred == 2, gt == 2), organ=(pred > 0, gt_organ))
        err, U = pred != gt, multiclass_entropy(probs)
        calib = {"liver": (probs[1], gt == 1), "tumour": (probs[2], gt == 2)}
        classes = ((1, "liver"), (2, "tumour"))
    elif mode == "amos":
        gt_organ = gt == 1
        targets = dict(organ=(pred > 0, gt_organ))
        p_org = 1 - probs[0]
        err, U = (pred > 0) != gt_organ, binary_entropy(p_org)
        calib = {"organ": (p_org, gt_organ)}
        classes = ((1, "liver"),)
    else:
        raise ValueError(mode)

    for name, (a, b) in targets.items():
        r[f"dice_{name}"] = dice_t(a, b)
        den = float((a | b).sum()); r[f"iou_{name}"] = float((a & b).sum()) / den if b.sum() > 0 else np.nan
        r.update({f"{k}_{name}": v for k, v in surf_metrics(a.cpu().numpy(), b.cpu().numpy(), sp).items()})

    fg = (pred > 0) | gt_organ
    roi = F.max_pool3d(fg[None, None].float(), 11, 1, 5)[0, 0] > 0
    for nm, (p, y) in calib.items():
        r[f"ece_{nm}"], r[f"brier_{nm}"] = ece_brier(p[roi], y[roi].float())
    sf = surface_voxels(pred > 0); band = F.max_pool3d(sf[None, None].float(), 7, 1, 3)[0, 0] > 0
    r.update(det_metrics(U, err, roi, "roi")); r.update(det_metrics(U, err, band, "band"))

    if env:
        torch.manual_seed(0)
        for cl, nm in classes:
            terms = surge_terms(probs[cl], pred == cl, S["radii"][cl], S["K_eval"], sp, S["tube_w"], S["min_pts"])
            if terms is None or cl not in env:
                continue
            C0, beta = env[cl]; vr, vm = [], []
            for k, (alpha, q) in enumerate(terms):
                r[f"rho_{nm}_s{k}"] = float(q.max())
                b = envelope(alpha, C0, beta)
                vr.append(float((q > b).float().mean())); vm.append(float(torch.relu(q - b).mean()))
            r[f"viol_rate_{nm}"], r[f"viol_mag_{nm}"] = float(np.mean(vr)), float(np.mean(vm))
    return r
