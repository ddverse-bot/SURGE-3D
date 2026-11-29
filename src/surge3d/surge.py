"""3D-SURGE: boundary-tube uncertainty concentration over multiscale surface patches + envelope hinge loss.

Ported 1:1 from the notebook; the only change is that spacing / hyper-parameters are explicit arguments
instead of globals. Geometry (surface, samples, patch membership) is detached; gradients flow through the
uncertainty values only (Stage A).
"""
import numpy as np
import torch
import torch.nn.functional as F


def binary_entropy(p, eps=1e-7):
    p = p.clamp(eps, 1 - eps)
    return -(p * torch.log(p) + (1 - p) * torch.log(1 - p)) / np.log(2.0)


def multiclass_entropy(probs, eps=1e-7):          # (C, ...) -> (...)
    p = probs.clamp_min(eps)
    return -(p * torch.log(p)).sum(0) / np.log(probs.shape[0])


def surface_voxels(mask):
    """Boundary voxels of a bool mask (D,H,W). Volume borders are NOT treated as surface."""
    m = mask[None, None].float()
    eroded = -F.max_pool3d(-m, 3, 1, 1)
    return ((m - eroded) > 0.5)[0, 0]


def surge_terms(p_c, pred_mask, radii, K, spacing, tube_w, min_pts):
    """For one class: list over scales of (alpha, q), or None if the predicted surface is too small.
      alpha_i = fraction of surface samples within radius r_i of sample i (area fraction of patch i)
      q_i     = fraction of the total boundary-uncertainty mass inside patch i
    """
    with torch.no_grad():
        idx = surface_voxels(pred_mask).nonzero()
        n = idx.shape[0]
        if n < min_pts:
            return None
        if n > K:
            idx = idx[torch.randperm(n, device=idx.device)[:K]]   # uniform => equal area weights
        pts = idx.float() * spacing                                # physical mm
        Dm = torch.cdist(pts, pts)
        Ns = [(Dm <= r).float() for r in radii]
    U = binary_entropy(p_c)
    Ubar = F.avg_pool3d(U[None, None], 2 * tube_w + 1, 1, tube_w, count_include_pad=False)[0, 0]
    u = Ubar[idx[:, 0], idx[:, 1], idx[:, 2]]
    tot = u.sum() + 1e-8
    return [(N.sum(1) / idx.shape[0], (N @ u) / tot) for N in Ns]


def envelope(alpha, C0, beta):
    return C0 * alpha.clamp_min(1e-8).pow(beta)


def surge_loss(logits, env, S, spacing):
    """env: {class_id: (C0, beta3)}. Sum over classes and scales, mean over patches in the batch."""
    probs = torch.softmax(logits.float(), 1)
    pred = probs.argmax(1)
    B, total = logits.shape[0], logits.new_zeros(()).float()
    for b in range(B):
        for c in (1, 2):
            terms = surge_terms(probs[b, c], (pred[b] == c).detach(), S["radii"][c], S["K"],
                                spacing, S["tube_w"], S["min_pts"])
            if terms is None:
                continue
            C0, beta = env[c]
            omega = 1.0 / len(terms)
            for alpha, q in terms:
                v = torch.relu(q - envelope(alpha, C0, beta))
                total = total + omega * (v ** 2).mean()
    return total / B
