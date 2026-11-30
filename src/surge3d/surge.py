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


def surge_terms(p_c, pred_mask, radii, K, spacing, tube_w, min_pts, mode="area", full=False):
    """For one class: list over scales of (x, q), or None if the predicted surface is too small.
      alpha_i = fraction of surface samples within radius r_i of sample i (area fraction of patch i)
      x_i     = r_i / R_c, normalised radius, R_c = sqrt(A_c / 4 pi) with A_c ~ (#surface voxels) * spacing^2
      q_i     = fraction of the total boundary-uncertainty mass inside patch i
    mode="area" (default, used by E2) returns (alpha, q) pairs; mode="radius" returns (x, q) pairs;
    full=True returns (alphas, xs, qs). Geometry is detached; q is differentiable w.r.t. p_c.
    """
    with torch.no_grad():
        idx = surface_voxels(pred_mask).nonzero()
        n = idx.shape[0]
        if n < min_pts:
            return None
        Rc = float(np.sqrt(n * spacing ** 2 / (4 * np.pi)))        # from the FULL surface, independent of K
        if n > K:
            idx = idx[torch.randperm(n, device=idx.device)[:K]]   # uniform => equal area weights
        pts = idx.float() * spacing                                # physical mm
        Dm = torch.cdist(pts, pts)
        Ns = [(Dm <= r).float() for r in radii]
        alphas = [N.sum(1) / idx.shape[0] for N in Ns]
        xs = [torch.full_like(a, r / Rc) for a, r in zip(alphas, radii)]
    U = binary_entropy(p_c)
    Ubar = F.avg_pool3d(U[None, None], 2 * tube_w + 1, 1, tube_w, count_include_pad=False)[0, 0]
    u = Ubar[idx[:, 0], idx[:, 1], idx[:, 2]]
    tot = u.sum() + 1e-8
    qs = [(N @ u) / tot for N in Ns]
    if full:
        return alphas, xs, qs
    return list(zip(alphas if mode == "area" else xs, qs))


def envelope(alpha, C0, beta):
    return C0 * alpha.clamp_min(1e-8).pow(beta)


def surge_loss(logits, env, S, spacing, mode="area"):
    """env: {class_id: (C0, beta3)}. Sum over classes and scales, mean over patches in the batch."""
    probs = torch.softmax(logits.float(), 1)
    pred = probs.argmax(1)
    B, total = logits.shape[0], logits.new_zeros(()).float()
    for b in range(B):
        for c in (1, 2):
            if c not in env:
                continue
            terms = surge_terms(probs[b, c], (pred[b] == c).detach(), S["radii"][c], S["K"],
                                spacing, S["tube_w"], S["min_pts"], mode=mode)
            if terms is None:
                continue
            C0, beta = env[c]
            omega = 1.0 / len(terms)
            for x, q in terms:
                v = torch.relu(q - envelope(x, C0, beta))
                total = total + omega * (v ** 2).mean()
    return total / B