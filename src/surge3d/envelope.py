import numpy as np
import torch
from monai.transforms import Compose, CastToTyped, RandCropByLabelClassesd, SpatialPadd
from tqdm.auto import tqdm

from .data import K3, load_case
from .model import amp_ctx
from .surge import surge_terms


def collect_pairs(model, cfiles, cache_dir, cfg, device, mode="area", n_patches=4):
    """Concentration pairs (alpha or r/R_c, q) per foreground class from patches of `cfiles`."""
    P, S, sp = cfg["patch"], cfg["surge"], cfg["spacing"]
    crop = Compose([CastToTyped(keys=K3, dtype=(torch.float32, torch.long)),
                    SpatialPadd(keys=K3, spatial_size=(P, P, P)),
                    RandCropByLabelClassesd(keys=K3, label_key="label", spatial_size=(P, P, P),
                                            ratios=[1, 1, 2], num_classes=3, num_samples=n_patches)])
    crop.set_random_state(123)
    rec = {1: ([], []), 2: ([], [])}
    model.eval()
    for c in tqdm(cfiles, desc=f"collect ({mode}, tube={S['tube_w']}, K={S['K']})"):
        for pch in crop(load_case(c, cache_dir)):
            with torch.no_grad(), amp_ctx(device):
                logits = model(pch["image"][None].to(device))
            probs = torch.softmax(logits.float(), 1)[0]; pred = probs.argmax(0)
            for cl in (1, 2):
                with torch.no_grad():
                    terms = surge_terms(probs[cl], pred == cl, S["radii"][cl], S["K"], sp, S["tube_w"], S["min_pts"], mode=mode)
                if terms is None:
                    continue
                for a, q in terms:
                    rec[cl][0].append(a.cpu()); rec[cl][1].append(q.cpu())
    return {cl: (torch.cat(v[0]).numpy(), torch.cat(v[1]).numpy()) for cl, v in rec.items() if v[0]}


def fit_envelope(x, q, quantile, nbins=10):
    """Upper-quantile envelope in log-log space: log b = log C0 + beta3 log x. Returns (C0<=1, beta3)."""
    lx = np.log(np.clip(x, 1e-8, None)); edges = np.linspace(lx.min(), lx.max() + 1e-9, nbins + 1)
    xs, ys = [], []
    for i in range(nbins):
        sel = (lx >= edges[i]) & (lx < edges[i + 1])
        if sel.sum() >= 20:
            xs.append(lx[sel].mean()); ys.append(np.log(np.quantile(q[sel], quantile) + 1e-8))
    if len(xs) < 3:
        return 1.0, 1.0
    beta, logC = np.polyfit(xs, ys, 1)
    return float(min(np.exp(logC), 1.0)), float(np.clip(beta, 0.05, 3.0))