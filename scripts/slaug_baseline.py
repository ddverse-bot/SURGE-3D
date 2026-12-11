#!/usr/bin/env python

import argparse, json, os, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from tqdm.auto import tqdm

import randconv_baseline as rb          # shared data pipeline, network, validation and evaluation

ROOT = rb.ROOT


# ============================================================================== augmentation
def trunc_normal(mean, std, k=2.0):
    """N(mean, std^2) truncated to mean +- k*std (rejection sampling)."""
    while True:
        z = float(torch.randn(1))
        if abs(z) <= k:
            return mean + std * z


def bezier_map(v, lo, hi, inverse, n=1000):
    """Constrained cubic Bezier intensity mapping of the values v (1-D tensor in [lo, hi]).
    P0=(lo,lo), P3=(hi,hi) (inverse: P0=(lo,hi), P3=(hi,lo)); P1, P2 random in [lo,hi]^2. Monotone by construction."""
    t = torch.linspace(0, 1, n, device=v.device)
    p = torch.rand(4, device=v.device) * (hi - lo) + lo                      # x1, y1, x2, y2
    y0, y3 = (hi, lo) if inverse else (lo, hi)
    b0, b1, b2, b3 = (1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2, t ** 3
    xs = b0 * lo + b1 * p[0] + b2 * p[2] + b3 * hi
    ys = b0 * y0 + b1 * p[1] + b2 * p[3] + b3 * y3
    xs = xs.sort().values; ys = ys.sort(descending=inverse).values            # monotone look-up table
    idx = torch.bucketize(v, xs).clamp(1, n - 1)
    x0, x1, f0, f1 = xs[idx - 1], xs[idx], ys[idx - 1], ys[idx]
    w = ((v - x0) / (x1 - x0).clamp_min(1e-8)).clamp(0, 1)
    return f0 + w * (f1 - f0)


class LocationScale:
    """GLA / LLA of SLAug for tensors (B, 1, D, H, W) with values in [0, 1] and masks (B, 1, D, H, W) with class ids."""
    def __init__(self, sigma1=0.1, sigma2=0.5, p_inv=0.5, p_inv_first=1.0, num_classes=3, min_vox=16, fg_thr=0.0):
        self.s1, self.s2, self.p_inv, self.p_first = sigma1, sigma2, p_inv, p_inv_first
        self.C, self.min_vox, self.thr = num_classes, min_vox, fg_thr

    def _region(self, xi, region, inverse):
        v = xi[region]
        if v.numel() < self.min_vox:
            return None
        lo, hi = float(v.min()), float(v.max())
        if hi - lo < 1e-6:
            return None
        return trunc_normal(1.0, self.s1) * bezier_map(v, lo, hi, inverse) + trunc_normal(0.0, self.s2)

    @torch.no_grad()
    def gla(self, x):
        out = x.clone()
        for i in range(x.shape[0]):
            fg = x[i, 0] > self.thr; nv = self._region(x[i, 0], fg, False)
            if nv is not None:
                out[i, 0][fg] = nv
        return out

    @torch.no_grad()
    def lla(self, x, m):
        out = x.clone()
        for i in range(x.shape[0]):
            fg = x[i, 0] > self.thr
            for c in range(self.C):
                inverse = float(torch.rand(1)) < (self.p_first if c == 0 else self.p_inv)
                reg = fg & (m[i, 0] == c); nv = self._region(x[i, 0], reg, inverse)
                if nv is not None:
                    out[i, 0][reg] = nv
        return out


def saliency_map(model, x_g, y, loss_fn, grid=3, loss_scale=1024.0):
    """s = min-max normalised, smoothed |d loss / d x_g| (L2 over channels), one map per sample, in [0, 1]."""
    if grid <= 1:
        return torch.ones_like(x_g)                       # paper: g = 1 -> saliency 1 everywhere (GLA only)
    x = x_g.detach().clone().requires_grad_(True)
    with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=x.is_cuda):
        logits = model(x)
    loss = loss_fn(logits.float(), y)
    (g,) = torch.autograd.grad(loss * loss_scale, x)      # scaled so fp16 gradients do not underflow; normalised below
    g = g.float().norm(dim=1, keepdim=True)
    if (not torch.isfinite(g).all()) or float(g.max()) == 0.0:
        return torch.ones_like(x_g)
    s = F.interpolate(F.adaptive_avg_pool3d(g, grid), size=tuple(x.shape[2:]), mode="trilinear", align_corners=False)
    mn, mx = s.amin(dim=(2, 3, 4), keepdim=True), s.amax(dim=(2, 3, 4), keepdim=True)
    return ((s - mn) / (mx - mn).clamp_min(1e-12)).detach()


def selftest():
    torch.manual_seed(0)
    for _ in range(20):
        z = trunc_normal(0.0, 0.5); assert abs(z) <= 1.0 + 1e-9
    v = torch.linspace(0.1, 0.9, 2000)
    for inv in (False, True):
        for _ in range(20):
            o = bezier_map(v, 0.1, 0.9, inv)
            assert float(o.min()) >= 0.1 - 1e-4 and float(o.max()) <= 0.9 + 1e-4
            d = o[1:] - o[:-1]
            assert (d <= 1e-5).all() if inv else (d >= -1e-5).all()               # monotone
            ends = (float(o[0]), float(o[-1])); assert (abs(ends[0] - 0.9) < 1e-3 and abs(ends[1] - 0.1) < 1e-3) if inv \
                else (abs(ends[0] - 0.1) < 1e-3 and abs(ends[1] - 0.9) < 1e-3)
    x = torch.rand(2, 1, 24, 24, 24); x[:, :, :4] = 0.0                              # blank slab
    m = torch.randint(0, 3, x.shape)
    ls = LocationScale()
    for out in (ls.gla(x), ls.lla(x, m)):
        assert out.shape == x.shape and torch.isfinite(out).all() and not torch.equal(out, x)
        assert torch.equal(out[:, :, :4], x[:, :, :4])                               # blank voxels untouched
    net = torch.nn.Conv3d(1, 3, 3, padding=1)
    lf = lambda l, y: F.cross_entropy(l, y[:, 0])
    s = saliency_map(net, x, m, lf, grid=3)
    assert s.shape == x.shape and float(s.min()) >= 0 and float(s.max()) <= 1 + 1e-6 and float(s.max()) > 0.99
    assert torch.equal(saliency_map(net, x, m, lf, grid=1), torch.ones_like(x))
    print("selftest OK")


# ============================================================================== training
def train(a):
    device = rb.device_cuda(); rb.set_seed(a.seed)
    _, DataLoader, Dataset, collate, _, DiceCELoss, _, T = rb.get_monai()
    root = rb.find_msd_root(a.msd_root); cases = rb.msd_cases(root); files = rb.msd_split(cases)
    cache = Path(a.cache) if a.cache else (ROOT / "work_ablation" / "cache" if (ROOT / "work_ablation" / "cache").exists()
                                           else ROOT / "work_randconv" / "cache")
    rb.build_cache(cases, cache); print("cache:", cache, {k: len(v) for k, v in files.items()})
    train_data = [rb.load_case(cache, c) for c in tqdm(files["train"], desc="load train to RAM")]
    K3, P = ["image", "label"], rb.PATCH
    tf = T.Compose([
        T.CastToTyped(keys=K3, dtype=(torch.float32, torch.long)), T.SpatialPadd(keys=K3, spatial_size=(P,) * 3),
        T.RandCropByLabelClassesd(keys=K3, label_key="label", spatial_size=(P,) * 3, ratios=[1, 1, 2],
                                  num_classes=3, num_samples=rb.NUM_SAMPLES),
        T.RandFlipd(keys=K3, prob=0.5, spatial_axis=0), T.RandFlipd(keys=K3, prob=0.5, spatial_axis=1),
        T.RandFlipd(keys=K3, prob=0.5, spatial_axis=2),
        T.RandAffined(keys=K3, prob=0.2, rotate_range=(0.17,) * 3, scale_range=(0.1,) * 3,
                      mode=("bilinear", "nearest"), padding_mode="border"),
        T.RandScaleIntensityd(keys="image", factors=0.1, prob=0.5), T.RandShiftIntensityd(keys="image", offsets=0.1, prob=0.5),
        T.RandGaussianNoised(keys="image", prob=0.2, std=0.01)])
    ds = Dataset(train_data, tf); nw = 0 if os.name == "nt" else 2

    def loader(seed):
        tf.set_random_state(seed); g = torch.Generator(); g.manual_seed(seed)
        return DataLoader(ds, batch_size=1, shuffle=True, num_workers=nw, collate_fn=collate, generator=g,
                          persistent_workers=nw > 0)

    tag = f"SLAug_{a.variant}_s{a.seed}"; d = ROOT / "checkpoints" / tag; d.mkdir(parents=True, exist_ok=True)
    last, best_p = d / "last.pt", d / "best.pt"
    model = rb.make_model(device); seg_loss = DiceCELoss(to_onehot_y=True, softmax=True, lambda_ce=1.0, lambda_dice=1.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs); scaler = torch.amp.GradScaler("cuda")
    aug = LocationScale(sigma1=a.sigma1, sigma2=a.sigma2)
    start, best, log = 0, -1.0, []
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"]); start, best, log = ck["epoch"] + 1, ck["best"], ck["log"]
        if start >= a.epochs:
            print(f"[{tag}] already trained"); return
        print(f"[{tag}] resuming from epoch {start}")
    json.dump(vars(a), open(d / "config.json", "w"), indent=1, default=str)
    dl = loader(a.seed + start)
    for ep in range(start, a.epochs):
        model.train(); t0 = time.time(); torch.cuda.reset_peak_memory_stats(); lt, ls = [], []
        for batch in dl:
            x, y = batch["image"].to(device), batch["label"].to(device)
            sal_mean = float("nan")
            if a.variant == "gla":
                xs = aug.gla(x)
            elif a.variant == "lla":
                xs = aug.lla(x, y)
            else:
                x_g, x_l = aug.gla(x), aug.lla(x, y)
                if a.variant == "full":                                          # saliency-balancing fusion
                    s = saliency_map(model, x_g, y, seg_loss, grid=a.grid); sal_mean = float(s.mean())
                    xs = torch.cat([x_g, s * x_g + (1.0 - s) * x_l])
                else:                                                            # no_sbf: both views, no fusion
                    xs = torch.cat([x_g, x_l])
            ys = y.repeat(xs.shape[0] // y.shape[0], 1, 1, 1, 1)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(xs)
            loss = seg_loss(logits.float(), ys)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            lt.append(float(loss)); ls.append(sal_mean)
        sched.step()
        rec = dict(epoch=ep, task=float(np.mean(lt)), sal_mean=float(np.nanmean(ls)) if not np.all(np.isnan(ls)) else float("nan"),
                   epoch_time=time.time() - t0, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9)
        if (ep + 1) % 10 == 0 or ep + 1 == a.epochs:
            vl, vt = rb.validate(model, cache, files["val"], device)
            rec.update(val_liver=vl, val_tumour=vt, val_mean=float(np.nanmean([vl, vt])))
            if rec["val_mean"] > best:
                best = rec["val_mean"]; torch.save(model.state_dict(), best_p)
        log.append(rec)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), epoch=ep, best=best, log=log), last)
        print(f"[{tag}] ep {ep+1}/{a.epochs} loss {rec['task']:.4f} sal {rec['sal_mean']:.3f} {rec['epoch_time']:.0f}s "
              f"{rec['peak_mem_gb']:.1f}GB" + (f" | val liver {rec['val_liver']:.3f} tumour {rec['val_tumour']:.3f}" if "val_mean" in rec else ""))
    json.dump(log, open(d / "log.json", "w"), default=float)


# ============================================================================== CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, default=0); t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--variant", choices=["full", "no_sbf", "gla", "lla"], default="full")
    t.add_argument("--grid", type=int, default=3, help="saliency smoothing grid g (paper: 3 for abdominal organs)")
    t.add_argument("--sigma1", type=float, default=0.1, help="scale factor std (paper 0.1)")
    t.add_argument("--sigma2", type=float, default=0.5, help="location factor std (paper 0.5)")
    t.add_argument("--msd-root"); t.add_argument("--cache")
    e = sub.add_parser("eval")
    e.add_argument("--seeds", type=int, nargs="+", default=[0]); e.add_argument("--variant", choices=["full", "no_sbf", "gla", "lla"], default="full")
    e.add_argument("--sets", nargs="+", default=["amos_ct", "amos_mri", "pet", "pet_ct"],
                   choices=["msd_test", "amos_ct", "amos_mri", "pet", "pet_ct"])
    e.add_argument("--amos-root", default=str(ROOT / "data")); e.add_argument("--pet-cache", default=str(ROOT / "cache" / "pet"))
    e.add_argument("--msd-root"); e.add_argument("--ckpt", help="explicit checkpoint (single seed only)")
    a = ap.parse_args()
    if a.cmd == "eval":
        a.method = "SLAug"
    {"selftest": lambda: selftest(), "train": lambda: train(a), "eval": lambda: rb.evaluate(a)}[a.cmd]()


if __name__ == "__main__":
    main()