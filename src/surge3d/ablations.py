"""Ablations of the SURGE regulariser (MSD Task03 Liver CT, in-domain, one seed, one split).

Every variant starts from the SAME shared plain CE+Dice warm-up checkpoint (10 epochs) and then trains with SURGE until `epochs`.
Envelopes are fitted from the baseline E1 (inference only) with each variant's own estimator and then frozen, exactly as for E2
(cached in ablations/envelopes.json, so E1 is not needed again; you can also copy yours from Drive). The full model is NOT retrained:
it is your E2 checkpoint, only evaluated. Every variant is evaluated under the SAME reference estimator and reference envelope
(the full model's), so the violation-rate column is comparable.

Rows: single_scale | two_scales | geodesic (Dijkstra on the predicted-surface voxel graph) | radius_env | beta0/1/2 (fixed exponent) |
agg_max | agg_lse | no_norm (raw uncertainty mass) | plain_entropy (control) | shuffled_env (control).
Everything is resumable; finished variants (result.json) are skipped.
"""
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from monai.transforms import CastToTyped, Compose, RandCropByLabelClassesd, SpatialPadd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from tqdm.auto import tqdm

from .data import K3, load_case, make_train_loader
from .model import amp_ctx, load_weights, make_model, make_seg_loss
from .sensitivity import _new_state, evaluate_variant, train_shared_warmup
from .surge import binary_entropy, envelope, surface_voxels
from .train import validate

ABL = dict(lam=10.0, lam_plain=0.1, tau=50.0, geo_k=512, quant=0.95, warm=10, qn_ref=1e4)


def make_variants(abl=ABL):
    FULL = dict(radii_idx=(0, 1, 2), dist="euclid", env="area", beta=None, agg="mean", norm=True, loss="surge", env_shuffle=False,
                K=None, lam=abl["lam"], tau=abl["tau"], qn_ref=abl["qn_ref"])
    return {"full": dict(FULL), "single_scale": {**FULL, "radii_idx": (1,)}, "two_scales": {**FULL, "radii_idx": (0, 1)},
            "geodesic": {**FULL, "dist": "geo", "K": abl["geo_k"]}, "radius_env": {**FULL, "env": "radius"},
            "beta0": {**FULL, "beta": 0.0}, "beta1": {**FULL, "beta": 1.0}, "beta2": {**FULL, "beta": 2.0},
            "agg_max": {**FULL, "agg": "max"}, "agg_lse": {**FULL, "agg": "lse"}, "no_norm": {**FULL, "norm": False},
            "plain_entropy": {**FULL, "loss": "plain", "lam": abl["lam_plain"]}, "shuffled_env": {**FULL, "env_shuffle": True}}


# ------------------------------------------------------------------ estimator (covers every variant)
def surface_graph(surf, spacing):
    """26-connected graph over the predicted-surface voxels; edge weight = Euclidean voxel-centre distance in mm."""
    shape = tuple(surf.shape); n = int(surf.sum()); ids = torch.full(shape, -1, dtype=torch.int32, device=surf.device)
    ids[surf] = torch.arange(n, dtype=torch.int32, device=surf.device)
    rows, cols, w = [], [], []
    for off in [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) > (0, 0, 0)]:
        sa = tuple(slice(max(0, -o), s - max(0, o)) for o, s in zip(off, shape)); sb = tuple(slice(max(0, o), s - max(0, -o)) for o, s in zip(off, shape))
        a, b = ids[sa], ids[sb]; m = (a >= 0) & (b >= 0); k = int(m.sum())
        if k:
            rows.append(a[m]); cols.append(b[m]); w.append(torch.full((k,), spacing * float(np.linalg.norm(off)), device=surf.device))
    if not rows:
        return csr_matrix((n, n))
    r, c, wt = torch.cat(rows).cpu().numpy(), torch.cat(cols).cpu().numpy(), torch.cat(w).cpu().numpy()
    return csr_matrix((wt, (r, c)), shape=(n, n))


def geodesic_matrix(surf, sel, rmax, spacing, device):
    G = surface_graph(surf, spacing); src = sel.cpu().numpy(); out = np.full((len(src), len(src)), np.inf, dtype=np.float32)
    for i0 in range(0, len(src), 128):
        d = dijkstra(G, directed=False, indices=src[i0:i0 + 128], limit=rmax); out[i0:i0 + 128] = d[:, src]
    return torch.from_numpy(out).to(device)


def surge_terms_abl(p_c, pred_mask, cl, vc, K, cfg, device):
    """-> list over selected scales of (alpha, x=r/Rc, q). q = mass fraction (norm) or raw mass / qn_ref (no_norm). None if surface too small."""
    S, spacing = cfg["surge"], cfg["spacing"]; radii = [S["radii"][cl][i] for i in vc["radii_idx"]]
    with torch.no_grad():
        surf = surface_voxels(pred_mask); idx = surf.nonzero(); n = idx.shape[0]
        if n < S["min_pts"]:
            return None
        Rc = float(np.sqrt(n * spacing ** 2 / (4 * np.pi)))
        sel = torch.randperm(n, device=idx.device)[:K] if n > K else torch.arange(n, device=idx.device); pidx = idx[sel]; Kc = len(sel)
        if vc["dist"] == "euclid":
            pts = pidx.float() * spacing; Dm = torch.cdist(pts, pts)
        else:
            Dm = geodesic_matrix(surf, sel, max(radii), spacing, device)
        Ns = [(Dm <= r).float() for r in radii]; alphas = [N.sum(1) / Kc for N in Ns]; xs = [torch.full_like(a, r / Rc) for a, r in zip(alphas, radii)]
    U = binary_entropy(p_c); w = S["tube_w"]
    Ubar = F.avg_pool3d(U[None, None], 2 * w + 1, 1, w, count_include_pad=False)[0, 0]; u = Ubar[pidx[:, 0], pidx[:, 1], pidx[:, 2]]
    if vc["norm"]:
        tot = u.sum() + 1e-8; qs = [(N @ u) / tot for N in Ns]
    else:
        qs = [(N @ u) * (n / Kc) / vc["qn_ref"] for N in Ns]
    return list(zip(alphas, xs, qs))


def aggregate(v, vc):
    if vc["agg"] == "mean":
        return (v ** 2).mean()
    if vc["agg"] == "max":
        return v.max() ** 2
    return ((torch.logsumexp(vc["tau"] * v, 0) - float(np.log(len(v)))) / vc["tau"]) ** 2


def plain_entropy_loss(logits, S):
    probs = torch.softmax(logits.float(), 1); pred = probs.argmax(1); tot, cnt = logits.new_zeros(()).float(), 0; w = S["tube_w"]
    for b in range(logits.shape[0]):
        for c in (1, 2):
            surf = surface_voxels((pred[b] == c).detach())
            if int(surf.sum()) < S["min_pts"]:
                continue
            Ubar = F.avg_pool3d(binary_entropy(probs[b, c])[None, None], 2 * w + 1, 1, w, count_include_pad=False)[0, 0]
            tot = tot + Ubar[surf].mean(); cnt += 1
    return tot / max(cnt, 1)


def surge_loss_abl(logits, env, vc, cfg):
    S = cfg["surge"]
    if vc["loss"] == "plain":
        return plain_entropy_loss(logits, S)
    probs = torch.softmax(logits.float(), 1); pred = probs.argmax(1); B, total = logits.shape[0], logits.new_zeros(()).float(); K = vc["K"] or S["K"]
    for b in range(B):
        for c in (1, 2):
            if c not in env:
                continue
            terms = surge_terms_abl(probs[b, c], (pred[b] == c).detach(), c, vc, K, cfg, logits.device)
            if terms is None:
                continue
            C0, beta = env[c]; omega = 1.0 / len(terms)
            for alpha, x, q in terms:
                xv = alpha if vc["env"] == "area" else x
                if vc["env_shuffle"]:
                    xv = xv[torch.randperm(len(xv), device=xv.device)]
                total = total + omega * aggregate(torch.relu(q - envelope(xv, C0, beta)), vc)
    return total / B


# ------------------------------------------------------------------ envelopes from E1 (inference only), per variant estimator
def est_key(vc, S):
    return (tuple(vc["radii_idx"]), vc["dist"], vc["norm"], vc["K"] or S["K"])


def collect_pairs_abl(model, cfiles, vc, cache_dir, cfg, device, n_patches=4):
    P, S = cfg["patch"], cfg["surge"]; K = vc["K"] or S["K"]
    crop = Compose([CastToTyped(keys=K3, dtype=(torch.float32, torch.long)), SpatialPadd(keys=K3, spatial_size=(P, P, P)),
                    RandCropByLabelClassesd(keys=K3, label_key="label", spatial_size=(P, P, P), ratios=[1, 1, 2], num_classes=3, num_samples=n_patches)])
    crop.set_random_state(123); out = {1: ([], [], []), 2: ([], [], [])}; model.eval()
    for c in tqdm(cfiles, desc=f"pairs {est_key(vc, S)}", leave=False):
        for pch in crop(load_case(c, cache_dir)):
            with torch.no_grad(), amp_ctx(device):
                logits = model(pch["image"][None].to(device))
            probs = torch.softmax(logits.float(), 1)[0]; pred = probs.argmax(0)
            for cl in (1, 2):
                with torch.no_grad():
                    terms = surge_terms_abl(probs[cl], pred == cl, cl, vc, K, cfg, device)
                if terms is None:
                    continue
                for a, x, q in terms:
                    out[cl][0].append(a.cpu()); out[cl][1].append(x.cpu()); out[cl][2].append(q.cpu())
    return {cl: tuple(torch.cat(v).numpy() for v in vs) for cl, vs in out.items() if vs[0]}


def fit_env2(x, q, quantile, cap=True, nbins=10):
    lx = np.log(np.clip(x, 1e-8, None)); edges = np.linspace(lx.min(), lx.max() + 1e-9, nbins + 1); xs, ys = [], []
    for i in range(nbins):
        sel = (lx >= edges[i]) & (lx < edges[i + 1])
        if sel.sum() >= 20:
            xs.append(lx[sel].mean()); ys.append(np.log(np.quantile(q[sel], quantile) + 1e-8))
    if len(xs) < 3:
        return (1.0, 1.0)
    beta, logC = np.polyfit(xs, ys, 1); C0 = float(np.exp(logC))
    return (min(C0, 1.0) if cap else C0, float(np.clip(beta, 0.05, 3.0)))


def variant_env(vc, pairs, quant):
    env = {}
    for cl, (a, x, q) in pairs.items():
        use = a if vc["env"] == "area" else x
        if vc["beta"] is not None:
            env[cl] = (float(np.quantile(q / np.clip(use, 1e-8, None) ** vc["beta"], quant)), vc["beta"])
        else:
            env[cl] = fit_env2(use, q, quant, cap=vc["norm"])
    return env


def get_envs(V, names, cfg, files, cache_dir, abl_dir, e1_ckpt, device, abl):
    f = Path(abl_dir) / "envelopes.json"
    envs = {n: {int(c): tuple(p) for c, p in e.items()} for n, e in json.load(open(f)).items()} if f.exists() else {}
    need = [n for n in dict.fromkeys(list(names) + ["full"]) if V[n]["loss"] != "plain" and n not in envs]
    if need:
        if e1_ckpt is None or not Path(e1_ckpt).exists():
            raise FileNotFoundError(f"Need to fit envelopes for {need} from the baseline E1 model, but {e1_ckpt} does not exist.\n"
                                    f"Put E1's best.pt there, or copy your ablation/envelopes.json (Drive) to {f}.")
        m1 = make_model(device); load_weights(m1, e1_ckpt, device); m1.eval(); pairs = {}
        for n in need:
            key = est_key(V[n], cfg["surge"])
            if key not in pairs:
                pairs[key] = collect_pairs_abl(m1, files["train"][:30] + files["val"], V[n], cache_dir, cfg, device)
            envs[n] = variant_env(V[n], pairs[key], abl["quant"])
        del m1
        Path(abl_dir).mkdir(parents=True, exist_ok=True)
        json.dump({n: {str(c): list(p) for c, p in e.items()} for n, e in envs.items()}, open(f, "w"))
    for n in names:
        if n in envs:
            print(f"{n:14s}", {cl: tuple(round(x, 3) for x in p) for cl, p in envs[n].items()})
    return envs


# ------------------------------------------------------------------ training + evaluation of one variant
def run_epoch_abl(model, opt, scaler, loader, seg_loss, vc, env, cfg, device):
    model.train(); ls, lsg = [], []
    for batch in loader:
        x, y = batch["image"].to(device), batch["label"].to(device)
        with amp_ctx(device):
            logits = model(x)
        l_seg = seg_loss(logits.float(), y); l_s = surge_loss_abl(logits, env, vc, cfg); loss = l_seg + vc["lam"] * l_s
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); ls.append(float(loss)); lsg.append(float(l_s))
    return float(np.mean(ls)), float(np.mean(lsg))


def run_variant(name, V, cfg, files, train_data, cache_dir, abl_dir, envs, env_ref, seed, epochs, device, abl):
    vc = V[name]; d = Path(abl_dir) / name; d.mkdir(parents=True, exist_ok=True); res_f = d / "result.json"
    if res_f.exists():
        return json.load(open(res_f))
    env = envs.get(name, {}); model, opt, sched, scaler = _new_state(cfg, device, epochs); seg_loss = make_seg_loss()
    last, best_p = d / "last.pt", d / "best.pt"; best, log = -1.0, []
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False); start, best, log = ck["epoch"] + 1, ck["best"], ck["log"]; print(f"[{name}] resuming from epoch {start}")
    else:
        ck = torch.load(Path(abl_dir) / "warm" / f"warm_{abl['warm']}.pt", map_location=device, weights_only=False); start = ck["epoch"] + 1
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
    loader = make_train_loader(train_data, cfg, seed + start)
    for ep in range(start, epochs):
        t0 = time.time(); l, ls = run_epoch_abl(model, opt, scaler, loader, seg_loss, vc, env, cfg, device); sched.step()
        rec = dict(epoch=ep, loss=l, surge=ls, epoch_time=time.time() - t0)
        if (ep + 1) % cfg["val_interval"] == 0 or ep + 1 == epochs:
            vl, vt = validate(model, files["val"], cache_dir, cfg, device); rec.update(val_liver=vl, val_tumour=vt, val_mean=float(np.nanmean([vl, vt])))
            if rec["val_mean"] > best or not best_p.exists():
                best = rec["val_mean"] if rec["val_mean"] == rec["val_mean"] else best; torch.save(model.state_dict(), best_p)
        log.append(rec)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(), epoch=ep, best=best, log=log), last)
        print(f"[{name}] ep {ep + 1}/{epochs} loss {l:.4f} reg {ls:.5f} {rec['epoch_time']:.0f}s" + (f" | val {rec['val_mean']:.3f}" if "val_mean" in rec else ""))
    load_weights(model, best_p, device); model.eval()
    out = dict(variant=name, best_val=best, train_time_min=sum(r["epoch_time"] for r in log) / 60, **evaluate_variant(model, cfg, files, cache_dir, device, env_ref))
    json.dump(out, open(res_f, "w")); del model
    return out


def eval_full_from_e2(cfg, files, cache_dir, abl_dir, e2_ckpt, env_ref, device):
    d = Path(abl_dir) / "full"; d.mkdir(parents=True, exist_ok=True); res_f = d / "result.json"
    if res_f.exists():
        print("full: using cached", res_f); return json.load(open(res_f))
    if not Path(e2_ckpt).exists():
        raise FileNotFoundError(f"{e2_ckpt} missing - the full model is your E2 checkpoint (evaluated, not retrained)")
    model = make_model(device); load_weights(model, e2_ckpt, device); model.eval()
    out = dict(variant="full", source="E2 checkpoint (evaluated, not retrained)", **evaluate_variant(model, cfg, files, cache_dir, device, env_ref))
    json.dump(out, open(res_f, "w")); del model
    return out


# ------------------------------------------------------------------ table (CSV + LaTeX)
def build_tables(abl_dir, abl=ABL, radii=(15., 30., 60.)):
    abl_dir = Path(abl_dir); V = make_variants(abl)
    R = {n: json.load(open(abl_dir / n / "result.json")) for n in V if (abl_dir / n / "result.json").exists()}
    if "full" not in R:
        print("full-model result missing (ablations/full/result.json): run ablations-run first"); return {}
    L_ = {"full": "Full model (area envelope)", "single_scale": "Single scale ($r=%g$\\,mm)" % radii[1],
          "two_scales": "Two scales ($r=%g,%g$\\,mm)" % (radii[0], radii[1]), "geodesic": "Geodesic instead of Euclidean patches",
          "radius_env": "Radius envelope $C_0(r_s/R_c)^{\\gamma}$", "beta0": "Fixed exponent $\\beta=0$", "beta1": "Fixed exponent $\\beta=1$",
          "beta2": "Fixed exponent $\\beta=2$", "agg_max": "Hard max over patches (instead of mean)",
          "agg_lse": "Log-sum-exp smooth max over patches ($\\tau=%g$)" % abl["tau"], "no_norm": "No uncertainty-mass normalisation",
          "plain_entropy": "Control: plain boundary-entropy penalty", "shuffled_env": "Control: shuffled envelope"}
    out = {}
    pd.set_option("display.width", 220)
    for cls in ("liver", "tumour"):
        F_ = R["full"]; rows = []
        for n in V:
            if n not in R:
                continue
            r = R[n]
            rows.append(dict(variant=n, label=L_[n], dDice=r["dice_" + cls] - F_["dice_" + cls], dHD95=r["hd95_" + cls] - F_["hd95_" + cls],
                             dECE=r["ece_" + cls] - F_["ece_" + cls], viol_pct=100 * r.get("viol_rate_%s_area" % cls, np.nan),
                             dice=r["dice_" + cls], hd95=r["hd95_" + cls], ece=r["ece_" + cls]))
        t = pd.DataFrame(rows); t.to_csv(abl_dir / ("ablations_%s.csv" % cls), index=False); out[cls] = t
        print("\n===== %s =====" % cls); print(t.round(4).to_string(index=False))
        sgn = lambda x, p: "0" if abs(x) < 10 ** (-p) / 2 else ("%+.*f" % (p, x))
        cap = ("Ablation of the \\textsc{surge} regulariser (MSD Liver CT, " + cls + " class, in-domain). $\\Delta$ is relative to the full model (area envelope, "
               "three scales, Euclidean patches, fitted exponent, mean-of-hinge aggregation). Viol.\\ rate (\\%) is measured under the common reference "
               "envelope. The last two rows are controls. Single seed and split.")
        L = ["\\begin{table}[t]", "\\centering", "\\caption{" + cap + "}", "\\label{tab:ablation_" + cls + "}", "\\begin{tabular}{l c c c c}", "\\toprule",
             "Variant & $\\Delta$Dice \\up & $\\Delta$HD95 \\dn & $\\Delta$ECE \\dn & Viol.\\ rate (\\%) \\dn \\\\", "\\midrule"]
        for _, r in t.iterrows():
            if r["variant"] == "plain_entropy":
                L.append("\\midrule")
            full = r["variant"] == "full"
            L.append("%s & %s & %s & %s & %.1f \\\\" % (r["label"], "0" if full else sgn(r["dDice"], 3), "0" if full else sgn(r["dHD95"], 2),
                                                        "0" if full else sgn(r["dECE"], 3), r["viol_pct"]))
        L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]; (abl_dir / ("ablations_%s.tex" % cls)).write_text("\n".join(L))
    print("\nWrote ablations_{liver,tumour}.csv/.tex to", abl_dir)
    return out


def run_ablations(cfg, files, cache_dir, abl_dir, device, e1_ckpt, e2_ckpt, variants=None, seed=0, epochs=None, abl=ABL):
    cfg = copy.deepcopy(cfg); epochs = epochs or cfg["epochs"]; cfg["epochs"] = epochs
    V = make_variants(abl); names = list(variants) if variants else [n for n in V if n != "full"]
    assert abl["warm"] < epochs, "warm-up must be shorter than epochs"
    abl_dir = Path(abl_dir); abl_dir.mkdir(parents=True, exist_ok=True)
    print(len(names), "variants to train:", names, "| full = E2 checkpoint (evaluation only)")
    train_data = [load_case(c, cache_dir) for c in files["train"]]
    train_shared_warmup(cfg, train_data, abl_dir, [abl["warm"]], seed, epochs, device)
    envs = get_envs(V, names, cfg, files, cache_dir, abl_dir, e1_ckpt, device, abl); env_ref = envs.get("full", {})
    for n in names:
        r = run_variant(n, V, cfg, files, train_data, cache_dir, abl_dir, envs, env_ref, seed, epochs, device, abl)
        print("==>", n, {k: round(x, 4) for k, x in r.items() if isinstance(x, float)})
    eval_full_from_e2(cfg, files, cache_dir, abl_dir, e2_ckpt, env_ref, device)
    return build_tables(abl_dir, abl, cfg["surge"]["radii"][1])


# ------------------------------------------------------------------ smoke test
def run_ablations_smoke(workdir=None, keep=False):
    import shutil
    import tempfile
    from .config import Paths, get_cfg
    from .data import prepare_msd
    from .smoke import build_synthetic_data
    from .train import train_e2
    work = Path(workdir or tempfile.mkdtemp(prefix="surge3d_abl_smoke_")); paths = Paths(work).make()
    cfg = get_cfg(patch=32, num_samples=2, epochs=2, val_interval=1, num_workers=0,
                  surge=dict(warmup_epochs=1, K=256, K_eval=256, min_pts=16, radii={1: [10., 20., 40.], 2: [5., 10., 20.]}))
    print("[1/4] synthetic data + a 2-epoch model that stands in for both E1 and E2")
    build_synthetic_data(paths.data); split, files, cdir = prepare_msd(cfg, paths, (4, 1, 1))
    train_e2(0, {1: (1e-3, 1.0), 2: (1e-3, 1.0)}, cfg, files, cdir, paths.ckpt_dir(0), "cpu"); ck = paths.ckpt_dir(0) / "best.pt"
    print("[2/4] geodesic patches + all aggregation / envelope variants on tiny surfaces")
    abl = dict(ABL, warm=1, geo_k=64); out_dir = work / "ablations"
    tabs = run_ablations(cfg, files, cdir, out_dir, "cpu", ck, ck, None, 0, 3, abl)
    print("[3/4] checking outputs")
    V = make_variants(abl)
    for n in V:
        assert (out_dir / n / "result.json").exists(), n
    assert len(tabs["liver"]) == 13 and (out_dir / "ablations_liver.tex").exists() and (out_dir / "envelopes.json").exists()
    print("[4/4] unit checks: geodesic >= Euclidean on a toy surface")
    surf = torch.zeros(8, 8, 8, dtype=torch.bool); surf[2:6, 2:6, 2] = True; sel = torch.arange(int(surf.sum()))
    g = geodesic_matrix(surf, sel, 100.0, 1.0, "cpu"); pts = surf.nonzero().float(); e = torch.cdist(pts, pts)
    assert bool((g + 1e-4 >= e).all())
    if not keep and workdir is None:
        shutil.rmtree(work, ignore_errors=True)
    print("\nABLATIONS SMOKE TEST PASSED")
    return True
