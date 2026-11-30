import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import load_case, make_train_loader
from .envelope import collect_pairs, fit_envelope
from .metrics import eval_case
from .model import amp_ctx, is_cuda, load_weights, make_model, make_seg_loss
from .surge import surge_loss
from .train import validate

DEFAULT = dict(lam=10.0, tube=2, K=1024, q=0.95, warm=10)
GROUP_VALUES = {"lambda": ("lam", [1.0, 3.0, 10.0, 30.0]), "tube": ("tube", [1, 2, 4]), "K": ("K", [512, 1024, 2048]),
                "quantile": ("q", [0.90, 0.95, 0.99]), "warmup": ("warm", [10, 25, 40])}
NAMES = {"lambda": r"$\lambda_{\textsc{surge}}$", "tube": "Tube half-width (voxels)", "K": "Surface samples $K$",
         "quantile": "Envelope quantile", "warmup": "Warm-up epochs"}
KEEP = ["dice_liver", "dice_tumour", "hd95_liver", "hd95_tumour", "ece_liver", "ece_tumour",
        "viol_rate_liver_area", "viol_rate_tumour_area"]


def vname(v):
    return f"lam{v['lam']:g}_tube{v['tube']}_K{v['K']}_q{v['q']:g}_w{v['warm']}"


def make_variants(groups, default=DEFAULT, group_values=GROUP_VALUES):
    out = {}
    for g in groups:
        key, vals = group_values[g]
        for val in vals:
            v = dict(default); v[key] = val; out[vname(v)] = v
    return out


def _seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _new_state(cfg, device, epochs):
    model = make_model(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-5)
    return model, opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs), torch.amp.GradScaler("cuda", enabled=is_cuda(device))


def _run_epoch(model, opt, scaler, loader, seg_loss, cfg, device, env=None, lam=0.0):
    model.train(); ls, lsg = [], []
    for batch in loader:
        x, y = batch["image"].to(device), batch["label"].to(device)
        with amp_ctx(device):
            logits = model(x)
        l_seg = seg_loss(logits.float(), y); loss = l_seg
        if env is not None:
            l_s = surge_loss(logits, env, cfg["surge"], cfg["spacing"], "area"); loss = loss + lam * l_s; lsg.append(float(l_s))
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); ls.append(float(loss))
    return float(np.mean(ls)), (float(np.mean(lsg)) if lsg else 0.0)


def train_shared_warmup(cfg, train_data, sens_dir, warms, seed, epochs, device):
    wd = Path(sens_dir) / "warm"; wd.mkdir(parents=True, exist_ok=True)
    ckpts = {w: wd / f"warm_{w}.pt" for w in warms}
    if all(p.exists() for p in ckpts.values()):
        print("shared warm-up already done:", [p.name for p in ckpts.values()]); return
    _seed(seed); model, opt, sched, scaler = _new_state(cfg, device, epochs); seg_loss = make_seg_loss()
    start, last = 0, wd / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"]); start = ck["epoch"] + 1
        print("resuming shared warm-up from epoch", start)
    loader = make_train_loader(train_data, cfg, seed + start)
    for ep in range(start, max(warms)):
        t0 = time.time(); l, _ = _run_epoch(model, opt, scaler, loader, seg_loss, cfg, device); sched.step()
        state = dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(), epoch=ep)
        torch.save(state, last)
        if ep + 1 in ckpts and not ckpts[ep + 1].exists():
            torch.save(state, ckpts[ep + 1])
        print(f"[shared warm-up] ep {ep + 1}/{max(warms)} loss {l:.4f} {time.time() - t0:.0f}s")


def get_envelopes(cfg, variants, default, files, cache_dir, sens_dir, e1_ckpt, device):
    """{(tube, K, q): {class: (C0, beta3)}} for every variant (+ default); fits missing ones from E1."""
    env_file = Path(sens_dir) / "envelopes.json"
    keyf = lambda v: (v["tube"], v["K"], v["q"])
    need = {keyf(v) for v in list(variants.values()) + [default]}
    envs = {}
    if env_file.exists():
        for k, e in json.load(open(env_file)).items():
            t, K, q = k.split("|"); envs[(int(t), int(K), float(q))] = {int(c): tuple(p) for c, p in e.items()}
    missing = need - set(envs)
    if missing:
        if e1_ckpt is None or not Path(e1_ckpt).exists():
            raise FileNotFoundError(f"Need to fit {len(missing)} envelope(s) from the baseline E1 model, but {e1_ckpt} does not exist.\n"
                                    f"Put E1's best.pt there, or copy your sensitivity/envelopes.json (from Drive) into {sens_dir}.")
        m1 = make_model(device); load_weights(m1, e1_ckpt, device); m1.eval()
        pairs = {}
        for tube, K in sorted({(t, K) for t, K, _ in missing}):
            c2 = copy.deepcopy(cfg); c2["surge"].update(tube_w=tube, K=K)
            pairs[(tube, K)] = collect_pairs(m1, files["train"][:30] + files["val"], cache_dir, c2, device, "area")
        for t, K, q in sorted(missing):
            envs[(t, K, q)] = {cl: fit_envelope(a, qq, q) for cl, (a, qq) in pairs[(t, K)].items()}
        del m1
        Path(sens_dir).mkdir(parents=True, exist_ok=True)
        json.dump({"|".join(map(str, k)): {str(c): list(p) for c, p in e.items()} for k, e in envs.items()}, open(env_file, "w"))
    for k in sorted(need):
        print("tube/K/q", k, "->", {cl: tuple(round(x, 3) for x in p) for cl, p in envs[k].items()})
    return envs


def evaluate_variant(model, cfg, files, cache_dir, device, env_ref):
    rows = [eval_case(model, load_case(c, cache_dir), cfg, device, env_ref, "msd") for c in files["test"]]
    df = pd.DataFrame(rows).rename(columns={"viol_rate_liver": "viol_rate_liver_area", "viol_rate_tumour": "viol_rate_tumour_area"})
    return {k: float(np.nanmean(df[k])) for k in KEEP if k in df.columns}


def run_variant(v, cfg, files, train_data, cache_dir, sens_dir, envs, env_ref, seed, epochs, device):
    name = vname(v); d = Path(sens_dir) / name; d.mkdir(parents=True, exist_ok=True); res_f = d / "result.json"
    if res_f.exists():
        return json.load(open(res_f))
    vcfg = copy.deepcopy(cfg); vcfg["surge"].update(tube_w=v["tube"], K=v["K"])
    env = envs[(v["tube"], v["K"], v["q"])]
    model, opt, sched, scaler = _new_state(vcfg, device, epochs); seg_loss = make_seg_loss()
    last, best_p = d / "last.pt", d / "best.pt"; best, log = -1.0, []
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False); start, best, log = ck["epoch"] + 1, ck["best"], ck["log"]
        print(f"[{name}] resuming from epoch {start}")
    else:
        ck = torch.load(Path(sens_dir) / "warm" / f"warm_{v['warm']}.pt", map_location=device, weights_only=False); start = ck["epoch"] + 1
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
    loader = make_train_loader(train_data, vcfg, seed + start)
    for ep in range(start, epochs):
        t0 = time.time(); l, ls = _run_epoch(model, opt, scaler, loader, seg_loss, vcfg, device, env=env, lam=v["lam"]); sched.step()
        rec = dict(epoch=ep, loss=l, surge=ls, epoch_time=time.time() - t0)
        if (ep + 1) % cfg["val_interval"] == 0 or ep + 1 == epochs:
            vl, vt = validate(model, files["val"], cache_dir, vcfg, device)
            rec.update(val_liver=vl, val_tumour=vt, val_mean=float(np.nanmean([vl, vt])))
            if rec["val_mean"] > best or not best_p.exists():
                best = rec["val_mean"] if rec["val_mean"] == rec["val_mean"] else best; torch.save(model.state_dict(), best_p)
        log.append(rec)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                        epoch=ep, best=best, log=log), last)
        print(f"[{name}] ep {ep + 1}/{epochs} loss {l:.4f} surge {ls:.5f} {rec['epoch_time']:.0f}s" +
              (f" | val {rec['val_mean']:.3f}" if "val_mean" in rec else ""))
    load_weights(model, best_p, device); model.eval()
    out = dict(variant=v, best_val=best, train_time_min=sum(r["epoch_time"] for r in log) / 60,
               **evaluate_variant(model, cfg, files, cache_dir, device, env_ref))   # cfg = default tube/K = common estimator
    json.dump(out, open(res_f, "w")); del model
    return out


def build_table(sens_dir, groups, default=DEFAULT, group_values=GROUP_VALUES):
    rows = []
    for g in groups:
        key, vals = group_values[g]
        for val in vals:
            v = dict(default); v[key] = val; f = Path(sens_dir) / vname(v) / "result.json"
            if f.exists():
                r = json.load(open(f))
                rows.append(dict(group=g, value=val, is_default=(v == default), **{k: x for k, x in r.items() if isinstance(x, float)}))
    return pd.DataFrame(rows)


def make_latex(tbl, groups, cls="liver"):
    cap = (f"Sensitivity to \\textsc{{surge}} hyperparameters (MSD Liver CT, {cls} class, one parameter varied at a time; default in bold). "
           "Viol.\\ rate (\\%) is measured under the common reference envelope for all variants. Single seed and split.")
    L = [r"\begin{table}[t]", r"\centering", "\\caption{" + cap + "}",
         "\\label{tab:hyper" + ("" if cls == "liver" else "_" + cls) + "}", r"\begin{tabular}{l l c c c c}", r"\toprule",
         r"Parameter & Value & Dice \up & HD95 \dn & ECE \dn & Viol.\ rate \dn \\", r"\midrule"]
    for g in [g for g in groups if (tbl.group == g).any()]:
        sub = tbl[tbl.group == g]
        for i, (_, r) in enumerate(sub.iterrows()):
            vk = f"viol_rate_{cls}_area"
            cells = [f"{r['dice_' + cls]:.3f}", f"{r['hd95_' + cls]:.2f}", f"{r['ece_' + cls]:.3f}",
                     f"{100 * r[vk]:.1f}" if vk in r.index and pd.notna(r[vk]) else "--"]
            val = f"{r['value']:g}"
            if r["is_default"]:
                cells = ["\\textbf{" + c + "}" for c in cells]; val = "\\textbf{" + val + "}"
            first = "\\multirow{" + str(len(sub)) + "}{*}{" + NAMES[g] + "}" if i == 0 else ""
            L.append(f"{first} & {val} & " + " & ".join(cells) + r" \\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"; L += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


def write_tables(sens_dir, groups, default=DEFAULT, group_values=GROUP_VALUES):
    sens_dir = Path(sens_dir); tbl = build_table(sens_dir, groups, default, group_values)
    if tbl.empty:
        print(f"No result.json files found under {sens_dir}."); return tbl
    tbl.to_csv(sens_dir / "table9_hyperparameter_sensitivity.csv", index=False)
    pd.set_option("display.width", 220); print(tbl.round(4).to_string(index=False))
    for cls in ("liver", "tumour"):
        if f"dice_{cls}" in tbl.columns:
            tex = make_latex(tbl, groups, cls); (sens_dir / f"table9_{cls}.tex").write_text(tex)
    print(f"\nWrote table9_hyperparameter_sensitivity.csv, table9_liver.tex, table9_tumour.tex to {sens_dir}")
    return tbl


def run_sensitivity(cfg, files, cache_dir, sens_dir, device, e1_ckpt, groups, seed=0, epochs=None,
                    default=DEFAULT, group_values=GROUP_VALUES):
    cfg = copy.deepcopy(cfg); epochs = epochs or cfg["epochs"]; cfg["epochs"] = epochs
    cfg["surge"].update(tube_w=default["tube"], K=default["K"])       # reference estimator for evaluation
    variants = make_variants(groups, default, group_values)
    warms = sorted({v["warm"] for v in variants.values()} | {default["warm"]})
    assert max(warms) < epochs, f"longest warm-up ({max(warms)}) must be < epochs ({epochs})"
    print(len(variants), "variants:", list(variants), "| warm-up checkpoints at epochs", warms)
    Path(sens_dir).mkdir(parents=True, exist_ok=True)
    train_data = [load_case(c, cache_dir) for c in files["train"]]
    train_shared_warmup(cfg, train_data, sens_dir, warms, seed, epochs, device)
    envs = get_envelopes(cfg, variants, default, files, cache_dir, sens_dir, e1_ckpt, device)
    env_ref = envs[(default["tube"], default["K"], default["q"])]
    results = {}
    for name, v in variants.items():
        results[name] = run_variant(v, cfg, files, train_data, cache_dir, sens_dir, envs, env_ref, seed, epochs, device)
        print("==>", name, {k: round(x, 4) for k, x in results[name].items() if isinstance(x, float)})
    return write_tables(sens_dir, groups, default, group_values)