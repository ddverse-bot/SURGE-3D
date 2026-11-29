"""E2 training: 3D U-Net with CE + Dice + lambda * 3D-SURGE (frozen envelope). Resumable."""
import json
import time

import numpy as np
import torch

from .data import load_case, make_train_loader
from .metrics import dice_t
from .model import amp_ctx, infer_probs, is_cuda, make_model, make_seg_loss
from .surge import surge_loss


def load_env(path):
    """{class_id: (C0, beta3)} from env_s{seed}.json (keys are stored as strings)."""
    return {int(k): tuple(v) for k, v in json.load(open(path)).items()}


@torch.no_grad()
def validate(model, vfiles, cache_dir, cfg, device):
    model.eval(); dl, dt = [], []
    for c in vfiles:
        d = load_case(c, cache_dir)
        probs = infer_probs(model, d["image"].float()[None].to(device), cfg["patch"], device)
        pred, gt = probs.argmax(0), d["label"][0].to(device).long()
        dl.append(dice_t(pred == 1, gt == 1)); dt.append(dice_t(pred == 2, gt == 2))
    return float(np.nanmean(dl)), float(np.nanmean(dt))


def train_e2(seed, env, cfg, files, cache_dir, ckpt_dir, device):
    S = cfg["surge"]; sp = cfg["spacing"]
    torch.manual_seed(seed); np.random.seed(seed)
    if is_cuda(device):
        torch.cuda.manual_seed_all(seed); torch.backends.cudnn.benchmark = True
    else:
        print("WARNING: training on CPU is only meant for smoke tests (full training needs a GPU).")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last, best_p = ckpt_dir / "last.pt", ckpt_dir / "best.pt"
    model = make_model(device); seg_loss = make_seg_loss()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=is_cuda(device))
    start, best, log = 0, -1.0, []
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, log = ck["epoch"] + 1, ck["best"], ck["log"]
        print(f"[E2_s{seed}] resuming from epoch {start}")
    json.dump(dict(cfg=cfg, seed=seed), open(ckpt_dir / "config.json", "w"), default=str, indent=1)
    train_data = [load_case(c, cache_dir) for c in files["train"]]
    loader = make_train_loader(train_data, cfg, seed + start)
    for ep in range(start, cfg["epochs"]):
        model.train(); t0 = time.time()
        if is_cuda(device):
            torch.cuda.reset_peak_memory_stats()
        ls, lseg, lsg = [], [], []
        surge_on = ep >= S["warmup_epochs"]
        for batch in loader:
            x, y = batch["image"].to(device), batch["label"].to(device)
            with amp_ctx(device):
                logits = model(x)
            l_seg = seg_loss(logits.float(), y); loss = l_seg
            if surge_on:
                l_s = surge_loss(logits, env, S, sp); loss = loss + S["lam"] * l_s; lsg.append(float(l_s))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            ls.append(float(loss)); lseg.append(float(l_seg))
        sched.step()
        rec = dict(epoch=ep, loss=float(np.mean(ls)), seg=float(np.mean(lseg)),
                   surge=float(np.mean(lsg)) if lsg else 0.0, epoch_time=time.time() - t0,
                   peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9 if is_cuda(device) else 0.0)
        if (ep + 1) % cfg["val_interval"] == 0 or ep + 1 == cfg["epochs"]:
            vl, vt = validate(model, files["val"], cache_dir, cfg, device)
            rec.update(val_liver=vl, val_tumour=vt, val_mean=float(np.nanmean([vl, vt])))
            if rec["val_mean"] > best or not best_p.exists():   # also covers all-NaN val on tiny smoke data
                best = rec["val_mean"] if rec["val_mean"] == rec["val_mean"] else best
                torch.save(model.state_dict(), best_p)
        log.append(rec)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        epoch=ep, best=best, log=log), last)
        print(f"[E2_s{seed}] ep {ep + 1}/{cfg['epochs']} loss {rec['loss']:.4f} seg {rec['seg']:.4f} "
              f"surge {rec['surge']:.5f} {rec['epoch_time']:.0f}s" +
              (f" | val liver {rec['val_liver']:.3f} tumour {rec['val_tumour']:.3f}" if "val_mean" in rec else ""))
    json.dump(log, open(ckpt_dir / "log.json", "w"), default=float)
    return log
