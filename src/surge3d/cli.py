"""python -m surge3d.cli <command>   (see README)"""
import argparse
import json
from pathlib import Path

from .config import Paths, get_cfg, resolve_device


def main(argv=None):
    ap = argparse.ArgumentParser(prog="surge3d", description="3D-SURGE (E2): train on MSD Task03 Liver, test on AMOS CT/MRI")
    ap.add_argument("--root", default=None, help="repo/data root (default: repo root or $SURGE_ROOT)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("smoke", help="CPU smoke test on tiny synthetic data (+ validates your checkpoint if present)")
    sub.add_parser("download-msd", help="download MSD Task03 Liver (~28 GB tar, ~60 GB free disk needed)")
    a = sub.add_parser("download-amos", help="download labelled AMOS22 cases (subset via HTTP range, or --full 24 GB)")
    a.add_argument("--n-ct", type=int, default=5); a.add_argument("--n-mri", type=int, default=5)
    a.add_argument("--full", action="store_true")
    sub.add_parser("prepare", help="split (105/13/13) + preprocess/cache MSD train/val/test")

    t = sub.add_parser("train", help="train E2 (CE + Dice + 3D-SURGE) on the 105 training volumes; resumable")
    t.add_argument("--seed", type=int, default=0); t.add_argument("--epochs", type=int)
    t.add_argument("--num-workers", type=int); t.add_argument("--device", default="auto")
    t.add_argument("--env", help="envelope JSON (default envelope/env_s{seed}.json)")

    e = sub.add_parser("eval", help="evaluate E2 on AMOS CT / AMOS MRI (and optionally msd_test)")
    e.add_argument("--sets", nargs="+", default=["amos_ct", "amos_mri"], choices=["amos_ct", "amos_mri", "msd_test"])
    e.add_argument("--seed", type=int, default=0); e.add_argument("--ckpt"); e.add_argument("--env")
    e.add_argument("--amos-dir"); e.add_argument("--max-cases", type=int); e.add_argument("--device", default="auto")
    e.add_argument("--qualitative", action="store_true"); e.add_argument("--out-dir")
    args = ap.parse_args(argv)
    paths = Paths(args.root).make()

    if args.cmd == "smoke":
        from .smoke import run_smoke
        return run_smoke()
    if args.cmd == "download-msd":
        from .data import download_msd
        return download_msd(paths.data)
    if args.cmd == "download-amos":
        from . import amos_download as ad
        return ad.download_full(paths.data) if args.full else ad.download_subset(paths.data, args.n_ct, args.n_mri)
    if args.cmd == "prepare":
        from .data import prepare_msd
        split, files, _ = prepare_msd(get_cfg(), paths)
        return print({k: len(v) for k, v in files.items()})

    device = resolve_device(args.device)
    env_path = Path(args.env) if args.env else paths.env_file(args.seed)
    if args.cmd == "train":
        from .data import prepare_msd
        from .train import load_env, train_e2
        if not env_path.exists():
            raise SystemExit(f"{env_path} not found. E2 needs the frozen envelope (C0, beta3) that the notebook fitted from "
                             f"E1 (Drive: 3D_SURGE/envelope/env_s{args.seed}.json). Copy it there and re-run.")
        cfg = get_cfg(epochs=args.epochs, num_workers=args.num_workers)
        split, files, cdir = prepare_msd(cfg, paths)
        print({k: len(v) for k, v in files.items()}, "| device:", device)
        return train_e2(args.seed, load_env(env_path), cfg, files, cdir, paths.ckpt_dir(args.seed), device)
    if args.cmd == "eval":
        from .evaluate import run_eval
        from .train import load_env
        cfg = get_cfg()
        ckpt = Path(args.ckpt) if args.ckpt else paths.ckpt_dir(args.seed) / "best.pt"
        if not ckpt.exists():
            raise SystemExit(f"checkpoint {ckpt} not found (put your trained best.pt there or pass --ckpt)")
        env = load_env(env_path) if env_path.exists() else None
        if env is None:
            print(f"note: {env_path} not found -> envelope-violation metrics are skipped")
        print("device:", device)
        return run_eval(cfg, paths, args.sets, ckpt, device, env, args.max_cases, args.out_dir, args.amos_dir, args.qualitative)


if __name__ == "__main__":
    main()
