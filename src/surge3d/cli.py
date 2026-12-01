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
    sub.add_parser("ablations-smoke", help="CPU smoke test of the SURGE ablations pipeline on synthetic data")
    AB = ["single_scale", "two_scales", "geodesic", "radius_env", "beta0", "beta1", "beta2", "agg_max", "agg_lse", "no_norm", "plain_entropy", "shuffled_env"]
    ar = sub.add_parser("ablations-run", help="SURGE ablations: train variants from a shared warm-up (GPU-hours, resumable), evaluate, build tables")
    ar.add_argument("--variants", nargs="+", choices=AB); ar.add_argument("--epochs", type=int, default=100); ar.add_argument("--seed", type=int, default=0)
    ar.add_argument("--e1-ckpt", help="baseline E1 best.pt (default checkpoints/E1_s0/best.pt); only needed to fit missing envelopes")
    ar.add_argument("--e2-ckpt", help="full model = your E2 (default checkpoints/E2_s0/best.pt)"); ar.add_argument("--geo-k", type=int, default=512)
    ar.add_argument("--device", default="auto"); ar.add_argument("--num-workers", type=int)
    sub.add_parser("ablations-table", help="rebuild ablations CSV + LaTeX from existing ablations/*/result.json (no data/GPU needed)")
    sub.add_parser("baselines-smoke", help="CPU smoke test of the in-domain baselines pipeline on synthetic data")
    M7 = ["ce_dice", "focal", "ls", "svls", "mbls", "nacl", "boundary"]
    for nm, hlp in (("baselines-run", "Baselines: train the 7 loss variants (same U-Net/split/budget) + compile the table; resumable, GPU-hours"),
                    ("baselines-table", "Baselines: rebuild CSV + LaTeX from existing baselines/*/result.json (no data/GPU needed)"),
                    ("baselines-qualitative", "Baselines: qualitative figure per method (all test cases: image, GT, prediction, entropy)")):
        q = sub.add_parser(nm, help=hlp)
        q.add_argument("--protocol", default="same_split", choices=["same_split", "cv5"])
        q.add_argument("--methods", nargs="+", default=M7, choices=M7); q.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
        q.add_argument("--folds", nargs="+"); q.add_argument("--device", default="auto")
        if nm == "baselines-run":
            q.add_argument("--epochs", type=int, default=50); q.add_argument("--iters", type=int, default=55)
            q.add_argument("--val-every", type=int, default=20); q.add_argument("--val-n", type=int, default=8); q.add_argument("--num-workers", type=int)
    sub.add_parser("pet-smoke", help="CPU smoke test of the FDG-PET (ENHANCE.PET) pipeline on synthetic PET/CT")
    pp = sub.add_parser("pet-prepare", help="PET: download studies from the public bucket (needs PET_BUCKET), resample, crop, cache")
    pp.add_argument("--n", type=int, default=30, help="number of studies (random subset, seed 0); 0 = all")
    pp.add_argument("--margin-mm", type=float, default=80); pp.add_argument("--no-crop", action="store_true")
    pe = sub.add_parser("pet-eval", help="PET: test the trained E2 on the cached studies (CT arm + PET arm); no training")
    pe.add_argument("--seed", type=int, default=0); pe.add_argument("--ckpt"); pe.add_argument("--env"); pe.add_argument("--device", default="auto")
    pe.add_argument("--arms", nargs="+", default=["ct", "pet"], choices=["ct", "pet"]); pe.add_argument("--max-cases", type=int)
    pe.add_argument("--export-regions", action="store_true", help="save liver-region PET NIfTIs")
    sub.add_parser("oct-smoke", help="CPU smoke test of the OCT AMD/DME pipeline on tiny synthetic TIFFs")
    sub.add_parser("oct-download", help="download the OCT archive (needs OCT_URL, or OCT_ARTICLE_ID + OCT_FILE_ID)")
    o = sub.add_parser("oct-prepare", help="OCT: index volumes, preprocess to cache, create patient-level 70:15:15 splits")
    o.add_argument("--diseases", nargs="+", default=["AMD", "DME"], choices=["AMD", "DME"])
    ot = sub.add_parser("oct-train", help="OCT: train E2 (CE+Dice+3D-SURGE) per disease; resumable")
    oe = sub.add_parser("oct-eval", help="OCT: select lambda on validation, evaluate on the internal test set (+ --cross)")
    for q in (ot, oe):
        q.add_argument("--diseases", nargs="+", default=["AMD", "DME"], choices=["AMD", "DME"])
        q.add_argument("--lams", nargs="+", type=float, default=[10.0]); q.add_argument("--seed", type=int, default=0)
        q.add_argument("--device", default="auto"); q.add_argument("--vox", nargs=3, type=float); q.add_argument("--unit")
    ot.add_argument("--epochs", type=int); ot.add_argument("--num-workers", type=int)
    oe.add_argument("--qualitative", action="store_true"); oe.add_argument("--cross", action="store_true")

    from .sensitivity import GROUP_VALUES
    n = sub.add_parser("sensitivity", help="Table 9: SURGE hyperparameter sensitivity (12 trainings, GPU-hours; resumable)")
    n.add_argument("--groups", nargs="+", default=list(GROUP_VALUES), choices=list(GROUP_VALUES))
    n.add_argument("--epochs", type=int, default=100); n.add_argument("--seed", type=int, default=0)
    n.add_argument("--e1-ckpt", help="baseline E1 best.pt (default checkpoints/E1_s0/best.pt); only needed to fit missing envelopes")
    n.add_argument("--device", default="auto"); n.add_argument("--num-workers", type=int)
    n.add_argument("--table-only", action="store_true", help="only rebuild the CSV/LaTeX from existing sensitivity/*/result.json")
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

    if args.cmd == "ablations-smoke":
        from .ablations import run_ablations_smoke
        return run_ablations_smoke()
    if args.cmd == "ablations-table":
        from .ablations import build_tables
        return build_tables(paths.root / "ablations")
    if args.cmd == "ablations-run":
        from .ablations import ABL, run_ablations
        from .data import prepare_msd
        device = resolve_device(args.device); cfg = get_cfg(epochs=args.epochs, num_workers=args.num_workers)
        split, files, cdir = prepare_msd(cfg, paths)
        e1 = Path(args.e1_ckpt) if args.e1_ckpt else paths.ckpt / f"E1_s{args.seed}" / "best.pt"
        e2 = Path(args.e2_ckpt) if args.e2_ckpt else paths.ckpt_dir(args.seed) / "best.pt"
        print({k: len(v) for k, v in files.items()}, "| device:", device)
        return run_ablations(cfg, files, cdir, paths.root / "ablations", device, e1, e2, args.variants, args.seed, args.epochs, dict(ABL, geo_k=args.geo_k))
    if args.cmd == "baselines-smoke":
        from .baselines import run_baselines_smoke
        return run_baselines_smoke()
    if args.cmd in ("baselines-run", "baselines-table", "baselines-qualitative"):
        from . import baselines as T1
        out = paths.root / "baselines"; out.mkdir(exist_ok=True)
        if args.cmd == "baselines-table":
            return T1.build_table(out, args.methods, T1.fold_names(args.protocol, args.folds), args.seeds, args.protocol)
        device = resolve_device(args.device); cfg = get_cfg(num_workers=getattr(args, "num_workers", None))
        ctx = T1.build_ctx(cfg, paths, out, args.protocol, args.folds, getattr(args, "epochs", 50), getattr(args, "iters", 55),
                           getattr(args, "val_every", 20), getattr(args, "val_n", 8), device)
        if args.cmd == "baselines-run":
            T1.run_all(ctx, args.methods, args.seeds)
            return T1.build_table(out, args.methods, list(ctx.folds), args.seeds, args.protocol)
        for m in args.methods:
            T1.qualitative(m, ctx, seed=args.seeds[0])
        return
    if args.cmd == "pet-smoke":
        from .pet_smoke import run_pet_smoke
        return run_pet_smoke()
    if args.cmd in ("pet-prepare", "pet-eval"):
        from .pet_data import PET_CFG, pet_paths, prepare_pet
        P = pet_paths(paths)
        if args.cmd == "pet-prepare":
            pc = dict(PET_CFG, n=args.n, roi_margin_mm=args.margin_mm, crop_to_liver_roi=not args.no_crop)
            return prepare_pet(get_cfg(), P, pc)
        from .pet_eval import run_pet_eval
        from .train import load_env
        ckpt = Path(args.ckpt) if args.ckpt else paths.ckpt_dir(args.seed) / "best.pt"
        if not ckpt.exists():
            raise SystemExit(f"checkpoint {ckpt} not found (put your trained E2 best.pt there or pass --ckpt)")
        env_path = Path(args.env) if args.env else paths.env_file(args.seed)
        env = load_env(env_path) if env_path.exists() else None
        if env is None:
            print(f"note: {env_path} not found -> envelope-violation metrics are skipped")
        device = resolve_device(args.device); print("device:", device)
        return run_pet_eval(get_cfg(), P, ckpt, env, device, tuple(args.arms), args.max_cases, args.export_regions)
    if args.cmd == "oct-smoke":
        from .oct_smoke import run_oct_smoke
        return run_oct_smoke()
    if args.cmd == "oct-download":
        from .oct_data import download_oct, oct_paths
        return download_oct(oct_paths(paths).raw)
    if args.cmd in ("oct-prepare", "oct-train", "oct-eval"):
        from .oct_data import Archive, ensure_cached, get_oct_cfg, index_records, make_files, oct_paths
        P = oct_paths(paths); device = resolve_device(getattr(args, "device", "auto"))
        cfg = get_oct_cfg(epochs=getattr(args, "epochs", None), num_workers=getattr(args, "num_workers", None),
                          vox=tuple(args.vox) if getattr(args, "vox", None) else None, unit=getattr(args, "unit", None))
        arch = Archive(P.raw); recs = index_records(arch.names, cfg); files = make_files(arch, recs, cfg, P, args.diseases)
        parts = ("val", "test") if args.cmd == "oct-eval" else ("train", "val", "test")
        ensure_cached(arch, [r for d in args.diseases for k in parts for r in files[d][k]], cfg, P)
        if args.cmd == "oct-prepare":
            return print({d: {k: len(v) for k, v in files[d].items()} for d in args.diseases})
        if args.cmd == "oct-train":
            from .oct_exp import train_oct
            for d in args.diseases:
                for lam in args.lams:
                    train_oct(d, lam, args.seed, cfg, files, P.cache, P, device)
            return
        from .oct_exp import run_oct_eval
        print("device:", device)
        return run_oct_eval(args.diseases, args.lams, args.seed, cfg, files, P.cache, P, device, args.qualitative, args.cross)

    if args.cmd == "sensitivity" and args.table_only:
        from .sensitivity import write_tables
        return write_tables(paths.sens, args.groups)
    device = resolve_device(args.device)
    if args.cmd == "sensitivity":
        from .data import prepare_msd
        from .sensitivity import run_sensitivity
        cfg = get_cfg(epochs=args.epochs, num_workers=args.num_workers)
        split, files, cdir = prepare_msd(cfg, paths)
        e1 = Path(args.e1_ckpt) if args.e1_ckpt else paths.ckpt / f"E1_s{args.seed}" / "best.pt"
        print({k: len(v) for k, v in files.items()}, "| device:", device)
        return run_sensitivity(cfg, files, cdir, paths.sens, device, e1, args.groups, args.seed, args.epochs)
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
