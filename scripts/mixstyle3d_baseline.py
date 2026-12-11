#!/usr/bin/env python

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

import randconv_baseline as rb

ROOT = rb.ROOT

# MONAI UNet from the project model: channels=(16,32,64,128,256),
# strides=(2,2,2,2), num_res_units=2. These paths are the first encoder
# down-blocks in MONAI's recursively nested UNet structure.
ENCODER_PATHS = {
    0: "model.0",
    1: "model.1.submodule.0",
    2: "model.1.submodule.1.submodule.0",
    3: "model.1.submodule.1.submodule.1.submodule.0",
}


# ==============================================================================
# MixStyle-3D core
def mixstyle_3d(x, alpha=0.1, eps=1e-6):
    """
    Mix per-instance channel statistics for a 5D feature tensor.

    Args:
        x: feature tensor (B, C, D, H, W).
        alpha: concentration parameter of Beta(alpha, alpha).
        eps: numerical stability constant.

    Returns:
        Feature tensor with the original normalized content and mixed
        instance-level mean / standard deviation.
    """
    if x.ndim != 5:
        raise ValueError(f"MixStyle-3D expects (B,C,D,H,W), got {tuple(x.shape)}")

    b = x.shape[0]
    if b < 2:
        return x

    # Statistics are computed independently for every instance and channel.
    dims = (2, 3, 4)
    mu = x.mean(dim=dims, keepdim=True).detach()
    var = x.var(dim=dims, keepdim=True, unbiased=False)
    sig = torch.sqrt(var + eps).detach()

    x_norm = (x - mu) / sig

    # Random instance pairing within the current source-domain mini-batch.
    perm = torch.randperm(b, device=x.device)
    mu2, sig2 = mu[perm], sig[perm]

    # One mixing coefficient per instance, shared across channels and space.
    concentration = torch.tensor(float(alpha), device=x.device, dtype=torch.float32)
    lam = torch.distributions.Beta(concentration, concentration).sample((b,))
    lam = lam.to(dtype=x.dtype).view(b, 1, 1, 1, 1)

    mu_mix = lam * mu + (1.0 - lam) * mu2
    sig_mix = lam * sig + (1.0 - lam) * sig2

    return x_norm * sig_mix + mu_mix


def _replace_tensor(output, new_tensor):
    """Preserve tuple-style module outputs if encountered."""
    if isinstance(output, tuple):
        return (new_tensor,) + output[1:]
    if isinstance(output, list):
        return [new_tensor] + output[1:]
    return new_tensor


def install_mixstyle_hooks(model, layers=(0, 1, 2), alpha=0.1, p=0.5):
    """
    Insert parameter-free MixStyle hooks after selected early encoder blocks.

    Hooks activate only while the corresponding encoder block is in training
    mode. model.eval() therefore disables MixStyle automatically at validation
    and test time.
    """
    handles = []
    for layer_id in layers:
        if layer_id not in ENCODER_PATHS:
            raise ValueError(
                f"Invalid encoder layer {layer_id}; choose from {tuple(ENCODER_PATHS)}"
            )
        path = ENCODER_PATHS[layer_id]
        try:
            block = model.get_submodule(path)
        except (AttributeError, KeyError):
            available = [name for name, _ in model.named_modules() if name.startswith("model")]
            raise RuntimeError(
                f"Could not find MONAI UNet encoder block '{path}'. "
                f"Available model modules (first 40): {available[:40]}"
            )

        def hook_fn(module, inputs, output, mix_alpha=alpha, mix_prob=p):
            if not module.training or torch.rand((), device=output[0].device if isinstance(output, (tuple, list)) else output.device) >= mix_prob:
                return output

            feature = output[0] if isinstance(output, (tuple, list)) else output
            if not torch.is_tensor(feature) or feature.ndim != 5:
                raise TypeError(
                    "Selected MixStyle hook must return a 5D tensor; "
                    f"got {type(feature)} with shape "
                    f"{getattr(feature, 'shape', None)}"
                )
            mixed = mixstyle_3d(feature, alpha=mix_alpha)
            return _replace_tensor(output, mixed)

        handles.append(block.register_forward_hook(hook_fn))

    return handles


# ==============================================================================
# Self-test
def selftest():
    torch.manual_seed(7)
    x = torch.randn(4, 8, 12, 12, 12, requires_grad=True)
    y = mixstyle_3d(x, alpha=0.1)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    assert not torch.equal(y, x)
    y.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Singleton batches cannot mix and should remain unchanged.
    one = torch.randn(1, 4, 8, 8, 8)
    assert torch.equal(mixstyle_3d(one), one)

    # A tiny nested encoder-like model verifies hook insertion and eval bypass.
    class SkipWrap(torch.nn.Module):
        def __init__(self, submodule):
            super().__init__()
            self.submodule = submodule

        def forward(self, z):
            return self.submodule(z)

    class TinyUNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Sequential(
                torch.nn.Conv3d(1, 4, 3, padding=1),
                SkipWrap(torch.nn.Sequential(
                    torch.nn.Conv3d(4, 8, 3, padding=1),
                    SkipWrap(torch.nn.Sequential(
                        torch.nn.Conv3d(8, 8, 3, padding=1),
                        torch.nn.Identity(),
                    )),
                    torch.nn.Identity(),
                )),
                torch.nn.Conv3d(8, 3, 1),
            )

        def forward(self, z):
            return self.model(z)

    net = TinyUNet()
    handles = install_mixstyle_hooks(net, layers=(0, 1, 2), alpha=0.1, p=1.0)
    net.train()
    out = net(torch.randn(4, 1, 8, 8, 8))
    assert out.shape == (4, 3, 8, 8, 8)
    net.eval()
    out_eval = net(torch.randn(4, 1, 8, 8, 8))
    assert out_eval.shape == (4, 3, 8, 8, 8)
    for handle in handles:
        handle.remove()

    print("MixStyle-3D selftest OK")


# ==============================================================================
# Training
def train(a):
    device = rb.device_cuda()
    rb.set_seed(a.seed)

    _, DataLoader, Dataset, collate, _, DiceCELoss, _, T = rb.get_monai()
    root = rb.find_msd_root(a.msd_root)
    cases = rb.msd_cases(root)
    files = rb.msd_split(cases)

    cache = Path(a.cache) if a.cache else (
        ROOT / "work_ablation" / "cache"
        if (ROOT / "work_ablation" / "cache").exists()
        else ROOT / "work_randconv" / "cache"
    )
    rb.build_cache(cases, cache)
    print("cache:", cache, {k: len(v) for k, v in files.items()})

    train_data = [rb.load_case(cache, c) for c in tqdm(files["train"], desc="load train to RAM")]
    keys = ["image", "label"]
    patch = rb.PATCH

    # One crop per patient, two patients per batch: MixStyle can now pair
    # feature statistics across different source volumes.
    tf = T.Compose([
        T.CastToTyped(keys=keys, dtype=(torch.float32, torch.long)),
        T.SpatialPadd(keys=keys, spatial_size=(patch,) * 3),
        T.RandCropByLabelClassesd(
            keys=keys,
            label_key="label",
            spatial_size=(patch,) * 3,
            ratios=[1, 1, 2],
            num_classes=3,
            num_samples=1,
        ),
        T.RandFlipd(keys=keys, prob=0.5, spatial_axis=0),
        T.RandFlipd(keys=keys, prob=0.5, spatial_axis=1),
        T.RandFlipd(keys=keys, prob=0.5, spatial_axis=2),
        T.RandAffined(
            keys=keys,
            prob=0.2,
            rotate_range=(0.17,) * 3,
            scale_range=(0.1,) * 3,
            mode=("bilinear", "nearest"),
            padding_mode="border",
        ),
        T.RandScaleIntensityd(keys="image", factors=0.1, prob=0.5),
        T.RandShiftIntensityd(keys="image", offsets=0.1, prob=0.5),
        T.RandGaussianNoised(keys="image", prob=0.2, std=0.01),
    ])

    ds = Dataset(train_data, tf)
    nw = 0 if os.name == "nt" else 2

    def loader(seed):
        tf.set_random_state(seed)
        generator = torch.Generator()
        generator.manual_seed(seed)
        return DataLoader(
            ds,
            batch_size=a.batch_size,
            shuffle=True,
            num_workers=nw,
            collate_fn=collate,
            generator=generator,
            persistent_workers=nw > 0,
            drop_last=True,
        )

    tag = f"MixStyle3D_s{a.seed}"
    out_dir = ROOT / "checkpoints" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    last, best_path = out_dir / "last.pt", out_dir / "best.pt"

    model = rb.make_model(device)
    hook_handles = install_mixstyle_hooks(
        model, layers=tuple(a.layers), alpha=a.alpha, p=a.p
    )
    seg_loss = DiceCELoss(
        to_onehot_y=True,
        softmax=True,
        lambda_ce=1.0,
        lambda_dice=1.0,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs)
    scaler = torch.amp.GradScaler("cuda")

    start, best, log = 0, -1.0, []
    if last.exists():
        checkpoint = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["opt"])
        scheduler.load_state_dict(checkpoint["sched"])
        scaler.load_state_dict(checkpoint["scaler"])
        start, best, log = checkpoint["epoch"] + 1, checkpoint["best"], checkpoint["log"]
        if start >= a.epochs:
            print(f"[{tag}] already trained")
            for handle in hook_handles:
                handle.remove()
            return
        print(f"[{tag}] resuming from epoch {start}")

    config = vars(a).copy()
    config["method"] = "MixStyle3D"
    config["encoder_paths"] = {str(k): ENCODER_PATHS[k] for k in a.layers}
    json.dump(config, open(out_dir / "config.json", "w"), indent=1, default=str)

    train_loader = loader(a.seed + start)

    try:
        for epoch in range(start, a.epochs):
            model.train()
            t0 = time.time()
            torch.cuda.reset_peak_memory_stats()
            losses = []

            for batch in train_loader:
                x = batch["image"].to(device)
                y = batch["label"].to(device)

                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(x)

                loss = seg_loss(logits.float(), y)
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                losses.append(float(loss.detach()))

            scheduler.step()
            record = dict(
                epoch=epoch,
                task=float(np.mean(losses)),
                epoch_time=time.time() - t0,
                peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
            )

            if (epoch + 1) % 10 == 0 or epoch + 1 == a.epochs:
                val_liver, val_tumour = rb.validate(model, cache, files["val"], device)
                record.update(
                    val_liver=val_liver,
                    val_tumour=val_tumour,
                    val_mean=float(np.nanmean([val_liver, val_tumour])),
                )
                if record["val_mean"] > best:
                    best = record["val_mean"]
                    torch.save(model.state_dict(), best_path)

            log.append(record)
            torch.save(
                dict(
                    model=model.state_dict(),
                    opt=optimizer.state_dict(),
                    sched=scheduler.state_dict(),
                    scaler=scaler.state_dict(),
                    epoch=epoch,
                    best=best,
                    log=log,
                ),
                last,
            )
            print(
                f"[{tag}] ep {epoch + 1}/{a.epochs} "
                f"loss {record['task']:.4f} "
                f"{record['epoch_time']:.0f}s "
                f"{record['peak_mem_gb']:.1f}GB"
                + (
                    f" | val liver {record['val_liver']:.3f} "
                    f"val tumour {record['val_tumour']:.3f}"
                    if "val_mean" in record else ""
                )
            )

        json.dump(log, open(out_dir / "log.json", "w"), default=float)
    finally:
        for handle in hook_handles:
            handle.remove()


# ==============================================================================
# Evaluation
def evaluate_mixstyle(args):
    """Evaluate each requested seed using its own trained best checkpoint."""
    args.method = "MixStyle3D"
    args.variant = "default"  # Required by rb.evaluate() when it builds tags.

    requested_seeds = list(args.seeds)
    for seed in requested_seeds:
        checkpoint = ROOT / "checkpoints" / f"MixStyle3D_s{seed}" / "best.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"MixStyle-3D checkpoint for seed {seed} was not found: {checkpoint}"
            )

        # rb.evaluate() accepts an explicit checkpoint path. Restrict each call
        # to one seed so that each seed is evaluated with its matching weights.
        args.seeds = [seed]
        args.ckpt = str(checkpoint)

        print(f"\nEvaluating MixStyle-3D seed {seed}")
        print(f"Checkpoint: {checkpoint}")
        rb.evaluate(args)


# ==============================================================================
# CLI
def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")

    train_parser = sub.add_parser("train")
    train_parser.add_argument("--seed", type=int, default=0)
    # 200 epochs with one crop per volume / batch of two approximately matches
    # the optimizer-step and sampled-patch budget of 100 epochs with two crops
    # from each volume and batch_size=1.
    train_parser.add_argument("--epochs", type=int, default=200)
    train_parser.add_argument("--batch-size", type=int, default=2)
    train_parser.add_argument("--alpha", type=float, default=0.1)
    train_parser.add_argument("--p", type=float, default=0.5)
    train_parser.add_argument("--layers", type=int, nargs="+", default=[0, 1, 2])
    train_parser.add_argument("--msd-root")
    train_parser.add_argument("--cache")

    eval_parser = sub.add_parser("eval")
    eval_parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    eval_parser.add_argument(
        "--sets",
        nargs="+",
        default=["amos_ct", "amos_mri", "pet", "pet_ct"],
        choices=["msd_test", "amos_ct", "amos_mri", "pet", "pet_ct"],
    )
    eval_parser.add_argument("--amos-root", default=str(ROOT / "data"))
    eval_parser.add_argument("--pet-cache", default=str(ROOT / "cache" / "pet"))
    eval_parser.add_argument("--msd-root")
    eval_parser.add_argument("--ckpt", help="optional explicit checkpoint for a single seed")

    args = parser.parse_args()

    if args.cmd == "selftest":
        selftest()
    elif args.cmd == "train":
        train(args)
    elif args.cmd == "eval":
        if args.ckpt and len(args.seeds) != 1:
            parser.error("--ckpt can only be used with exactly one --seeds value")
        if args.ckpt:
            args.method = "MixStyle3D"
            args.variant = "default"
            rb.evaluate(args)
        else:
            evaluate_mixstyle(args)


if __name__ == "__main__":
    main()
