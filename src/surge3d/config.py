"""Configuration and paths. Values mirror the CFG dict of the original Colab notebook."""
import copy
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

AMOS_LIVER_LABEL = 6        # AMOS22 label map: 6 = liver
AMOS_FIRST_MRI_ID = 507     # amos_0001..0506 = CT, amos_0507+ = MRI

DEFAULT_CFG = dict(
    seeds=[0],
    spacing=2.0,                 # mm, isotropic target spacing
    hu_clip=(-100, 250),         # CT window (MSD and AMOS CT)
    mri_percentiles=(0.5, 99.5), # MRI has no HU: per-volume percentile window -> [0, 1]
    patch=96, num_samples=2, batch_size=1,
    lr=1e-4, epochs=100, val_interval=10, num_workers=2,
    surge=dict(
        lam=10.0, warmup_epochs=10, tube_w=2, K=1024, K_eval=2048, min_pts=64,
        radii={1: [15., 30., 60.], 2: [5., 10., 20.]},   # mm, per class (liver, tumour)
        quantile=0.95,
    ),
)


def get_cfg(**overrides):
    """Deep copy of DEFAULT_CFG; None-valued overrides are ignored, `surge=` is merged."""
    cfg = copy.deepcopy(DEFAULT_CFG)
    surge_over = overrides.pop("surge", None) or {}
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    cfg["surge"].update(surge_over)
    return cfg


class Paths:
    """All on-disk locations, relative to the repo root (or $SURGE_ROOT / --root)."""

    def __init__(self, root=None):
        self.root = Path(root or os.environ.get("SURGE_ROOT") or REPO).resolve()
        self.data = self.root / "data"
        self.cache = self.root / "cache"
        self.ckpt = self.root / "checkpoints"
        self.splits = self.root / "splits"
        self.envelope = self.root / "envelope"
        self.results = self.root / "results"

    def make(self):
        for d in (self.data, self.cache, self.ckpt, self.splits, self.envelope, self.results):
            d.mkdir(parents=True, exist_ok=True)
        return self

    @property
    def split_file(self):
        return self.splits / "split_105_13_13.json"

    def env_file(self, seed):
        return self.envelope / f"env_s{seed}.json"

    def ckpt_dir(self, seed):
        return self.ckpt / f"E2_s{seed}"

    def cache_dir(self, cfg, tag):
        return self.cache / f"sp{cfg['spacing']}" / tag


def resolve_device(name=None):
    import torch
    if name in (None, "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name
