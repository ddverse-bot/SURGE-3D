import json
import shutil
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from .config import Paths, get_cfg
from .data import get_split, load_case, msd_cases, prepare_msd
from .evaluate import run_eval
from .model import infer_probs, load_weights, make_model
from .sensitivity import run_sensitivity
from .surge import surge_loss
from .train import train_e2


def _ell(shape, c, r):
    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    return ((z - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2 + ((x - c[2]) / r[2]) ** 2 <= 1


def _write(arr, path, spacing, dtype):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(arr.astype(dtype), np.diag([spacing] * 3 + [1.0])), str(path))


def _synthetic_case(rng, kind, shape=(40, 40, 40), spacing=3.0):
    """kind: 'msd' (labels 0/1/2), 'amos_ct' / 'amos_mri' (liver = 6, spleen = 1 as a distractor)."""
    c = np.array(shape) / 2 + rng.uniform(-2, 2, 3)
    body, liver = _ell(shape, c, [16, 16, 16]), _ell(shape, c + [0, 3, 0], [9, 10, 8])
    tumour = _ell(shape, c + [2, 5, 1], [3, 3, 3]) & liver
    spleen = _ell(shape, c + [0, -9, 4], [4, 3, 3])
    lab = np.zeros(shape, np.uint8)
    if kind == "msd":
        lab[liver] = 1; lab[tumour] = 2
    else:
        lab[spleen] = 1; lab[liver] = 6
    if kind == "amos_mri":
        img = 20 + 30 * body + 380 * liver + 60 * spleen + rng.normal(0, 15, shape)
    else:
        img = -800 + 840 * body + 70 * liver + 20 * tumour + 40 * spleen + rng.normal(0, 20, shape)
    return img, lab, spacing


def build_synthetic_data(data_dir, seed=0):
    rng = np.random.default_rng(seed); data_dir = Path(data_dir)
    msd = data_dir / "Task03_Liver"; items = []
    for i in range(6):
        img, lab, sp = _synthetic_case(rng, "msd")
        _write(img, msd / "imagesTr" / f"liver_{i}.nii.gz", sp, np.float32)
        _write(lab, msd / "labelsTr" / f"liver_{i}.nii.gz", sp, np.uint8)
        items.append(dict(image=f"./imagesTr/liver_{i}.nii.gz", label=f"./labelsTr/liver_{i}.nii.gz"))
    json.dump(dict(training=items), open(msd / "dataset.json", "w"))
    for kind, ids, sub in (("amos_ct", (1, 2), "Tr"), ("amos_mri", (507, 508), "Va")):
        for n in ids:
            img, lab, sp = _synthetic_case(rng, kind)
            _write(img, data_dir / "amos22" / f"images{sub}" / f"amos_{n:04d}.nii.gz", sp, np.float32)
            _write(lab, data_dir / "amos22" / f"labels{sub}" / f"amos_{n:04d}.nii.gz", sp, np.uint8)


def check_surge_gradients():
    """SURGE loss on structured random logits: finite, positive with a tiny envelope, gradient reaches logits."""
    torch.manual_seed(0)
    cfg = get_cfg(surge=dict(K=256, min_pts=16, radii={1: [10., 20., 40.], 2: [5., 10., 20.]}))
    raw = torch.nn.functional.avg_pool3d(torch.randn(1, 3, 32, 32, 32), 7, 1, 3) * 6
    logits = raw.clone().requires_grad_(True)
    loss = surge_loss(logits, {1: (1e-3, 1.0), 2: (1e-3, 1.0)}, cfg["surge"], cfg["spacing"])
    assert torch.isfinite(loss) and loss.item() > 0, f"SURGE loss should be >0 with a tiny envelope, got {loss}"
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    return float(loss)


def check_real_checkpoint(path):
    model = make_model("cpu"); load_weights(model, path, "cpu"); model.eval()
    probs = infer_probs(model, torch.rand(1, 1, 96, 96, 96), 96, "cpu")
    assert probs.shape == (3, 96, 96, 96) and torch.isfinite(probs).all()
    assert torch.allclose(probs.sum(0), torch.ones(96, 96, 96), atol=1e-3)
    return sum(p.numel() for p in model.parameters())


def run_smoke(workdir=None, keep=False):
    work = Path(workdir or tempfile.mkdtemp(prefix="surge3d_smoke_"))
    paths = Paths(work).make()
    cfg = get_cfg(patch=32, num_samples=2, epochs=2, val_interval=1, num_workers=0,
                  surge=dict(warmup_epochs=1, K=256, K_eval=256, min_pts=16,
                             radii={1: [10., 20., 40.], 2: [5., 10., 20.]}))
    env = {1: (1e-3, 1.0), 2: (1e-3, 1.0)}   # synthetic envelope, smoke test only
    print(f"[1/6] SURGE loss gradient check ... loss={check_surge_gradients():.5f} OK")
    build_synthetic_data(paths.data)
    print("[2/6] synthetic NIfTI data written; preprocessing + split (4/1/1)")
    split, files, cdir = prepare_msd(cfg, paths, sizes=(4, 1, 1))
    print("[3/6] training E2 for 2 epochs on CPU (epoch 2 has the SURGE term active)")
    log = train_e2(0, env, cfg, files, cdir, paths.ckpt_dir(0), "cpu")
    assert (paths.ckpt_dir(0) / "best.pt").exists() and (paths.ckpt_dir(0) / "last.pt").exists()
    assert all(np.isfinite(r["loss"]) for r in log)
    print("[4/6] evaluating on synthetic AMOS CT, AMOS MRI and MSD test")
    df = run_eval(cfg, paths, ["amos_ct", "amos_mri", "msd_test"], paths.ckpt_dir(0) / "best.pt", "cpu", env,
                  out_dir=paths.results, qualitative=True)
    assert set(df.dataset) == {"amos_ct", "amos_mri", "msd_test"} and len(df) == 5
    assert {"dice_organ", "hd95_organ", "ece_organ", "auroc_band"} <= set(df.columns)
    assert (paths.results / "per_case_metrics.csv").exists() and (paths.results / "qualitative_amos_mri.png").exists()
    print("[5/6] sensitivity mini-run (shared warm-up -> branch -> envelopes -> table); the E2 smoke model stands in for E1")
    tiny_default = dict(lam=10.0, tube=2, K=256, q=0.95, warm=1)
    tiny_groups = {"lambda": ("lam", [1.0, 10.0]), "warmup": ("warm", [1, 2])}
    tbl = run_sensitivity(cfg, files, cdir, paths.sens, "cpu", paths.ckpt_dir(0) / "best.pt", ["lambda", "warmup"],
                          epochs=4, default=tiny_default, group_values=tiny_groups)
    assert len(tbl) == 4 and tbl.is_default.sum() == 2, tbl      # default row appears once per group
    for f in ("table9_hyperparameter_sensitivity.csv", "table9_liver.tex", "envelopes.json"):
        assert (paths.sens / f).exists(), f
    real = Path(__file__).resolve().parents[2] / "checkpoints" / "E2_s0" / "best.pt"
    if real.exists():
        n = check_real_checkpoint(real)
        print(f"[6/6] your checkpoint {real.name} loads strictly into the 3D U-Net ({n / 1e6:.2f} M params) and runs OK")
    else:
        print("[6/6] checkpoints/E2_s0/best.pt not found -> skipped (add your trained checkpoint to check it)")
    if not keep and workdir is None:
        shutil.rmtree(work, ignore_errors=True)
    print("\nSMOKE TEST PASSED")
    return True