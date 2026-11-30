"""CPU smoke test of the whole OCT pipeline on tiny SYNTHETIC TIFF volumes inside a zip (no downloads):
zip -> index/patient ids -> preprocess cache -> patient split -> E2 training (2 diseases) -> bootstrapped-envelope
fit -> lambda selection -> test evaluation with patient-bootstrap CIs -> cross-disease evaluation."""
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from .config import Paths
from .model import load_weights
from .oct_data import DISEASES, Archive, get_oct_cfg, index_records, make_files, oct_paths
from .oct_exp import fit_and_save_env, make_oct_model, run_oct_eval, train_oct


def _volume(rng, shape=(64, 64, 64)):
    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    c = np.array(shape) / 2 + rng.uniform(-4, 4, 3)
    les = ((z - c[0]) / 10) ** 2 + ((y - c[1]) / 12) ** 2 + ((x - c[2]) / 12) ** 2 <= 1
    img = 40 + 60 * (np.abs(y - shape[1] / 2) < 8) + 90 * les + rng.normal(0, 8, shape)
    return np.clip(img, 0, 255).astype(np.uint8), les.astype(np.uint8)


def build_synthetic_oct(raw_dir, seed=0):
    import tifffile
    raw = Path(raw_dir); raw.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(seed); tmp = raw / "_tmp"; tmp.mkdir(exist_ok=True)
    with zipfile.ZipFile(raw / "oct_dataset.zip", "w") as zf:
        for d in DISEASES:
            for pat in range(1, 6):                     # 5 patients x 2 volumes per disease; stem = <D><patient 2 digits><volume 2 digits>
                for k in (1, 2):
                    stem = f"{d}{pat:02d}{k:02d}"; img, msk = _volume(rng)
                    tifffile.imwrite(tmp / "i.tiff", img); tifffile.imwrite(tmp / "m.tiff", msk)
                    zf.write(tmp / "i.tiff", f"OCT/{d}/{d}_labeled/input/{stem}.tiff")
                    zf.write(tmp / "m.tiff", f"OCT/{d}/{d}_labeled/label/{stem}_mask.tiff")
    shutil.rmtree(tmp, ignore_errors=True)


def run_oct_smoke(workdir=None, keep=False):
    work = Path(workdir or tempfile.mkdtemp(prefix="surge3d_oct_smoke_")); paths = Paths(work).make(); P = oct_paths(paths)
    cfg = get_oct_cfg(patch=32, num_samples=2, epochs=3, iters_per_epoch=3, val_interval=1, num_workers=0,
                      targets={"AMD": (6, 2, 2), "DME": (6, 2, 2)}, split=dict(train=.7, val=.15, test=.15, seed=42, n_iter=200),
                      radii_by_disease={"AMD": [2., 4., 8.], "DME": [2., 4., 8.]},
                      surge=dict(warmup_epochs=1, K=128, K_eval=128, min_pts=8, env_patches=2, min_env_pairs=5))
    print("[1/5] writing synthetic OCT archive (zip of TIFFs)")
    build_synthetic_oct(P.raw)
    print("[2/5] index + patient ids + preprocessing + patient-level split")
    arch = Archive(P.raw); recs = index_records(arch.names, cfg); files = make_files(arch, recs, cfg, P)
    for d in DISEASES:
        assert tuple(len(files[d][k]) for k in ("train", "val", "test")) == (6, 2, 2), files[d]
        pats = [{r["patient"] for r in files[d][k]} for k in ("train", "val", "test")]
        assert not (pats[0] & pats[1]) and not (pats[0] & pats[2]) and not (pats[1] & pats[2]), "patient leakage"
    print("[3/5] training E2 for AMD and DME (SURGE active from epoch 2, preset envelope)")
    for d in DISEASES:
        train_oct(d, 10.0, 0, cfg, files, P.cache, P, "cpu", env_init=(1e-3, 1.0))
        assert (P.ckpt / f"{d}_E2_lam10_s0" / "best.pt").exists()
    print("[4/5] bootstrapped-envelope fit path (may legitimately return None on tiny synthetic data)")
    m = make_oct_model("cpu"); load_weights(m, P.ckpt / "AMD_E2_lam10_s0" / "best.pt", "cpu")
    print("      envelope:", fit_and_save_env(m, files["AMD"]["train"], P.env / "tmp_fit.json", P.cache, cfg, cfg["radii_by_disease"]["AMD"], "cpu"))
    print("[5/5] lambda selection + test evaluation + cross-disease evaluation")
    summ = run_oct_eval(DISEASES, [10.0], 0, cfg, files, P.cache, P, "cpu", qualitative=True, cross=True)
    for d in DISEASES:
        assert (P.results / f"per_volume_test_{d}.csv").exists() and (P.results / f"summary_test_{d}.csv").exists()
        assert (P.results / f"qualitative_{d}.png").exists() and "dice" in summ[d].index
    if not keep and workdir is None:
        shutil.rmtree(work, ignore_errors=True)
    print("\nOCT SMOKE TEST PASSED")
    return True
