#!/usr/bin/env python
"""External evaluation of the ISLES-2022 SURGE-3D seed-5 model on SOOP.

No SOOP training, fine-tuning, threshold tuning, or post-processing selection is
performed. Default inference uses no connected-component filtering.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import nibabel as nib
from scipy import ndimage as ndi
from scipy.ndimage import binary_erosion, distance_transform_edt
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
    Spacingd, ResampleToMatchd,
)
from monai.networks.nets import DynUNet
from monai.inferers import sliding_window_inference
from tqdm.auto import tqdm

SPACING = 2.0
PATCH = (96, 96, 96)
TTA_FLIPS = [(), (2,), (3,), (4,)]
EVAL_OVERLAP = 0.5


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--soop-dir', type=Path, required=True,
                   help='SOOP root containing sub-*/dwi and derivatives/lesion_masks/')
    p.add_argument('--run-root', type=Path, required=True,
                   help='ISLES seed-5 output root containing checkpoints/')
    p.add_argument('--checkpoint', type=Path, default=None,
                   help='Optional explicit best.pt path; otherwise uses the expected seed-5 path.')
    p.add_argument('--out-dir', type=Path, default=None,
                   help='Output directory (default: RUN_ROOT/results/soop_external)')
    p.add_argument('--min-component-vox', type=int, default=0,
                   help='Optional minimum predicted component size in 2-mm-grid voxels. Default 0 (off).')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p.parse_args()


def make_model(device):
    # Architecture copied from the uploaded ISLES-2022 training script.
    return DynUNet(
        spatial_dims=3, in_channels=2, out_channels=2,
        kernel_size=[3, 3, 3, 3, 3],
        strides=[1, 2, 2, 2, 2],
        upsample_kernel_size=[2, 2, 2, 2],
        norm_name=('INSTANCE', {'affine': True}),
        deep_supervision=True, deep_supr_num=2, res_block=True,
    ).to(device)


def discover_cases(root):
    mask_files = sorted(root.glob('derivatives/lesion_masks/sub-*/dwi/*_space-TRACE_desc-lesionAcute_mask.nii*'))
    cases, missing = [], []
    for mask in mask_files:
        subject = mask.parents[1].name  # .../lesion_masks/sub-X/dwi/mask
        dwi_dir = root / subject / 'dwi'
        trace = dwi_dir / f'{subject}_rec-TRACE_dwi.nii.gz'
        adc = dwi_dir / f'{subject}_rec-ADC_dwi.nii.gz'
        if trace.is_file() and adc.is_file() and mask.stat().st_size > 0:
            cases.append({'id': subject, 'trace': str(trace), 'adc': str(adc), 'label': str(mask)})
        else:
            missing.append(subject)
    if not cases:
        raise RuntimeError(
            'No complete SOOP cases found. Expected sub-X/dwi/*_rec-TRACE_dwi.nii.gz, '
            '*_rec-ADC_dwi.nii.gz and derivatives/lesion_masks/sub-X/dwi/*_space-TRACE_desc-lesionAcute_mask.nii.gz'
        )
    if missing:
        print(f'Note: {len(missing)} mask cases skipped because TRACE/ADC/mask files were missing.')
    return cases


def zscore_channel(x, brain):
    valid = brain & (x > 0)
    v = x[valid if int(valid.sum()) > 1000 else brain]
    if v.numel() == 0:
        raise ValueError('No valid voxels available for intensity normalization.')
    mu, sd = float(v.mean()), float(v.std())
    return ((x - mu) / (sd + 1e-6)).clamp(-5, 5) * brain


def preprocess_case(case, transform):
    d = transform({'trace': case['trace'], 'adc': case['adc'], 'label': case['label']})
    trace = d['trace'].as_tensor()[0].float()
    adc = d['adc'].as_tensor()[0].float()
    # The uploaded ISLES script thresholds its resampled label at >0.5.
    gt = d['label'].as_tensor()[0] > 0.5
    brain = (trace > 0) | (adc > 0)
    if int(brain.sum()) < 1000:
        raise ValueError(f'{case["id"]}: fewer than 1,000 brain voxels after preprocessing.')
    if int(gt.sum()) == 0:
        raise ValueError(f'{case["id"]}: acute lesion mask is empty after resampling.')

    # Same brain bounding-box crop and 4-voxel margin as ISLES training.
    idx = torch.nonzero(brain)
    mn = (idx.min(0).values - 4).clamp(min=0)
    mx = torch.minimum(idx.max(0).values + 5, torch.tensor(brain.shape))
    sl = tuple(slice(int(a), int(b)) for a, b in zip(mn, mx))
    trace, adc, gt, brain = trace[sl], adc[sl], gt[sl], brain[sl]
    image = torch.stack([zscore_channel(trace, brain), zscore_channel(adc, brain)])
    return image, gt


@torch.inference_mode()
def infer_probs(model, image, device):
    # image is (2,D,H,W); model input is (1,2,D,H,W).
    x0 = image.unsqueeze(0).to(device)
    acc = None
    for dims in TTA_FLIPS:
        x = torch.flip(x0, dims) if dims else x0
        if device.type == 'cuda':
            with torch.autocast('cuda', dtype=torch.float16):
                logits = sliding_window_inference(
                    x, PATCH, 4, model, overlap=EVAL_OVERLAP, mode='gaussian'
                )
        else:
            logits = sliding_window_inference(
                x, PATCH, 4, model, overlap=EVAL_OVERLAP, mode='gaussian'
            )
        prob = torch.softmax(logits.float(), dim=1)
        if dims:
            prob = torch.flip(prob, dims)
        acc = prob if acc is None else acc + prob
    return (acc / len(TTA_FLIPS))[0]


def remove_small_components(pred, min_vox):
    if min_vox <= 0 or not pred.any():
        return pred
    labels, n = ndi.label(pred, structure=np.ones((3, 3, 3)))
    counts = np.bincount(labels.ravel())
    keep = counts >= min_vox
    keep[0] = False
    return keep[labels]


def dice_iou_precision_recall(pred, gt):
    tp = int((pred & gt).sum())
    npred, ngt = int(pred.sum()), int(gt.sum())
    union = int((pred | gt).sum())
    return {
        'dice': (2 * tp / (npred + ngt)) if (npred + ngt) else np.nan,
        'iou': (tp / union) if union else np.nan,
        'precision': tp / npred if npred else 0.0,
        'recall': tp / ngt if ngt else np.nan,
    }


def lesion_f1(pred, gt):
    structure = np.ones((3, 3, 3))
    gl, ng = ndi.label(gt, structure)
    pl, npred = ndi.label(pred, structure)
    hit_gt = len(set(np.unique(gl[pred]).tolist()) - {0})
    hit_pred = len(set(np.unique(pl[gt]).tolist()) - {0})
    tp, fn, fp = hit_gt, ng - hit_gt, npred - hit_pred
    return 1.0 if (ng == 0 and npred == 0) else 2 * tp / max(2 * tp + fp + fn, 1)


def surface_metrics(pred, gt, spacing=SPACING, tol=2.0):
    if not pred.any() or not gt.any():
        return {'hd95_mm': np.nan, 'asd_mm': np.nan, 'nsd_2mm': np.nan}
    coords = np.argwhere(pred | gt)
    mn = np.maximum(coords.min(0) - 3, 0)
    mx = coords.max(0) + 4
    sl = tuple(slice(int(a), int(b)) for a, b in zip(mn, mx))
    a, b = pred[sl], gt[sl]
    sa = a & ~binary_erosion(a, border_value=1)
    sb = b & ~binary_erosion(b, border_value=1)
    d_ab = distance_transform_edt(~sb, sampling=(spacing,) * 3)[sa]
    d_ba = distance_transform_edt(~sa, sampling=(spacing,) * 3)[sb]
    both = np.concatenate([d_ab, d_ba])
    return {
        'hd95_mm': float(np.percentile(both, 95)),
        'asd_mm': float(both.mean()),
        'nsd_2mm': float(((d_ab <= tol).sum() + (d_ba <= tol).sum()) / len(both)),
    }


def main():
    args = parse_args()
    soop_root = args.soop_dir.expanduser().resolve()
    run_root = args.run_root.expanduser().resolve()
    out_dir = (args.out_dir or (run_root / 'results' / 'soop_external')).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is not available.')

    ckpt = args.checkpoint
    if ckpt is None:
        ckpt = run_root / 'checkpoints' / 'E2_dwi-adc_lam10_f0_s5' / 'best.pt'
    ckpt = ckpt.expanduser().resolve()
    if not ckpt.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {ckpt}')

    print('Device:', device)
    print('Checkpoint:', ckpt)
    print('Working spacing:', SPACING, 'mm isotropic')
    print('Minimum component size:', args.min_component_vox, '(voxels; 0 = off)')

    model = make_model(device)
    state = torch.load(ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    # Match the ISLES preprocessing order and interpolation modes.
    transform = Compose([
        LoadImaged(keys=['trace', 'adc', 'label'], image_only=True),
        EnsureChannelFirstd(keys=['trace', 'adc', 'label']),
        Orientationd(keys=['trace', 'adc', 'label'], axcodes='RAS'),
        Spacingd(keys=['trace'], pixdim=(SPACING, SPACING, SPACING), mode='bilinear'),
        ResampleToMatchd(keys=['adc', 'label'], key_dst='trace', mode=('bilinear', 'nearest')),
    ])

    cases = discover_cases(soop_root)
    print(f'Complete SOOP cases discovered: {len(cases)}')
    rows, failures = [], []
    for case in tqdm(cases, desc='SOOP external evaluation'):
        try:
            image, gt_t = preprocess_case(case, transform)
            gt = gt_t.cpu().numpy().astype(bool)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.time()
            probs = infer_probs(model, image, device)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            inference_s = time.time() - t0

            pred = (probs.argmax(0) == 1).cpu().numpy()
            pred = remove_small_components(pred, args.min_component_vox)
            row = {'case': case['id'], 'inference_s': inference_s,
                   'gt_ml': float(gt.sum()) * SPACING**3 / 1000,
                   'pred_ml': float(pred.sum()) * SPACING**3 / 1000,
                   'abs_vol_diff_ml': abs(float(pred.sum() - gt.sum())) * SPACING**3 / 1000,
                   'gt_voxels': int(gt.sum()), 'pred_voxels': int(pred.sum())}
            row.update(dice_iou_precision_recall(pred, gt))
            row['lesion_f1'] = lesion_f1(pred, gt)
            row.update(surface_metrics(pred, gt))
            rows.append(row)
            pd.DataFrame(rows).to_csv(out_dir / 'soop_per_subject_metrics.csv', index=False)
        except Exception as exc:
            failures.append({'case': case['id'], 'error': str(exc)})
            print(f'\nWARNING {case["id"]} skipped: {exc}')

    if not rows:
        raise RuntimeError('No SOOP cases were successfully evaluated. See warnings above.')

    df = pd.DataFrame(rows)
    metric_cols = ['dice', 'iou', 'precision', 'recall', 'lesion_f1',
                   'gt_ml', 'pred_ml', 'abs_vol_diff_ml',
                   'hd95_mm', 'asd_mm', 'nsd_2mm', 'inference_s']
    summary = pd.DataFrame({
        'n': df[metric_cols].count(),
        'mean': df[metric_cols].mean(),
        'std': df[metric_cols].std(),
        'median': df[metric_cols].median(),
    })
    summary.to_csv(out_dir / 'soop_summary_metrics.csv')
    if failures:
        pd.DataFrame(failures).to_csv(out_dir / 'soop_skipped_cases.csv', index=False)

    print('\n=== SOOP EXTERNAL EVALUATION ===')
    print(f'Successfully evaluated: {len(df)} / {len(cases)}')
    print(summary.round(4).to_string())
    print('\nSaved:')
    print(out_dir / 'soop_per_subject_metrics.csv')
    print(out_dir / 'soop_summary_metrics.csv')
    if failures:
        print(out_dir / 'soop_skipped_cases.csv')
    


if __name__ == '__main__':
    main()
