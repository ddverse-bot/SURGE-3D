
from pathlib import Path
import csv
import nibabel as nib
import numpy as np

ROOT = Path(r"D:\SURGE-3D-data\OpenNeuro_ds004889")

with open(ROOT / "selected_20_subjects.csv", newline="") as f:
    subjects = [r["subject"] for r in csv.DictReader(f)]

results = []

for subject in subjects:
    dwi = ROOT / subject / "dwi"

    trace_path = dwi / f"{subject}_rec-TRACE_dwi.nii.gz"
    adc_path = dwi / f"{subject}_rec-ADC_dwi.nii.gz"

    mask_path = (
        ROOT / "derivatives" / "lesion_masks" /
        subject / "dwi" /
        f"{subject}_space-TRACE_desc-lesionAcute_mask.nii.gz"
    )

    if not all(p.exists() for p in [trace_path, adc_path, mask_path]):
        results.append((subject, "MISSING FILE"))
        continue

    trace = nib.load(str(trace_path))
    adc = nib.load(str(adc_path))
    mask_img = nib.load(str(mask_path))

    mask = np.asanyarray(mask_img.dataobj)

    shape_ok = (
        trace.shape[:3] == adc.shape[:3] == mask_img.shape[:3]
    )

    affine_ok = (
        np.allclose(trace.affine, adc.affine, atol=1e-4)
        and np.allclose(trace.affine, mask_img.affine, atol=1e-4)
    )

    foreground = int(np.count_nonzero(mask > 0))

    status = (
        "PASS" if shape_ok and affine_ok and foreground > 0
        else "GEOMETRY CHECK FAILED"
    )

    results.append((
        subject, status, trace.shape, adc.shape,
        mask_img.shape, foreground
    ))

for row in results:
    print(row)

print("\nVerified:", sum(r[1] == "PASS" for r in results), "/", len(subjects))
