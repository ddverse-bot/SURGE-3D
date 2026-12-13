
from pathlib import Path
import nibabel as nib
import numpy as np

ROOT = Path(r"D:\SURGE-3D-data\OpenNeuro_ds004889")
MASK_ROOT = ROOT / "derivatives" / "lesion_masks"

candidates = []

for mask_path in sorted(MASK_ROOT.glob("sub-*/dwi/*desc-lesionAcute_mask.nii.gz")):
    subject = mask_path.parts[-3]

    try:
        img = nib.load(str(mask_path))
        mask = np.asanyarray(img.dataobj)

        if mask.ndim != 3:
            continue

        foreground = int(np.count_nonzero(mask > 0))

        if foreground == 0:
            continue

        trace = ROOT / subject / "dwi" / f"{subject}_rec-TRACE_dwi.nii.gz"
        adc = ROOT / subject / "dwi" / f"{subject}_rec-ADC_dwi.nii.gz"

        candidates.append({
            "subject": subject,
            "mask_voxels": foreground,
            "trace_present": trace.exists(),
            "adc_present": adc.exists(),
            "mask_shape": img.shape,
        })

    except Exception as e:
        print(f"Could not inspect {mask_path}: {e}")

print(f"\nSubjects with non-empty acute masks: {len(candidates)}")

for item in candidates[:30]:
    print(item)

valid_local = [
    x for x in candidates
    if x["trace_present"] and x["adc_present"]
]

print(f"\nComplete locally (TRACE + ADC + mask): {len(valid_local)}")
