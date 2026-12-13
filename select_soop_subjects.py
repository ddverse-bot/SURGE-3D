
from pathlib import Path
import nibabel as nib
import numpy as np
import csv

ROOT = Path(r"D:\SURGE-3D-data\OpenNeuro_ds004889")
MASK_ROOT = ROOT / "derivatives" / "lesion_masks"

MIN_VOXELS = 100
TARGET = 20

candidates = []

for mask_path in sorted(MASK_ROOT.glob("sub-*/dwi/*desc-lesionAcute_mask.nii.gz")):
    subject = mask_path.parts[-3]

    try:
        img = nib.load(str(mask_path))
        mask = np.asanyarray(img.dataobj)
        voxels = int(np.count_nonzero(mask > 0))

        if voxels < MIN_VOXELS:
            continue

        candidates.append({
            "subject": subject,
            "voxels": voxels,
            "mask_path": str(mask_path),
            "shape": str(img.shape),
        })

    except Exception as e:
        print("Skipping", subject, e)

# Sort by lesion volume and sample across the distribution.
candidates.sort(key=lambda x: x["voxels"])

if len(candidates) < TARGET:
    raise RuntimeError("Not enough eligible subjects")

indices = np.linspace(0, len(candidates) - 1, TARGET, dtype=int)
selected = [candidates[i] for i in indices]

# Keep pilot subject if present.
pilot = next((x for x in candidates if x["subject"] == "sub-2"), None)
if pilot and pilot not in selected:
    selected[-1] = pilot

with open(ROOT / "selected_20_subjects.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=selected[0].keys())
    writer.writeheader()
    writer.writerows(selected)

print("\nSelected participants:")
for x in selected:
    print(x["subject"], "| lesion voxels:", x["voxels"])

print("\nSaved:", ROOT / "selected_20_subjects.csv")
