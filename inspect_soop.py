
from pathlib import Path
import nibabel as nib
import numpy as np

root = Path(r"D:\SURGE-3D-data\OpenNeuro_ds004889")

files = {
    "TRACE": root / "sub-2/dwi/sub-2_rec-TRACE_dwi.nii.gz",
    "ADC": root / "sub-2/dwi/sub-2_rec-ADC_dwi.nii.gz",
    "Acute mask": root / "derivatives/lesion_masks/sub-2/dwi/sub-2_space-TRACE_desc-lesionAcute_mask.nii.gz",
    "Combined mask": root / "derivatives/lesion_masks/sub-2/dwi/sub-2_space-TRACE_desc-lesion_mask.nii.gz",
}

images = {}

for name, path in files.items():
    if not path.exists():
        print(f"\n{name}: MISSING")
        continue

    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)

    images[name] = img

    print(f"\n{name}")
    print("  Shape:", img.shape)
    print("  Spacing:", img.header.get_zooms())
    print("  Data type:", data.dtype)
    print("  Affine:\n", img.affine)

    if "mask" in name.lower():
        print("  Unique values:", np.unique(data))
        print("  Foreground voxels:", np.count_nonzero(data > 0))
    else:
        print("  Intensity range:", np.nanmin(data), np.nanmax(data))

print("\n--- Geometry checks ---")

trace = images.get("TRACE")
adc = images.get("ADC")
mask = images.get("Acute mask")

if trace and adc:
    print("TRACE/ADC same shape:", trace.shape == adc.shape)
    print("TRACE/ADC same affine:",
          np.allclose(trace.affine, adc.affine))

if trace and mask:
    print("TRACE/mask same shape:", trace.shape[:3] == mask.shape[:3])
    print("TRACE/mask same affine:",
          np.allclose(trace.affine, mask.affine))
acute = np.asanyarray(images["Acute mask"].dataobj)
combined = np.asanyarray(images["Combined mask"].dataobj)

print("\n--- Mask comparison ---")
print("Arrays identical:", np.array_equal(acute, combined))
print("Acute-only voxels:", np.count_nonzero((acute > 0) & (combined == 0)))
print("Combined-only voxels:", np.count_nonzero((combined > 0) & (acute == 0)))