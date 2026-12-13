
from pathlib import Path
import csv
import subprocess
import sys

ROOT = Path(r"D:\SURGE-3D-data\OpenNeuro_ds004889")
CSV_FILE = ROOT / "selected_20_subjects.csv"

DATASET = "ds004889"
VERSION = "1.1.2"

with open(CSV_FILE, newline="") as f:
    subjects = [row["subject"] for row in csv.DictReader(f)]

print(f"Downloading MRI data for {len(subjects)} participants")

for i, subject in enumerate(subjects, 1):
    print(f"\n[{i}/{len(subjects)}] Downloading {subject}")

    patterns = [
        f"{subject}/dwi/{subject}_rec-TRACE_dwi.nii.gz",
        f"{subject}/dwi/{subject}_rec-ADC_dwi.nii.gz",
    ]

    cmd = [
        sys.executable, "-m", "openneuro",
        "download",
        f"--dataset={DATASET}",
        f"--tag={VERSION}",
        f"--target-dir={ROOT}",
    ]

    for pattern in patterns:
        cmd.append(f"--include={pattern}")

    cmd.append("--max-concurrent-downloads=2")

    result = subprocess.run(cmd)

    if result.returncode != 0:
        print(f"WARNING: Download failed for {subject}")
        print("You can rerun this script to retry.")

print("\nDownload process completed.")
