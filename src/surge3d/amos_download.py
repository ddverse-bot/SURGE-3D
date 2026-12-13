"""AMOS22 download helpers. The official archive amos22.zip is ~24 GB (Zenodo), so by default we fetch only a
few labelled CT / MRI cases using HTTP range requests (remotezip) instead of the whole file.
"""
import os
import re
import subprocess
from tqdm import tqdm
from pathlib import Path

from .config import AMOS_FIRST_MRI_ID

AMOS_URL = os.environ.get("AMOS_URL", "https://zenodo.org/records/7262581/files/amos22.zip?download=1")


def _labelled(names):
    """Pair imagesTr/imagesVa members with labelsTr/labelsVa members -> {id: (img_member, lab_member)}."""
    imgs, labs = {}, {}
    for n in names:
        m = re.search(r"(images|labels)(Tr|Va)/(amos_\d+)\.nii\.gz$", n)
        if m:
            (imgs if m.group(1) == "images" else labs)[m.group(3)] = n
    return {i: (imgs[i], labs[i]) for i in sorted(imgs) if i in labs}



def download_subset(out_dir, n_ct=5, n_mri=5):
    from remotezip import RemoteZip

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with RemoteZip(AMOS_URL) as z:
        pairs = _labelled(z.namelist())

        ct = [
            i for i in pairs
            if int(i.split("_")[1]) < AMOS_FIRST_MRI_ID
        ][:n_ct]

        mri = [
            i for i in pairs
            if int(i.split("_")[1]) >= AMOS_FIRST_MRI_ID
        ][:n_mri]

        selected = ct + mri
        members = [
            member
            for cid in selected
            for member in pairs[cid]
        ]

        total_bytes = sum(
            z.getinfo(member).file_size
            for member in members
        )

        print(
            f"Fetching {len(ct)} CT + {len(mri)} MRI "
            f"labelled cases -> {out_dir}"
        )

        with tqdm(
            total=total_bytes,
            desc="Downloading AMOS",
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
        ) as progress:

            for member in members:
                target = out_dir / member
                target.parent.mkdir(parents=True, exist_ok=True)

                with z.open(member) as source, open(target, "wb") as dest:
                    while True:
                        chunk = source.read(1024 * 1024)
                        if not chunk:
                            break

                        dest.write(chunk)
                        progress.update(len(chunk))

    print("AMOS download complete!")


def download_full(out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    zp = out_dir / "amos22.zip"
    subprocess.run(["wget", "-c", "-O", str(zp), AMOS_URL], check=True)
    subprocess.run(["unzip", "-q", "-n", str(zp), "amos22/imagesTr/*", "amos22/imagesVa/*",
                    "amos22/labelsTr/*", "amos22/labelsVa/*", "-d", str(out_dir)], check=True)
    zp.unlink(missing_ok=True)
