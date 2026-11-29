"""AMOS22 download helpers. The official archive amos22.zip is ~24 GB (Zenodo), so by default we fetch only a
few labelled CT / MRI cases using HTTP range requests (remotezip) instead of the whole file.

Override the URL with $AMOS_URL if Zenodo asks you to request access to a given record version.
Respect the AMOS data usage agreement; never commit the data to git.
"""
import os
import re
import subprocess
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
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    with RemoteZip(AMOS_URL) as z:
        pairs = _labelled(z.namelist())
        ct = [i for i in pairs if int(i.split("_")[1]) < AMOS_FIRST_MRI_ID][:n_ct]
        mri = [i for i in pairs if int(i.split("_")[1]) >= AMOS_FIRST_MRI_ID][:n_mri]
        print(f"fetching {len(ct)} CT + {len(mri)} MRI labelled cases -> {out_dir}")
        for cid in ct + mri:
            for member in pairs[cid]:
                z.extract(member, out_dir)
    print("done")


def download_full(out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    zp = out_dir / "amos22.zip"
    subprocess.run(["wget", "-c", "-O", str(zp), AMOS_URL], check=True)
    subprocess.run(["unzip", "-q", "-n", str(zp), "amos22/imagesTr/*", "amos22/imagesVa/*",
                    "amos22/labelsTr/*", "amos22/labelsVa/*", "-d", str(out_dir)], check=True)
    zp.unlink(missing_ok=True)
