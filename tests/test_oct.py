import numpy as np
import pandas as pd
from surge3d.oct_data import digits_of, patient_split
from surge3d.oct_smoke import run_oct_smoke


def test_digits_and_patient_split_never_split_a_patient():
    assert digits_of("AMD0101") == "0101"
    rows = [dict(id=f"AMD_{p:02d}{k:02d}", patient=f"AMD_{p:02d}", lesion_vox_orig=1000 * p + k) for p in range(1, 9) for k in (1, 2)]
    s = patient_split(pd.DataFrame(rows), (10, 2, 4), seed=0, n_iter=200)
    allp = s["train"] + s["val"] + s["test"]
    assert len(allp) == len(set(allp)) == 8


def test_oct_end_to_end_smoke():
    assert run_oct_smoke()
