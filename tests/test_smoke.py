from surge3d.smoke import run_smoke


def test_end_to_end_smoke():
    """Synthetic NIfTI -> cache -> 2-epoch E2 training -> AMOS CT/MRI + MSD-test eval (+ your checkpoint, if present)."""
    assert run_smoke()
