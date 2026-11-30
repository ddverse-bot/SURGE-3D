import pandas as pd
from surge3d.sensitivity import DEFAULT, GROUP_VALUES, make_latex, make_variants, vname


def test_variant_grid_matches_notebook():
    v = make_variants(list(GROUP_VALUES))
    assert len(v) == 12                                   # default counted once
    assert vname(DEFAULT) == "lam10_tube2_K1024_q0.95_w10" and vname(DEFAULT) in v
    assert {x["warm"] for x in v.values()} == {10, 25, 40}


def test_latex_marks_default_bold():
    tbl = pd.DataFrame([dict(group="lambda", value=10.0, is_default=True, dice_liver=0.9, hd95_liver=5.0, ece_liver=0.01,
                             viol_rate_liver_area=0.2),
                        dict(group="lambda", value=1.0, is_default=False, dice_liver=0.8, hd95_liver=6.0, ece_liver=0.02,
                             viol_rate_liver_area=0.3)])
    tex = make_latex(tbl, ["lambda"], "liver")
    assert "\\textbf{0.900}" in tex and "\\multirow{2}" in tex and tex.count("\\midrule") == 1