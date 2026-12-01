from surge3d.ablations import ABL, make_variants, run_ablations_smoke


def test_variant_grid_matches_notebook():
    V = make_variants(ABL)
    assert len(V) == 13 and V["full"]["radii_idx"] == (0, 1, 2) and V["single_scale"]["radii_idx"] == (1,)
    assert V["geodesic"]["dist"] == "geo" and V["geodesic"]["K"] == 512 and V["plain_entropy"]["lam"] == 0.1
    assert {V[b]["beta"] for b in ("beta0", "beta1", "beta2")} == {0.0, 1.0, 2.0}


def test_ablations_end_to_end_smoke():
    assert run_ablations_smoke()
