from surge3d.baselines import fold_names, make_folds, run_baselines_smoke


def test_folds_are_disjoint_and_share_the_test_set():
    split = dict(train=[f"liver_{i}" for i in range(105)], val=[f"liver_{i}" for i in range(105, 118)], test=[f"liver_{i}" for i in range(118, 131)])
    folds, test = make_folds(split, "cv5")
    assert list(folds) == fold_names("cv5") and len(test) == 13
    for tr, va in folds.values():
        assert not set(tr) & set(va) and not (set(tr) | set(va)) & set(test) and len(tr) + len(va) == 118
    assert sorted(sum([v[1] for v in folds.values()], [])) == sorted(split["train"] + split["val"])   # every volume validated once


def test_baselines_end_to_end_smoke():
    assert run_baselines_smoke()
