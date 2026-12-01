from surge3d.pet_data import choose_subset, index_keys, parse_liver_id
from surge3d.pet_smoke import run_pet_smoke


def test_pet_index_and_label_helpers():
    pt, ct, org, common = index_keys(["a/PT_x/0001.nii.gz", "a/CT/0001.nii.gz", "a/Organs/0001.nii.gz", "a/CT/0002.nii.gz"])
    assert common == [1]
    assert parse_liver_id('{"1": "spleen", "8": "liver",}') == 8 and parse_liver_id("{}", 5) == 5
    assert len(choose_subset(list(range(100)), 30, 0)) == 30


def test_pet_end_to_end_smoke():
    assert run_pet_smoke()
