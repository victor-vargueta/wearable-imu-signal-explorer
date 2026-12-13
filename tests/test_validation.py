import numpy as np

from imu_explorer.validation import agreement, match_count


def test_match_count_identical_arrays():
    a = np.array([10, 110, 210])
    assert match_count(a, a, 2) == 3


def test_match_count_respects_tolerance():
    a = np.array([100])
    assert match_count(a, np.array([102]), 2) == 1
    assert match_count(a, np.array([103]), 2) == 0


def test_match_count_empty_inputs():
    full = np.array([10, 20])
    empty = np.array([], dtype=np.int64)
    assert match_count(empty, full, 2) == 0
    assert match_count(full, empty, 2) == 0


def test_match_count_accepts_unsorted_reference():
    a = np.array([10, 200])
    b = np.array([205, 12])
    assert match_count(a, b, 5) == 2


def test_agreement_counts_both_directions():
    mine = np.array([10, 100, 200])
    reference = np.array([10, 200])
    assert agreement(mine, reference, 2) == {
        "n_mine": 3,
        "n_reference": 2,
        "mine_matched": 2,
        "reference_matched": 2,
    }
