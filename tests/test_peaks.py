import numpy as np

from imu_explorer import enforce_min_gap, find_candidates


def test_find_candidates_single_peak():
    x = np.array([0, 1, 5, 2, 0], dtype=float)
    np.testing.assert_array_equal(find_candidates(x, 3), [2])


def test_find_candidates_flat_top_counts_once_at_left_edge():
    x = np.array([0, 1, 7, 7, 7, 2, 0], dtype=float)
    np.testing.assert_array_equal(find_candidates(x, 3), [2])


def test_find_candidates_nan_neighbors_never_peak():
    x = np.array([0, np.nan, 5, np.nan, 0, 6, np.nan, 1], dtype=float)
    result = find_candidates(x, 0)
    assert 2 not in result
    assert 5 not in result
    assert len(result) == 0


def test_find_candidates_nan_sample_is_not_a_peak():
    x = np.array([0, 1, np.nan, 1, 0], dtype=float)
    assert len(find_candidates(x, 0)) == 0


def test_find_candidates_ignores_values_below_height():
    x = np.array([0, 2, 0, 9, 0, 3, 0], dtype=float)
    np.testing.assert_array_equal(find_candidates(x, 3), [3, 5])
    np.testing.assert_array_equal(find_candidates(x, 4), [3])


def test_find_candidates_returns_sorted_integer_array():
    x = np.array([0, 4, 0, 8, 0, 6, 0, 5, 0], dtype=float)
    result = find_candidates(x, 1)
    assert isinstance(result, np.ndarray)
    assert np.issubdtype(result.dtype, np.integer)
    np.testing.assert_array_equal(result, np.sort(result))
    np.testing.assert_array_equal(result, [1, 3, 5, 7])


def _two_peaks(first_height, second_height, distance, length=200):
    x = np.zeros(length)
    a, b = 50, 50 + distance
    x[a] = first_height
    x[b] = second_height
    return x, np.array([a, b])


def test_enforce_min_gap_taller_survives_when_first_is_taller():
    x, peaks = _two_peaks(10, 5, 20)
    np.testing.assert_array_equal(enforce_min_gap(x, peaks, 50), [peaks[0]])


def test_enforce_min_gap_taller_survives_when_second_is_taller():
    x, peaks = _two_peaks(5, 10, 20)
    np.testing.assert_array_equal(enforce_min_gap(x, peaks, 50), [peaks[1]])


def test_enforce_min_gap_exactly_min_gap_apart_both_survive():
    x, peaks = _two_peaks(10, 5, 50)
    np.testing.assert_array_equal(enforce_min_gap(x, peaks, 50), peaks)


def test_enforce_min_gap_one_less_than_min_gap_apart_keeps_one():
    x, peaks = _two_peaks(10, 5, 49)
    np.testing.assert_array_equal(enforce_min_gap(x, peaks, 50), [peaks[0]])


def test_enforce_min_gap_empty_input_returns_empty():
    x = np.zeros(10)
    result = enforce_min_gap(x, np.array([], dtype=int), 50)
    assert len(result) == 0


def test_enforce_min_gap_output_is_sorted():
    x = np.zeros(400)
    peaks = np.array([20, 100, 180, 260, 340])
    x[peaks] = [3, 9, 1, 7, 5]
    result = enforce_min_gap(x, peaks, 50)
    np.testing.assert_array_equal(result, peaks)
    np.testing.assert_array_equal(result, np.sort(result))
