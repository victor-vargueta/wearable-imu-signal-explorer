import numpy as np
from scipy.signal import find_peaks

from imu_explorer.peaks import enforce_min_gap, find_candidates
from imu_explorer.validation import agreement

HEIGHT_THRESHOLD = 40.0
MIN_GAP = 50
BASE = 9.8


def make_signal(spikes, length=1200, half_width=0):
    x = np.full(length, BASE, dtype=np.float64)
    for position, height in spikes:
        shoulder = BASE + (height - BASE) * 0.5
        x[position - half_width - 1] = shoulder
        x[position + half_width + 1] = shoulder
        x[position - half_width:position + half_width + 1] = height
    return x


def detect_mine(x):
    candidates = np.asarray(find_candidates(x, HEIGHT_THRESHOLD), dtype=np.int64)
    if candidates.size == 0:
        return candidates
    return np.sort(np.asarray(enforce_min_gap(x, candidates, MIN_GAP), dtype=np.int64))


def detect_reference(x):
    peaks, _ = find_peaks(x, height=HEIGHT_THRESHOLD, distance=MIN_GAP)
    return peaks.astype(np.int64)


def test_evenly_spaced_spikes_match_exactly():
    spikes = [(100 + 100 * k, 60.0) for k in range(9)]
    x = make_signal(spikes)
    mine = detect_mine(x)
    reference = detect_reference(x)
    assert len(mine) == 9
    assert np.array_equal(mine, reference)


def test_close_spikes_keep_only_the_taller():
    x = make_signal([(300, 60.0), (330, 70.0), (700, 60.0)])
    mine = detect_mine(x)
    reference = detect_reference(x)
    assert mine.tolist() == [330, 700]
    assert np.array_equal(mine, reference)


def test_spikes_below_height_are_ignored():
    x = make_signal([(300, 35.0), (600, 36.0)])
    assert detect_mine(x).size == 0
    assert detect_reference(x).size == 0


def test_saturated_plateau_matches_within_tolerance():
    x = make_signal([(300, 60.0)], half_width=1)
    mine = detect_mine(x)
    reference = detect_reference(x)
    result = agreement(mine, reference, 2)
    assert result["n_mine"] == 1
    assert result["n_reference"] == 1
    assert result["mine_matched"] == 1
    assert result["reference_matched"] == 1


def test_gap_of_exactly_min_gap_keeps_both():
    x = make_signal([(300, 60.0), (350, 60.0)])
    mine = detect_mine(x)
    reference = detect_reference(x)
    assert mine.tolist() == [300, 350]
    assert np.array_equal(mine, reference)
