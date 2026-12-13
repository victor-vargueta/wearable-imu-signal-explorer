"""Real data agreement between the from scratch detector and scipy.signal.find_peaks.

For each subject and height, every cleaned segment of every activity is run
through both detectors on the ankle acceleration magnitude. The peak indices
must be exactly equal in every segment, and the total peak count per activity
must match the frozen values, zero counts included. Tests skip when the
subject file is not downloaded.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import find_peaks

from imu_explorer.cleaning import clean_subject
from imu_explorer.constants import MIN_GAP
from imu_explorer.dataset import subject_path
from imu_explorer.loading import load_subject
from imu_explorer.peaks import enforce_min_gap, find_candidates
from imu_explorer.strides import add_ankle_magnitude

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "pamap2" / "PAMAP2_Dataset" / "Protocol"

EXPECTED_COUNTS = {
    (101, 30): {1: 2, 2: 0, 3: 0, 4: 176, 5: 244, 6: 6, 7: 150, 12: 110, 13: 105, 16: 19, 17: 0, 24: 122},
    (101, 40): {1: 0, 2: 0, 3: 0, 4: 175, 5: 244, 6: 5, 7: 150, 12: 91, 13: 55, 16: 7, 17: 0, 24: 119},
    (104, 30): {1: 3, 2: 0, 3: 0, 4: 255, 5: 0, 6: 13, 7: 220, 12: 111, 13: 94, 16: 5, 17: 0},
    (104, 40): {1: 2, 2: 0, 3: 0, 4: 45, 5: 0, 6: 6, 7: 36, 12: 79, 13: 26, 16: 1, 17: 0},
    (108, 30): {1: 1, 2: 2, 3: 2, 4: 280, 5: 185, 6: 15, 7: 241, 12: 61, 13: 97, 16: 12, 17: 0, 24: 90},
    (108, 40): {1: 0, 2: 1, 3: 1, 4: 274, 5: 184, 6: 7, 7: 226, 12: 28, 13: 73, 16: 4, 17: 0, 24: 88},
}


@lru_cache(maxsize=None)
def cleaned_with_magnitude(subject):
    return add_ankle_magnitude(clean_subject(load_subject(subject_path(DATA_DIR, subject))))


def detect_mine(x, height):
    candidates = np.asarray(find_candidates(x, height), dtype=np.int64)
    if candidates.size == 0:
        return candidates
    return np.sort(np.asarray(enforce_min_gap(x, candidates, MIN_GAP), dtype=np.int64))


def detect_reference(x, height):
    peaks, _ = find_peaks(x, height=height, distance=MIN_GAP)
    return peaks.astype(np.int64)


@pytest.mark.parametrize("subject, height", sorted(EXPECTED_COUNTS))
def test_detectors_agree_on_every_segment(subject, height):
    if not subject_path(DATA_DIR, subject).exists():
        pytest.skip(f"PAMAP2 subject {subject} is not downloaded")
    clean = cleaned_with_magnitude(subject)
    totals = {int(activity): 0 for activity in clean["activityID"].unique()}
    for (activity, segment), part in clean.groupby(["activityID", "segment"]):
        x = part["ankle_mag"].to_numpy(dtype=np.float64)
        mine = detect_mine(x, height)
        reference = detect_reference(x, height)
        assert np.array_equal(mine, reference), (subject, height, int(activity), int(segment))
        totals[int(activity)] += int(len(mine))
    assert totals == EXPECTED_COUNTS[(subject, height)]
