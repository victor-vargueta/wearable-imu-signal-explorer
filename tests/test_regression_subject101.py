from pathlib import Path

import numpy as np
import pytest

from imu_explorer import (
    add_ankle_magnitude,
    clean_subject,
    enforce_min_gap,
    find_candidates,
    load_subject,
    make_windows,
    segment_strides,
    stride_summary,
)

DATA_FILE = (
    Path(__file__).resolve().parents[1]
    / "data" / "pamap2" / "PAMAP2_Dataset" / "Protocol" / "subject101.dat"
)

if not DATA_FILE.exists():
    pytest.skip(
        f"PAMAP2 data not found at {DATA_FILE}, skipping subject 101 regression tests",
        allow_module_level=True,
    )


@pytest.fixture(scope="module")
def raw():
    return load_subject(DATA_FILE)


@pytest.fixture(scope="module")
def clean(raw):
    return clean_subject(raw)


@pytest.fixture(scope="module")
def walking_slice(clean):
    mag = add_ankle_magnitude(clean)
    return mag[mag["activityID"] == 4].iloc[1000:2000]["ankle_mag"].to_numpy()


WALK_PEAKS = [92, 209, 329, 445, 562, 679, 794, 912]


def test_raw_shape(raw):
    assert raw.shape == (376417, 54)


def test_cleaned_shape(clean):
    assert clean.shape == (249957, 21)


def test_remaining_nan_counts(clean):
    assert clean["hand_acc16_x"].isna().sum() == 70
    assert clean["chest_acc16_x"].isna().sum() == 12
    assert clean["ankle_acc16_x"].isna().sum() == 124


def test_windows(clean):
    X, y = make_windows(clean)
    assert X.shape == (947, 500, 18)
    assert not np.isnan(X).any()
    labels, counts = np.unique(y, return_counts=True)
    assert dict(zip(labels.tolist(), counts.tolist())) == {
        1: 107, 2: 92, 3: 73, 4: 84, 5: 78, 6: 93,
        7: 80, 12: 61, 13: 56, 16: 90, 17: 88, 24: 45,
    }


def test_walking_slice_peaks_and_strides(walking_slice):
    x = walking_slice
    cand = find_candidates(x, 60)
    peaks = enforce_min_gap(x, cand, 50)
    assert peaks.tolist() == WALK_PEAKS
    strides = segment_strides(peaks)
    assert (strides[:, 1] - strides[:, 0]).tolist() == [117, 120, 116, 117, 117, 115, 118]


def test_walking_slice_low_threshold(walking_slice):
    x = walking_slice
    cand = find_candidates(x, 30)
    assert len(cand) == 34
    assert enforce_min_gap(x, cand, 50).tolist() == WALK_PEAKS


EXPECTED_SUMMARY = {
    4: (175, 174, 118.4, 2.6),
    5: (244, 243, 81.4, 2.0),
    7: (150, 149, 121.6, 2.2),
    12: (91, 78, 125.1, 17.0),
    13: (55, 31, 123.6, 36.5),
    24: (119, 116, 94.6, 13.3),
}


def test_stride_summary(clean):
    _, summary = stride_summary(clean)
    for act, (peaks, strides, mean_len, std_len) in EXPECTED_SUMMARY.items():
        row = summary.loc[act]
        assert row["peaks"] == peaks, act
        assert row["strides"] == strides, act
        assert row["mean_len"] == pytest.approx(mean_len, abs=0.05), act
        assert row["std_len"] == pytest.approx(std_len, abs=0.05), act
    for act in (1, 2, 3, 17):
        assert summary.loc[act, "peaks"] == 0, act
        assert summary.loc[act, "strides"] == 0, act
    assert summary.loc[6, "peaks"] == 5
    assert summary.loc[6, "strides"] == 0
    assert summary.loc[16, "peaks"] == 7
    assert summary.loc[16, "strides"] == 1
