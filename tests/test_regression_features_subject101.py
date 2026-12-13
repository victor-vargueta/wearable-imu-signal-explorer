from pathlib import Path

import numpy as np
import pytest

from imu_explorer.cleaning import clean_subject
from imu_explorer.constants import HEIGHT, MIN_GAP, SAMPLE_RATE_HZ
from imu_explorer.features import FEATURE_NAMES, N_FEATURES, build_feature_frame, build_features
from imu_explorer.loading import load_subject
from imu_explorer.peaks import enforce_min_gap, find_candidates
from imu_explorer.windowing import make_windows

DATA_FILE = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "pamap2"
    / "PAMAP2_Dataset"
    / "Protocol"
    / "subject101.dat"
)

pytestmark = pytest.mark.skipif(not DATA_FILE.exists(), reason="subject 101 data is not available")


@pytest.fixture(scope="module")
def subject101():
    clean = clean_subject(load_subject(DATA_FILE))
    X, y = make_windows(clean)
    y = np.asarray(y)
    frame = build_feature_frame(X)
    return X, y, frame


def activity_mean(frame, y, activity, name):
    return float(frame.loc[y == activity, name].mean())


def test_shape_and_finite(subject101):
    X, y, frame = subject101
    assert X.shape == (947, 500, 18)
    assert frame.shape == (947, N_FEATURES)
    assert N_FEATURES == 92
    assert np.isfinite(frame.to_numpy()).all()
    assert len(y) == 947


def test_matrix_and_frame_agree(subject101):
    X, y, frame = subject101
    assert list(frame.columns) == list(FEATURE_NAMES)
    assert np.allclose(frame.to_numpy(), build_features(X))


@pytest.mark.parametrize("activity", [1, 2, 3, 17])
def test_static_activities_have_no_strikes(subject101, activity):
    X, y, frame = subject101
    rows = frame.loc[y == activity]
    assert len(rows) > 0
    assert (rows["ankle_n_strikes"] == 0.0).all()
    assert (rows["ankle_has_strikes"] == 0.0).all()
    assert (rows["ankle_strike_interval_mean_s"] == 0.0).all()


@pytest.mark.parametrize(
    "activity, strikes_low, strikes_high, interval_low, interval_high",
    [
        (4, 3.0, 5.0, 1.05, 1.35),
        (5, 4.8, 6.6, 0.72, 0.95),
        (7, 3.0, 4.6, 1.10, 1.40),
    ],
)
def test_periodic_activities_strike_summary(
    subject101, activity, strikes_low, strikes_high, interval_low, interval_high
):
    X, y, frame = subject101
    mean_strikes = activity_mean(frame, y, activity, "ankle_n_strikes")
    assert strikes_low <= mean_strikes <= strikes_high
    rows = frame.loc[(y == activity) & (frame["ankle_has_strikes"] == 1.0)]
    assert len(rows) > 0
    mean_interval = float(rows["ankle_strike_interval_mean_s"].mean())
    assert interval_low <= mean_interval <= interval_high


@pytest.mark.parametrize("activity", [6, 16])
def test_cycling_and_vacuum_rarely_strike(subject101, activity):
    X, y, frame = subject101
    assert activity_mean(frame, y, activity, "ankle_n_strikes") < 0.5


def test_has_strikes_flag_matches_count(subject101):
    X, y, frame = subject101
    expected = (frame["ankle_n_strikes"] >= 2.0).astype(float)
    assert (frame["ankle_has_strikes"] == expected).all()


def test_ankle_motion_separates_walking_from_lying(subject101):
    X, y, frame = subject101
    walking = activity_mean(frame, y, 4, "ankle_mag_std")
    lying = activity_mean(frame, y, 1, "ankle_mag_std")
    assert walking > 10.0 * lying


def test_first_walking_window_with_strikes_matches_detector(subject101):
    X, y, frame = subject101
    has_strikes = frame["ankle_has_strikes"].to_numpy() == 1.0
    i = int(np.flatnonzero((y == 4) & has_strikes)[0])
    assert i == 569
    acc = X[i, :, 12:15]
    mag = np.sqrt((acc ** 2).sum(axis=1))
    peaks = np.asarray(find_candidates(mag, HEIGHT), dtype=np.int64)
    kept = np.sort(np.asarray(enforce_min_gap(mag, peaks, MIN_GAP), dtype=np.int64))
    assert len(kept) == 3
    assert frame.loc[i, "ankle_n_strikes"] == float(len(kept))
    expected_interval = float(np.diff(kept).mean() / SAMPLE_RATE_HZ)
    assert np.isclose(frame.loc[i, "ankle_strike_interval_mean_s"], expected_interval)
    assert np.isclose(frame.loc[i, "ankle_strike_height_mean"], float(mag[kept].mean()))


FROZEN_ACTIVITY_MEANS = {
    1: (0.000, 0.000, 0.000, 0.238),
    2: (0.000, 0.000, 0.000, 0.186),
    3: (0.000, 0.000, 0.000, 0.098),
    4: (3.976, 1.113, 91.628, 10.356),
    5: (6.051, 0.792, 91.958, 14.201),
    6: (0.108, 0.030, 5.023, 3.618),
    7: (3.712, 1.125, 70.085, 8.290),
    12: (2.984, 1.292, 66.084, 7.969),
    13: (1.964, 1.167, 46.607, 6.351),
    16: (0.156, 0.019, 8.134, 2.025),
    17: (0.000, 0.000, 0.000, 0.237),
    24: (5.000, 0.891, 115.983, 15.640),
}

FROZEN_COLUMNS = (
    "ankle_n_strikes",
    "ankle_strike_interval_mean_s",
    "ankle_strike_height_mean",
    "ankle_mag_std",
)


@pytest.mark.parametrize("activity", sorted(FROZEN_ACTIVITY_MEANS))
def test_frozen_activity_means(subject101, activity):
    X, y, frame = subject101
    for name, expected in zip(FROZEN_COLUMNS, FROZEN_ACTIVITY_MEANS[activity]):
        actual = activity_mean(frame, y, activity, name)
        assert np.isclose(actual, expected, rtol=1e-2, atol=2e-3), (activity, name, actual, expected)
