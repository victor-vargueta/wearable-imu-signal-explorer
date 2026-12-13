from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from imu_explorer.constants import HEIGHT, LOCATIONS, SAMPLE_RATE_HZ, SIGNAL_COLS
from imu_explorer.features import (
    FEATURE_NAMES,
    N_FEATURES,
    build_feature_frame,
    build_features,
    feature_names,
)

N_SAMPLES = 500
ANKLE_START = 12
ANKLE_Z = 14


def col(name):
    return FEATURE_NAMES.index(name)


def zeros(n_windows=1, n_samples=N_SAMPLES):
    return np.zeros((n_windows, n_samples, len(SIGNAL_COLS)), dtype=np.float64)


def ankle_spike_window(spikes, baseline=10.0, n_samples=N_SAMPLES):
    X = zeros(1, n_samples)
    X[0, :, ANKLE_Z] = baseline
    for index, value in spikes:
        X[0, index, ANKLE_Z] = value
    return X


def test_feature_count_and_names():
    assert N_FEATURES == 92
    assert len(FEATURE_NAMES) == N_FEATURES
    assert len(set(FEATURE_NAMES)) == N_FEATURES
    assert feature_names() == list(FEATURE_NAMES)
    assert feature_names() is not feature_names()


def test_output_shape_dtype_and_finite():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4, N_SAMPLES, len(SIGNAL_COLS)))
    F = build_features(X)
    assert F.shape == (4, N_FEATURES)
    assert F.dtype == np.float64
    assert np.isfinite(F).all()


def test_channel_stats_match_numpy():
    rng = np.random.default_rng(1)
    X = rng.normal(loc=2.0, scale=3.0, size=(3, N_SAMPLES, len(SIGNAL_COLS)))
    F = build_features(X)
    for j, name in enumerate(SIGNAL_COLS):
        assert np.allclose(F[:, col(f"{name}_mean")], X[:, :, j].mean(axis=1))
        assert np.allclose(F[:, col(f"{name}_std")], X[:, :, j].std(axis=1))
        assert np.allclose(F[:, col(f"{name}_min")], X[:, :, j].min(axis=1))
        assert np.allclose(F[:, col(f"{name}_max")], X[:, :, j].max(axis=1))


def test_magnitude_stats_match_numpy():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(3, N_SAMPLES, len(SIGNAL_COLS)))
    F = build_features(X)
    for k, loc in enumerate(LOCATIONS):
        acc = X[:, :, 6 * k:6 * k + 3]
        mag = np.sqrt((acc ** 2).sum(axis=2))
        assert np.allclose(F[:, col(f"{loc}_mag_mean")], mag.mean(axis=1))
        assert np.allclose(F[:, col(f"{loc}_mag_std")], mag.std(axis=1))
        assert np.allclose(F[:, col(f"{loc}_mag_max")], mag.max(axis=1))


def test_gyro_channels_do_not_enter_magnitude():
    X = zeros(1)
    X[0, :, 3:6] = 50.0
    F = build_features(X)
    assert F[0, col("hand_mag_mean")] == 0.0
    assert F[0, col("hand_mag_max")] == 0.0


def test_constant_window():
    X = np.full((2, N_SAMPLES, len(SIGNAL_COLS)), 3.0)
    F = build_features(X)
    expected_mag = np.sqrt(27.0)
    for name in SIGNAL_COLS:
        assert np.allclose(F[:, col(f"{name}_std")], 0.0)
        assert np.allclose(F[:, col(f"{name}_mean")], 3.0)
        assert np.allclose(F[:, col(f"{name}_min")], 3.0)
        assert np.allclose(F[:, col(f"{name}_max")], 3.0)
    for loc in LOCATIONS:
        assert np.allclose(F[:, col(f"{loc}_mag_mean")], expected_mag)
        assert np.allclose(F[:, col(f"{loc}_mag_std")], 0.0)
        assert np.all(F[:, col(f"{loc}_dom_freq_hz")] == 0.0)
        assert np.allclose(F[:, col(f"{loc}_spec_energy")], 0.0, atol=1e-9)
    assert np.all(F[:, col("ankle_n_strikes")] == 0.0)
    assert np.all(F[:, col("ankle_has_strikes")] == 0.0)
    assert np.isfinite(F).all()


@pytest.mark.parametrize("freq_hz", [1.0, 2.0, 5.0, 12.0])
def test_sine_dominant_frequency_and_energy(freq_hz):
    t = np.arange(N_SAMPLES) / SAMPLE_RATE_HZ
    X = zeros(1)
    X[0, :, ANKLE_Z] = 10.0 + np.sin(2.0 * np.pi * freq_hz * t)
    F = build_features(X)
    assert np.isclose(F[0, col("ankle_dom_freq_hz")], freq_hz)
    assert np.isclose(F[0, col("ankle_spec_energy")], 125.0)
    assert F[0, col("hand_dom_freq_hz")] == 0.0
    assert F[0, col("chest_dom_freq_hz")] == 0.0
    assert F[0, col("ankle_n_strikes")] == 0.0


def test_dominant_frequency_ignores_dc_offset():
    t = np.arange(N_SAMPLES) / SAMPLE_RATE_HZ
    X = zeros(1)
    X[0, :, ANKLE_Z] = 1000.0 + 0.5 * np.sin(2.0 * np.pi * 3.0 * t)
    F = build_features(X)
    assert np.isclose(F[0, col("ankle_dom_freq_hz")], 3.0)


def test_regular_spike_train_strike_features():
    spikes = [(50, 100.0), (150, 100.0), (250, 100.0), (350, 100.0), (450, 100.0)]
    F = build_features(ankle_spike_window(spikes))
    assert F[0, col("ankle_n_strikes")] == 5.0
    assert np.isclose(F[0, col("ankle_strike_interval_mean_s")], 1.0)
    assert np.isclose(F[0, col("ankle_strike_interval_std_s")], 0.0)
    assert np.isclose(F[0, col("ankle_strike_height_mean")], 100.0)
    assert F[0, col("ankle_has_strikes")] == 1.0


def test_irregular_spike_train_strike_features():
    spikes = [(40, 80.0), (140, 100.0), (290, 120.0), (440, 90.0)]
    F = build_features(ankle_spike_window(spikes))
    intervals = np.array([1.0, 1.5, 1.5])
    assert F[0, col("ankle_n_strikes")] == 4.0
    assert np.isclose(F[0, col("ankle_strike_interval_mean_s")], intervals.mean())
    assert np.isclose(F[0, col("ankle_strike_interval_std_s")], intervals.std())
    assert np.isclose(F[0, col("ankle_strike_height_mean")], 97.5)
    assert F[0, col("ankle_has_strikes")] == 1.0


def test_min_gap_keeps_tallest_of_close_spikes():
    spikes = [(100, 100.0), (120, 80.0), (300, 90.0)]
    F = build_features(ankle_spike_window(spikes))
    assert F[0, col("ankle_n_strikes")] == 2.0
    assert np.isclose(F[0, col("ankle_strike_interval_mean_s")], 2.0)
    assert np.isclose(F[0, col("ankle_strike_height_mean")], 95.0)


def test_single_strike_policy():
    F = build_features(ankle_spike_window([(200, 90.0)]))
    assert F[0, col("ankle_n_strikes")] == 1.0
    assert F[0, col("ankle_strike_interval_mean_s")] == 0.0
    assert F[0, col("ankle_strike_interval_std_s")] == 0.0
    assert np.isclose(F[0, col("ankle_strike_height_mean")], 90.0)
    assert F[0, col("ankle_has_strikes")] == 0.0
    assert np.isfinite(F).all()


def test_spikes_below_height_are_ignored():
    spikes = [(100, HEIGHT - 5.0), (300, HEIGHT - 5.0)]
    F = build_features(ankle_spike_window(spikes, baseline=5.0))
    assert F[0, col("ankle_n_strikes")] == 0.0
    assert F[0, col("ankle_has_strikes")] == 0.0


def test_hand_and_chest_spikes_do_not_count_as_strikes():
    X = zeros(1)
    X[0, 100, 2] = 200.0
    X[0, 300, 8] = 200.0
    F = build_features(X)
    assert F[0, col("ankle_n_strikes")] == 0.0


def test_windows_are_independent():
    spikes = [(50, 100.0), (150, 100.0), (250, 100.0)]
    both = np.concatenate([ankle_spike_window(spikes), zeros(1)], axis=0)
    F = build_features(both)
    assert F[0, col("ankle_n_strikes")] == 3.0
    assert F[1, col("ankle_n_strikes")] == 0.0
    assert np.allclose(F[0], build_features(both[:1])[0])
    assert np.allclose(F[1], build_features(both[1:])[0])


def test_empty_input():
    F = build_features(np.empty((0, N_SAMPLES, len(SIGNAL_COLS))))
    assert F.shape == (0, N_FEATURES)
    assert F.dtype == np.float64


def test_other_window_length_shape():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(2, 200, len(SIGNAL_COLS)))
    F = build_features(X)
    assert F.shape == (2, N_FEATURES)
    assert np.isfinite(F).all()


def test_float32_input_is_accepted():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(2, N_SAMPLES, len(SIGNAL_COLS))).astype(np.float32)
    F = build_features(X)
    assert F.dtype == np.float64
    assert F.shape == (2, N_FEATURES)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((3, N_SAMPLES)),
        np.zeros((3, N_SAMPLES, 17)),
        np.zeros((3, 2, len(SIGNAL_COLS))),
    ],
)
def test_bad_shapes_raise(bad):
    with pytest.raises(ValueError):
        build_features(bad)


def test_nan_and_inf_raise():
    X = zeros(2)
    X[1, 10, 3] = np.nan
    with pytest.raises(ValueError):
        build_features(X)
    X = zeros(2)
    X[0, 10, 3] = np.inf
    with pytest.raises(ValueError):
        build_features(X)


def test_build_feature_frame():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(3, N_SAMPLES, len(SIGNAL_COLS)))
    frame = build_feature_frame(X)
    assert isinstance(frame, pd.DataFrame)
    assert list(frame.columns) == list(FEATURE_NAMES)
    assert frame.shape == (3, N_FEATURES)
    assert np.allclose(frame.to_numpy(), build_features(X))


def test_no_scipy_import_in_src():
    src = Path(__file__).resolve().parents[1] / "src" / "imu_explorer"
    for path in src.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "import scipy" not in text, path.name
        assert "from scipy" not in text, path.name
