"""Per window feature extraction for the IMU windows built by make_windows.

Input is X with shape (n_windows, n_samples, 18), the channel order of SIGNAL_COLS.
Output is a float64 matrix with N_FEATURES columns in the order of FEATURE_NAMES.

Feature groups, in column order:

1. Per channel statistics for all 18 channels: mean, std, min, max (72 columns,
   channel major, so the four statistics of one channel sit side by side).
2. Per sensor acceleration magnitude, built from the three acc16 channels of the
   hand, chest and ankle: mean, std, max (9 columns).
3. Per sensor frequency features from numpy rfft of the acceleration magnitude
   with its mean removed: dominant frequency in Hz and total spectral energy
   (6 columns). The DC bin is ignored. Energy is the sum of the squared rfft
   amplitudes over the non DC bins divided by the window length. A window with
   no spectral content above SPECTRUM_FLOOR (a constant signal) gets dominant
   frequency 0.0.
4. Ankle strike features from the window's own ankle acceleration magnitude,
   using find_candidates with height and then enforce_min_gap with min_gap (5
   columns): number of strikes, mean strike interval in seconds, std of strike
   intervals in seconds, mean strike height, and ankle_has_strikes.

Missing value policy for the strike features: there is never a NaN in the output.
With 0 strikes every strike feature is 0.0. With exactly 1 strike no interval
exists, so the interval mean and std are 0.0, the mean strike height is that
strike's height, and ankle_has_strikes is 0.0. ankle_has_strikes is 1.0 only when
there are at least 2 strikes, which is exactly when the intervals are defined.
Because 0.0 is also a legal interval value for std, models should read the flag
together with the interval columns.

The strike thresholds are fixed constants and are never tuned with labels.
"""

import numpy as np
import pandas as pd

from .constants import HEIGHT, LOCATIONS, MIN_GAP, SAMPLE_RATE_HZ, SIGNAL_COLS
from .peaks import enforce_min_gap, find_candidates

CHANNELS_PER_LOCATION = 6
CHANNEL_STATS = ("mean", "std", "min", "max")
MAGNITUDE_STATS = ("mag_mean", "mag_std", "mag_max")
SPECTRAL_STATS = ("dom_freq_hz", "spec_energy")
STRIKE_FEATURE_NAMES = (
    "ankle_n_strikes",
    "ankle_strike_interval_mean_s",
    "ankle_strike_interval_std_s",
    "ankle_strike_height_mean",
    "ankle_has_strikes",
)
SPECTRUM_FLOOR = 1e-12
MIN_SAMPLES = 4
ANKLE_INDEX = LOCATIONS.index("ankle")

if len(SIGNAL_COLS) != CHANNELS_PER_LOCATION * len(LOCATIONS):
    raise ValueError("SIGNAL_COLS must hold 6 channels per location")


def _build_feature_names():
    names = []
    for col in SIGNAL_COLS:
        for stat in CHANNEL_STATS:
            names.append(f"{col}_{stat}")
    for loc in LOCATIONS:
        for stat in MAGNITUDE_STATS:
            names.append(f"{loc}_{stat}")
    for loc in LOCATIONS:
        for stat in SPECTRAL_STATS:
            names.append(f"{loc}_{stat}")
    names.extend(STRIKE_FEATURE_NAMES)
    return tuple(names)


FEATURE_NAMES = _build_feature_names()
N_FEATURES = len(FEATURE_NAMES)


def feature_names():
    """Return the feature column names as a new list, in matrix column order."""
    return list(FEATURE_NAMES)


def acceleration_magnitudes(X):
    """Return an array of shape (n_windows, n_samples, n_locations).

    Entry [w, t, k] is the Euclidean norm of the three acc16 channels of location
    k (order of LOCATIONS) at sample t of window w.
    """
    mags = np.empty((X.shape[0], X.shape[1], len(LOCATIONS)), dtype=np.float64)
    for k in range(len(LOCATIONS)):
        start = k * CHANNELS_PER_LOCATION
        acc = X[:, :, start:start + 3]
        mags[:, :, k] = np.sqrt(np.sum(acc * acc, axis=2))
    return mags


def channel_stats(X):
    """Return mean, std, min, max of every channel, shape (n_windows, 72)."""
    stacked = np.stack(
        [X.mean(axis=1), X.std(axis=1), X.min(axis=1), X.max(axis=1)], axis=2
    )
    return stacked.reshape(X.shape[0], -1)


def magnitude_stats(mags):
    """Return mean, std, max of each sensor magnitude, shape (n_windows, 9)."""
    stacked = np.stack(
        [mags.mean(axis=1), mags.std(axis=1), mags.max(axis=1)], axis=2
    )
    return stacked.reshape(mags.shape[0], -1)


def spectral_features(mags, sample_rate=SAMPLE_RATE_HZ):
    """Return dominant frequency in Hz and spectral energy per sensor, shape (n_windows, 6).

    The mean of each magnitude signal is removed, rfft is taken along time, and
    the DC bin is dropped before the dominant bin and the energy are computed.
    The frequency resolution is sample_rate divided by the window length.
    """
    n_windows, n_samples, n_sensors = mags.shape
    centered = mags - mags.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(centered, axis=1)
    power = spectrum.real ** 2 + spectrum.imag ** 2
    power = power[:, 1:, :]
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)[1:]
    best = np.argmax(power, axis=1)
    best_power = np.take_along_axis(power, best[:, None, :], axis=1)[:, 0, :]
    dominant = np.where(best_power > SPECTRUM_FLOOR, freqs[best], 0.0)
    energy = power.sum(axis=1) / n_samples
    stacked = np.stack([dominant, energy], axis=2)
    return stacked.reshape(n_windows, -1)


def strike_features(ankle_mag, sample_rate=SAMPLE_RATE_HZ, height=HEIGHT, min_gap=MIN_GAP):
    """Return the five strike features of one ankle magnitude window as a tuple of floats.

    Order: n_strikes, interval mean in seconds, interval std in seconds, mean
    strike height, has_strikes flag. See the module docstring for the policy
    used when fewer than 2 strikes are found.
    """
    peaks = np.asarray(find_candidates(ankle_mag, height), dtype=np.int64)
    if peaks.size > 0:
        kept = enforce_min_gap(ankle_mag, peaks, min_gap)
        peaks = np.sort(np.asarray(kept, dtype=np.int64))
    n_strikes = int(peaks.size)
    if n_strikes == 0:
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    mean_height = float(ankle_mag[peaks].mean())
    if n_strikes == 1:
        return (1.0, 0.0, 0.0, mean_height, 0.0)
    intervals = np.diff(peaks) / sample_rate
    return (float(n_strikes), float(intervals.mean()), float(intervals.std()), mean_height, 1.0)


def build_features(X, sample_rate=SAMPLE_RATE_HZ, height=HEIGHT, min_gap=MIN_GAP):
    """Turn windows X of shape (n_windows, n_samples, 18) into a float64 matrix.

    The result has shape (n_windows, N_FEATURES) with columns in FEATURE_NAMES
    order. An empty X gives an empty matrix with N_FEATURES columns. Raises
    ValueError if X is not 3 dimensional, does not have 18 channels, has fewer
    than MIN_SAMPLES samples per window, or contains NaN or infinite values.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3:
        raise ValueError("X must have shape (n_windows, n_samples, n_channels)")
    if X.shape[2] != len(SIGNAL_COLS):
        raise ValueError(f"X must have {len(SIGNAL_COLS)} channels, got {X.shape[2]}")
    if X.shape[1] < MIN_SAMPLES:
        raise ValueError(f"windows must have at least {MIN_SAMPLES} samples")
    if not np.isfinite(X).all():
        raise ValueError("X must not contain NaN or infinite values")
    if X.shape[0] == 0:
        return np.empty((0, N_FEATURES), dtype=np.float64)
    mags = acceleration_magnitudes(X)
    ankle = mags[:, :, ANKLE_INDEX]
    strikes = np.array(
        [strike_features(ankle[i], sample_rate, height, min_gap) for i in range(X.shape[0])],
        dtype=np.float64,
    )
    features = np.hstack(
        [channel_stats(X), magnitude_stats(mags), spectral_features(mags, sample_rate), strikes]
    )
    return features


def build_feature_frame(X, sample_rate=SAMPLE_RATE_HZ, height=HEIGHT, min_gap=MIN_GAP):
    """Return build_features(X) as a DataFrame whose columns are FEATURE_NAMES."""
    features = build_features(X, sample_rate, height, min_gap)
    return pd.DataFrame(features, columns=list(FEATURE_NAMES))
