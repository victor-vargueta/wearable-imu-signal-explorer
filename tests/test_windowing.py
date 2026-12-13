import numpy as np
import pandas as pd

from imu_explorer import SIGNAL_COLS, make_windows


def _segmented(lengths, activities=None):
    """Frame with a segment column, one block per entry in lengths."""
    if activities is None:
        activities = list(range(1, len(lengths) + 1))
    parts = []
    offset = 0
    for seg_id, (n, act) in enumerate(zip(lengths, activities), start=1):
        part = {"segment": np.full(n, seg_id), "activityID": np.full(n, act)}
        for col in SIGNAL_COLS:
            part[col] = np.arange(offset, offset + n, dtype=float)
        parts.append(pd.DataFrame(part))
        offset += n + 1000
    return pd.concat(parts, ignore_index=True)


def test_window_count_for_known_length():
    X, y = make_windows(_segmented([1000]), window=500, step=250)
    assert X.shape == (3, 500, 18)
    assert len(y) == 3


def test_window_with_nan_is_skipped():
    df = _segmented([1000])
    df.loc[100, SIGNAL_COLS[0]] = np.nan
    X, y = make_windows(df, window=500, step=250)
    assert X.shape[0] == 2
    assert not np.isnan(X).any()


def test_windows_never_cross_segment_boundary():
    df = _segmented([400, 400], activities=[1, 2])
    X, y = make_windows(df, window=300, step=100)
    assert X.shape[0] == 4
    for w in X:
        assert np.all(np.diff(w[:, 0]) == 1)
    np.testing.assert_array_equal(y, [1, 1, 2, 2])


def test_extra_ankle_mag_column_is_not_a_channel():
    df = _segmented([600])
    df["ankle_mag"] = 1.0
    X, y = make_windows(df, window=500, step=250)
    assert X.shape[2] == 18


def test_empty_result_shapes():
    X, y = make_windows(_segmented([100]), window=500, step=250)
    assert X.shape == (0, 500, 18)
    assert len(y) == 0
