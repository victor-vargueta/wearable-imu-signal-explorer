import numpy as np
import pandas as pd

from imu_explorer import SIGNAL_COLS, drop_transient, fill_short_gaps

ANKLE_COLS = [c for c in SIGNAL_COLS if c.startswith("ankle")]


def _frame(n=30, activity=1):
    """Synthetic frame with a linear ramp in every signal column."""
    data = {
        "timestamp": np.round(np.arange(n) * 0.01, 2),
        "activityID": np.full(n, activity),
    }
    for col in SIGNAL_COLS:
        data[col] = np.arange(n, dtype=float)
    return pd.DataFrame(data)


def _blank(df, rows, cols=ANKLE_COLS):
    df.loc[rows, cols] = np.nan
    return df


def test_short_gap_is_linearly_interpolated():
    df = _blank(_frame(), [10, 11, 12])
    out = fill_short_gaps(df, max_gap=5)
    for col in ANKLE_COLS:
        np.testing.assert_allclose(out.loc[[10, 11, 12], col], [10.0, 11.0, 12.0])
    assert not out[SIGNAL_COLS].isna().any().any()


def test_long_gap_stays_nan():
    rows = list(range(10, 16))
    df = _blank(_frame(), rows)
    out = fill_short_gaps(df, max_gap=5)
    assert out.loc[rows, ANKLE_COLS].isna().all().all()
    assert out[ANKLE_COLS].isna().sum().sum() == 6 * len(ANKLE_COLS)


def test_gap_not_filled_across_activity_change():
    df = pd.concat([_frame(20, activity=1), _frame(20, activity=2)], ignore_index=True)
    df["timestamp"] = np.round(np.arange(len(df)) * 0.01, 2)
    _blank(df, [18, 19, 20, 21])
    out = fill_short_gaps(df, max_gap=5)
    assert out["segment"].nunique() == 2
    assert out.loc[[18, 19, 20, 21], ANKLE_COLS].isna().all().all()


def test_gap_not_filled_across_timestamp_jump():
    df = _frame(40)
    df.loc[20:, "timestamp"] += 1.0
    _blank(df, [18, 19, 20, 21])
    out = fill_short_gaps(df, max_gap=5)
    assert out["segment"].nunique() == 2
    assert out.loc[[18, 19, 20, 21], ANKLE_COLS].isna().all().all()


def test_drop_transient_removes_zero_and_selects_columns():
    df = pd.concat([_frame(5, activity=0), _frame(5, activity=3)], ignore_index=True)
    df["heart_rate"] = 80.0
    df["hand_temp"] = 30.0
    out = drop_transient(df)
    assert list(out.columns) == ["timestamp", "activityID"] + SIGNAL_COLS
    assert (out["activityID"] != 0).all()
    assert len(out) == 5
    assert list(out.index) == list(range(5))


def test_fill_short_gaps_ignores_ankle_mag_and_does_not_mutate_input():
    df = _blank(_frame(), [10, 11, 12])
    df["ankle_mag"] = np.arange(len(df), dtype=float)
    df.loc[[10, 11, 12], "ankle_mag"] = np.nan
    before = df.copy()
    out = fill_short_gaps(df, max_gap=5)
    assert out.loc[[10, 11, 12], "ankle_mag"].isna().all()
    assert not out[ANKLE_COLS].isna().any().any()
    pd.testing.assert_frame_equal(df, before)
    assert "segment" not in df.columns
