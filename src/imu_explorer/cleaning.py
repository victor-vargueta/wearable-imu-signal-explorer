import numpy as np

from .constants import LOCATIONS, MAX_GAP, SIGNAL_COLS


def drop_transient(df):
    """Drop activityID 0 and keep timestamp, activityID and the 18 signal columns."""
    out = df[df["activityID"] != 0]
    return out[["timestamp", "activityID"] + SIGNAL_COLS].reset_index(drop=True)


def fill_short_gaps(clean, max_gap=MAX_GAP):
    """Add a 'segment' column and linearly interpolate short NaN gaps.

    A new segment starts when the activity changes or the timestamp jumps by
    more than 15 ms. Gaps of max_gap samples or fewer are interpolated inside
    a segment only. Longer gaps are left as NaN. Rows are never dropped.
    A dropout takes out a whole IMU, so the run length is measured on the
    x axis of acc16 for each sensor and applied to all six signal columns.
    """
    clean = clean.copy()
    new_seg = (clean["activityID"] != clean["activityID"].shift()) | (
        clean["timestamp"].diff() > 0.015
    )
    clean["segment"] = new_seg.cumsum()
    for loc in LOCATIONS:
        cols = [c for c in SIGNAL_COLS if c.startswith(loc)]
        isnan = clean[f"{loc}_acc16_x"].isna()
        run_id = (new_seg | (isnan != isnan.shift())).cumsum()
        run_len = isnan.groupby(run_id).transform("size")
        too_long = isnan & (run_len > max_gap)
        clean[cols] = clean.groupby("segment")[cols].transform(
            lambda g: g.interpolate(limit_area="inside")
        )
        clean.loc[too_long, cols] = np.nan
    return clean


def clean_subject(df, max_gap=MAX_GAP):
    """Full cleaning for one raw subject frame: drop transient, fill short gaps."""
    return fill_short_gaps(drop_transient(df), max_gap)
