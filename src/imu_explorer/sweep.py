"""Peak height sweep: strikes per minute for each activity at several heights.

This repeats the Phase 3 threshold sweep on any cleaned subject, so the chosen
HEIGHT can be rechecked on other subjects. A height is trustworthy for an
activity when the strikes per minute stay flat across neighboring heights.
The sweep only reads the signal. It never looks at labels to pick a height.
"""

import pandas as pd

from .constants import MIN_GAP, SAMPLE_RATE_HZ
from .strides import add_ankle_magnitude, detect_strides

SWEEP_HEIGHTS = (30, 35, 40, 45, 50, 60)


def height_sweep(clean, heights=SWEEP_HEIGHTS, min_gap=MIN_GAP):
    """Return a DataFrame of strikes per minute, one row per activityID, one column per height.

    Strikes are the peaks kept after the min gap rule, divided by the minutes
    of cleaned data of that activity. Activities with no peaks get 0.0.
    """
    clean = add_ankle_magnitude(clean)
    minutes = clean.groupby("activityID").size() / SAMPLE_RATE_HZ / 60
    columns = {}
    for height in heights:
        _, n_peaks = detect_strides(clean, height=height, min_gap=min_gap)
        counts = pd.Series(n_peaks, dtype=float).reindex(minutes.index).fillna(0.0)
        columns[height] = counts / minutes
    table = pd.DataFrame(columns).round(1)
    table.index.name = "activityID"
    table.columns.name = "height"
    return table
