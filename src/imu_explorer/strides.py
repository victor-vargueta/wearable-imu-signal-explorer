import numpy as np
import pandas as pd

from .constants import HEIGHT, MAX_LEN, MIN_GAP, MIN_LEN, SAMPLE_RATE_HZ
from .peaks import enforce_min_gap, find_candidates


def add_ankle_magnitude(clean):
    """Return a copy of clean with an ankle_mag column (NaN if any axis is NaN)."""
    out = clean.copy()
    out["ankle_mag"] = np.sqrt(
        (out[["ankle_acc16_x", "ankle_acc16_y", "ankle_acc16_z"]] ** 2).sum(
            axis=1, skipna=False
        )
    )
    return out


def segment_strides(peaks, min_len=MIN_LEN, max_len=MAX_LEN):
    """Turn sorted strike indices into (start, end) stride boundaries.

    Each stride runs from one strike up to, but not including, the next.
    Pairs outside [min_len, max_len] samples are dropped. A too long pair
    usually means a missed strike or a pause, and would merge two strides.
    """
    peaks = np.asarray(peaks)
    pairs = np.column_stack((peaks[:-1], peaks[1:]))
    lengths = pairs[:, 1] - pairs[:, 0]
    keep = (lengths >= min_len) & (lengths <= max_len)
    return pairs[keep]


def normalize_stride(x, start, end, n=100):
    """Resample one stride to n points so strides of different length overlay."""
    seg = np.asarray(x[start:end], dtype=float)
    old_pos = np.arange(len(seg))
    new_pos = np.linspace(0, len(seg) - 1, n)
    return np.interp(new_pos, old_pos, seg)


def detect_strides(clean, height=HEIGHT, min_gap=MIN_GAP, min_len=MIN_LEN, max_len=MAX_LEN):
    """Run candidates, min gap and stride segmentation on each continuous segment.

    Returns (stride_df, n_peaks). stride_df has one row per stride with the
    segment id, activity, and start/end positions inside that segment.
    n_peaks maps activityID to the number of peaks kept after the min gap rule.
    If clean has no ankle_mag column it is computed here (clean is not modified).
    """
    if "ankle_mag" not in clean.columns:
        clean = add_ankle_magnitude(clean)
    rows = []
    n_peaks = {}
    for seg_id, seg in clean.groupby("segment"):
        act = seg["activityID"].iloc[0]
        x = seg["ankle_mag"].to_numpy()
        cand = find_candidates(x, height)
        peaks = enforce_min_gap(x, cand, min_gap)
        n_peaks[act] = n_peaks.get(act, 0) + len(peaks)
        if len(peaks) < 2:
            continue
        for s, e in segment_strides(peaks, min_len, max_len):
            rows.append((seg_id, act, s, e))
    stride_df = pd.DataFrame(rows, columns=["segment", "activityID", "start", "end"])
    return stride_df, n_peaks


def stride_summary(clean, height=HEIGHT, min_gap=MIN_GAP, min_len=MIN_LEN, max_len=MAX_LEN):
    """Detect strides on every segment and summarize per activity."""
    stride_df, n_peaks = detect_strides(clean, height, min_gap, min_len, max_len)
    stride_df["length"] = stride_df["end"] - stride_df["start"]

    minutes = clean.groupby("activityID").size() / SAMPLE_RATE_HZ / 60
    g = stride_df.groupby("activityID")["length"]
    summary = pd.DataFrame({
        "minutes": minutes.round(1),
        "peaks": pd.Series(n_peaks),
        "strides": g.size(),
        "mean_len": g.mean().round(1),
        "std_len": g.std().round(1),
    })
    summary[["peaks", "strides"]] = summary[["peaks", "strides"]].fillna(0).astype(int)
    summary["strides_per_min"] = (summary["strides"] / summary["minutes"]).round(1)
    return stride_df, summary
