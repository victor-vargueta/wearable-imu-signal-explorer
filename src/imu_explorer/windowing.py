import numpy as np

from .constants import SIGNAL_COLS, STEP, WINDOW


def make_windows(clean, window=WINDOW, step=STEP, signal_cols=SIGNAL_COLS):
    """Cut each continuous segment into fixed windows, skipping any window with a NaN.

    Returns X with shape (n_windows, window, n_signal_cols) and y with one
    activityID per window. Windows never cross a segment boundary.
    """
    signal_cols = list(signal_cols)
    X_list, y_list = [], []
    for seg_id, seg in clean.groupby("segment"):
        for start in range(0, len(seg) - window + 1, step):
            arr = seg.iloc[start:start + window][signal_cols].to_numpy()
            if np.isnan(arr).any():
                continue
            X_list.append(arr)
            y_list.append(seg["activityID"].iloc[0])
    if not X_list:
        return np.empty((0, window, len(signal_cols))), np.array([])
    return np.stack(X_list), np.array(y_list)
