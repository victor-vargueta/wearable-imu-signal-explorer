import numpy as np


def find_candidates(x, height):
    """Return indices of candidate peaks in a 1D array.

    Sample i is a candidate if:
      x[i] > x[i-1]    strict on the left
      x[i] >= x[i+1]   not strict on the right
      x[i] >= height
    A flat saturated top is counted once, at its left edge.
    Comparisons with NaN are always False, so NaN samples never become peaks.
    """
    x = np.asarray(x, dtype=float)
    left = x[:-2]
    mid = x[1:-1]
    right = x[2:]
    mask = (mid > left) & (mid >= right) & (mid >= height)
    return np.where(mask)[0] + 1


def enforce_min_gap(x, peaks, min_gap):
    """Keep the taller peak whenever two candidates are closer than min_gap samples.

    Tallest first greedy: a kept peak suppresses all candidates within
    min_gap samples of it. Returns the surviving indices, in sorted order.
    """
    x = np.asarray(x, dtype=float)
    peaks = np.asarray(peaks)
    order = np.argsort(x[peaks])[::-1]
    suppressed = np.zeros(len(peaks), dtype=bool)
    for k in order:
        if suppressed[k]:
            continue
        close = np.abs(peaks - peaks[k]) < min_gap
        suppressed |= close
        suppressed[k] = False
    return peaks[~suppressed]
