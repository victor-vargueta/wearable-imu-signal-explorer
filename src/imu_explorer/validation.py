"""Matching of detected strike indices between two detectors.

This module only compares two arrays of sample indices. It does not import
scipy: the reference detector is run in scripts and tests, and its output is
passed in here.

Two peaks match when their indices differ by at most tolerance samples. A flat
topped peak, for example a saturated sensor, is reported at its left edge by
this project's detector and at its middle by scipy, so a small tolerance is
needed.
"""

import numpy as np


def match_count(a, b, tolerance=2):
    """Return how many indices of a have an index of b within tolerance samples."""
    a = np.asarray(a, dtype=np.int64)
    b = np.sort(np.asarray(b, dtype=np.int64))
    if a.size == 0 or b.size == 0:
        return 0
    position = np.searchsorted(b, a)
    left = b[np.clip(position - 1, 0, b.size - 1)]
    right = b[np.clip(position, 0, b.size - 1)]
    nearest = np.minimum(np.abs(a - left), np.abs(a - right))
    return int((nearest <= tolerance).sum())


def agreement(mine, reference, tolerance=2):
    """Return counts of both detectors and how many peaks of each have a partner in the other."""
    return {
        "n_mine": int(len(mine)),
        "n_reference": int(len(reference)),
        "mine_matched": match_count(mine, reference, tolerance),
        "reference_matched": match_count(reference, mine, tolerance),
    }
