"""Build leave one subject out ready arrays from PAMAP2 subject files.

Each subject file is loaded, cleaned, cut into windows with make_windows and
turned into features with build_features. The raw window array X is discarded
as soon as the features exist, so memory stays small even for all 9 subjects.
make_windows itself is not changed: the subject id is attached here.

The strike features depend on the peak height and the minimum gap. Both are
optional arguments that default to the constants HEIGHT and MIN_GAP, so calls
that do not pass them behave exactly as before.

Arrays returned for a set of subjects:

features: float32 by default, shape (n_windows, N_FEATURES), FEATURE_NAMES order.
y: int64 activityID per window.
groups: int64 subject id per window (101 to 109), meant for leave one subject out.

Rows are ordered subject by subject in the order of the subjects argument, and
inside a subject in the order produced by make_windows.
"""

import re
from pathlib import Path

import numpy as np

from .cleaning import clean_subject
from .constants import HEIGHT, MIN_GAP
from .features import build_features
from .loading import load_subject
from .windowing import make_windows

DEFAULT_SUBJECTS = tuple(range(101, 110))
SUBJECT_FILE_PATTERN = re.compile(r"subject(\d+)\.dat$")


def subject_path(data_dir, subject):
    """Return the path of subject<id>.dat inside data_dir."""
    return Path(data_dir) / f"subject{int(subject)}.dat"


def subject_id_from_path(path):
    """Return the integer subject id of a file named subject<id>.dat.

    Raises ValueError for any other file name.
    """
    match = SUBJECT_FILE_PATTERN.search(Path(path).name)
    if match is None:
        raise ValueError(f"not a subject file name: {Path(path).name}")
    return int(match.group(1))


def build_subject_arrays(path, dtype=np.float32, height=HEIGHT, min_gap=MIN_GAP):
    """Return (features, y, groups) for one subject file.

    height and min_gap are passed to build_features for the strike features.
    Raises FileNotFoundError if the file does not exist and ValueError if the
    file name is not subject<id>.dat. A subject with no complete windows gives
    arrays with 0 rows.
    """
    path = Path(path)
    subject = subject_id_from_path(path)
    if not path.exists():
        raise FileNotFoundError(str(path))
    clean = clean_subject(load_subject(path))
    X, y = make_windows(clean)
    features = build_features(X, height=height, min_gap=min_gap).astype(dtype)
    y = np.asarray(y).astype(np.int64)
    groups = np.full(len(y), subject, dtype=np.int64)
    return features, y, groups


def build_dataset(data_dir, subjects=DEFAULT_SUBJECTS, dtype=np.float32, height=HEIGHT, min_gap=MIN_GAP):
    """Return (features, y, groups) stacked over the given subject ids.

    Raises ValueError if subjects is empty and FileNotFoundError if any subject
    file is missing.
    """
    subjects = list(subjects)
    if not subjects:
        raise ValueError("subjects must not be empty")
    parts = [
        build_subject_arrays(subject_path(data_dir, s), dtype, height, min_gap)
        for s in subjects
    ]
    features = np.concatenate([p[0] for p in parts], axis=0)
    y = np.concatenate([p[1] for p in parts], axis=0)
    groups = np.concatenate([p[2] for p in parts], axis=0)
    return features, y, groups
