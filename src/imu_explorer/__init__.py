"""Loading, cleaning, windowing and from-scratch stride detection for PAMAP2 IMU data."""

from .constants import COLUMN_NAMES, SIGNAL_COLS
from .loading import load_subject
from .cleaning import clean_subject, drop_transient, fill_short_gaps
from .windowing import make_windows
from .peaks import enforce_min_gap, find_candidates
from .strides import (
    add_ankle_magnitude,
    detect_strides,
    normalize_stride,
    segment_strides,
    stride_summary,
)
from .features import FEATURE_NAMES, N_FEATURES, build_feature_frame, build_features, feature_names
from .dataset import build_dataset, build_subject_arrays, subject_id_from_path
from .sweep import height_sweep

__version__ = "0.1.0"

__all__ = [
    "load_subject",
    "drop_transient",
    "fill_short_gaps",
    "clean_subject",
    "make_windows",
    "find_candidates",
    "enforce_min_gap",
    "add_ankle_magnitude",
    "segment_strides",
    "normalize_stride",
    "detect_strides",
    "stride_summary",
    "SIGNAL_COLS",
    "COLUMN_NAMES",
    "FEATURE_NAMES",
    "N_FEATURES",
    "build_feature_frame",
    "build_features",
    "feature_names",
    "build_dataset",
    "build_subject_arrays",
    "subject_id_from_path",
    "height_sweep",
]
