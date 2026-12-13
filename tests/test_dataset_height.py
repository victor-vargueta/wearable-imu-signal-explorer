from pathlib import Path

import numpy as np
import pytest

from imu_explorer.constants import HEIGHT
from imu_explorer.dataset import build_dataset, build_subject_arrays
from imu_explorer.features import FEATURE_NAMES, STRIKE_FEATURE_NAMES

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "pamap2" / "PAMAP2_Dataset" / "Protocol"
SUBJECT_FILE = DATA_DIR / "subject101.dat"

pytestmark = pytest.mark.skipif(
    not SUBJECT_FILE.exists(), reason="PAMAP2 subject 101 is not downloaded"
)

STRIKE_COLUMNS = [FEATURE_NAMES.index(name) for name in STRIKE_FEATURE_NAMES]
OTHER_COLUMNS = [i for i in range(len(FEATURE_NAMES)) if i not in STRIKE_COLUMNS]
N_STRIKES_COLUMN = FEATURE_NAMES.index("ankle_n_strikes")


@pytest.fixture(scope="module")
def arrays():
    return {
        "default": build_subject_arrays(SUBJECT_FILE),
        "base": build_subject_arrays(SUBJECT_FILE, height=HEIGHT),
        "low": build_subject_arrays(SUBJECT_FILE, height=30),
    }


def test_default_height_matches_explicit_constant(arrays):
    for default_part, base_part in zip(arrays["default"], arrays["base"]):
        assert np.array_equal(default_part, base_part)


def test_lower_height_changes_only_strike_columns(arrays):
    base_features = arrays["base"][0]
    low_features = arrays["low"][0]
    assert np.array_equal(base_features[:, OTHER_COLUMNS], low_features[:, OTHER_COLUMNS])
    assert low_features[:, N_STRIKES_COLUMN].sum() > base_features[:, N_STRIKES_COLUMN].sum()


def test_build_dataset_passes_height_through(arrays):
    features, y, groups = build_dataset(DATA_DIR, subjects=(101,), height=30)
    assert np.array_equal(features, arrays["low"][0])
    assert np.array_equal(y, arrays["low"][1])
    assert np.array_equal(groups, arrays["low"][2])
