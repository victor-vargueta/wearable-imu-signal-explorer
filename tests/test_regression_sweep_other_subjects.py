from pathlib import Path

import pytest

from imu_explorer.cleaning import clean_subject
from imu_explorer.loading import load_subject
from imu_explorer.sweep import height_sweep

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "pamap2" / "PAMAP2_Dataset" / "Protocol"
FILES = {102: DATA_DIR / "subject102.dat", 104: DATA_DIR / "subject104.dat"}

pytestmark = pytest.mark.skipif(
    not all(path.exists() for path in FILES.values()),
    reason="PAMAP2 subjects 102 and 104 are not downloaded",
)

FROZEN = {
    102: {
        30: {4: 53.3, 5: 74.0, 7: 52.3, 24: 60.2},
        40: {4: 26.9, 5: 74.0, 7: 46.6, 24: 59.7},
    },
    104: {
        30: {4: 47.9, 7: 47.9},
        40: {4: 8.5, 7: 7.8},
    },
}


@pytest.fixture(scope="module")
def tables():
    return {
        subject: height_sweep(clean_subject(load_subject(path)), heights=(30, 40))
        for subject, path in FILES.items()
    }


def check_frozen(table, expected):
    for height, rates in expected.items():
        for activity, value in rates.items():
            assert table.loc[activity, height] == pytest.approx(value, abs=0.051)


def test_subject_102_matches_frozen_values(tables):
    check_frozen(tables[102], FROZEN[102])


def test_subject_104_matches_frozen_values(tables):
    check_frozen(tables[104], FROZEN[104])


def test_height_40_undercounts_walking_on_subject_104(tables):
    table = tables[104]
    assert table.loc[4, 40] < 0.25 * table.loc[4, 30]


def test_running_rate_does_not_depend_on_height_on_subject_102(tables):
    table = tables[102]
    assert table.loc[5, 30] == pytest.approx(table.loc[5, 40], abs=0.051)
