import numpy as np
import pandas as pd
import pytest

from imu_explorer.constants import SIGNAL_COLS
from imu_explorer.sweep import SWEEP_HEIGHTS, height_sweep

ANKLE_Z = "ankle_acc16_z"


def synthetic_clean():
    n = 2000
    frame = pd.DataFrame(np.zeros((n, len(SIGNAL_COLS))), columns=list(SIGNAL_COLS))
    frame[ANKLE_Z] = 10.0
    frame["activityID"] = 1.0
    frame["segment"] = 1
    frame.loc[:999, "activityID"] = 4.0
    frame.loc[:999, "segment"] = 0
    for index in range(50, 1000, 100):
        frame.loc[index, ANKLE_Z] = 100.0
    return frame


def test_default_heights():
    assert SWEEP_HEIGHTS == (30, 35, 40, 45, 50, 60)


def test_strikes_per_minute_by_height():
    table = height_sweep(synthetic_clean(), heights=(40, 120))
    assert table.index.name == "activityID"
    assert table.columns.name == "height"
    assert list(table.columns) == [40, 120]
    assert table.loc[4.0, 40] == 60.0
    assert table.loc[4.0, 120] == 0.0
    assert table.loc[1.0, 40] == 0.0
    assert table.loc[1.0, 120] == 0.0


def test_default_heights_give_one_column_each():
    table = height_sweep(synthetic_clean())
    assert list(table.columns) == list(SWEEP_HEIGHTS)
    assert table.shape == (2, len(SWEEP_HEIGHTS))
    assert (table.loc[4.0] == 60.0).all()


def test_input_is_not_modified():
    clean = synthetic_clean()
    before = clean.copy()
    height_sweep(clean, heights=(40,))
    assert list(clean.columns) == list(before.columns)
    assert clean.equals(before)


def test_no_peaks_anywhere_gives_zeros():
    clean = synthetic_clean()
    clean[ANKLE_Z] = 10.0
    table = height_sweep(clean, heights=(40,))
    assert (table[40] == 0.0).all()
