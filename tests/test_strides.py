import numpy as np
import pandas as pd

from imu_explorer import add_ankle_magnitude, normalize_stride, segment_strides


def test_segment_strides_basic_pairs():
    result = segment_strides([10, 130, 250])
    np.testing.assert_array_equal(result, [[10, 130], [130, 250]])


def test_segment_strides_drops_too_long_and_too_short():
    peaks = [0, 100, 400, 420, 520]
    result = segment_strides(peaks, min_len=50, max_len=200)
    np.testing.assert_array_equal(result, [[0, 100], [420, 520]])


def test_segment_strides_fewer_than_two_peaks_is_empty():
    assert segment_strides([]).shape == (0, 2)
    assert segment_strides([42]).shape == (0, 2)


def test_normalize_stride_length_and_endpoints():
    x = np.array([0, 3, 1, 4, 1, 5, 9, 2, 6, 5], dtype=float)
    start, end = 2, 9
    out = normalize_stride(x, start, end, n=100)
    assert len(out) == 100
    assert out[0] == x[start]
    assert out[-1] == x[end - 1]


def _ankle_frame():
    return pd.DataFrame({
        "ankle_acc16_x": [3.0, 1.0],
        "ankle_acc16_y": [4.0, np.nan],
        "ankle_acc16_z": [0.0, 1.0],
    })


def test_add_ankle_magnitude_nan_axis_gives_nan():
    out = add_ankle_magnitude(_ankle_frame())
    assert out["ankle_mag"].iloc[0] == 5.0
    assert np.isnan(out["ankle_mag"].iloc[1])


def test_add_ankle_magnitude_does_not_modify_input():
    df = _ankle_frame()
    before = df.copy()
    add_ankle_magnitude(df)
    assert "ankle_mag" not in df.columns
    pd.testing.assert_frame_equal(df, before)
