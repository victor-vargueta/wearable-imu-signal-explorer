from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from imu_explorer import dataset
from imu_explorer.constants import SIGNAL_COLS
from imu_explorer.dataset import (
    DEFAULT_SUBJECTS,
    build_dataset,
    build_subject_arrays,
    subject_id_from_path,
    subject_path,
)
from imu_explorer.features import N_FEATURES


def synthetic_clean(n_rows=1000, activity=4, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(n_rows, len(SIGNAL_COLS))), columns=list(SIGNAL_COLS))
    frame["activityID"] = float(activity)
    frame["segment"] = 0
    return frame


@pytest.fixture
def data_dir(monkeypatch, tmp_path):
    def fake_load(path):
        subject = int(Path(path).stem.replace("subject", ""))
        return synthetic_clean(seed=subject, activity=4 if subject == 101 else 5)

    monkeypatch.setattr(dataset, "load_subject", fake_load)
    monkeypatch.setattr(dataset, "clean_subject", lambda frame: frame)
    for subject in (101, 102, 103):
        (tmp_path / f"subject{subject}.dat").write_text("placeholder")
    return tmp_path


def test_default_subjects():
    assert DEFAULT_SUBJECTS == tuple(range(101, 110))


def test_subject_path():
    assert subject_path("data", 101) == Path("data") / "subject101.dat"
    assert subject_path(Path("data"), "105") == Path("data") / "subject105.dat"


def test_subject_id_from_path():
    assert subject_id_from_path("subject101.dat") == 101
    assert subject_id_from_path(Path("a") / "b" / "subject109.dat") == 109


@pytest.mark.parametrize("name", ["other.dat", "subject.dat", "subject101.csv", "subject101.dat.bak"])
def test_subject_id_from_bad_name(name):
    with pytest.raises(ValueError):
        subject_id_from_path(name)


def test_build_subject_arrays_shapes_and_dtypes(data_dir):
    features, y, groups = build_subject_arrays(data_dir / "subject101.dat")
    assert features.shape == (3, N_FEATURES)
    assert features.dtype == np.float32
    assert y.shape == (3,)
    assert y.dtype == np.int64
    assert (y == 4).all()
    assert groups.dtype == np.int64
    assert (groups == 101).all()
    assert np.isfinite(features).all()


def test_build_subject_arrays_float64(data_dir):
    features, y, groups = build_subject_arrays(data_dir / "subject101.dat", dtype=np.float64)
    assert features.dtype == np.float64


def test_build_dataset_stacks_subjects_in_order(data_dir):
    features, y, groups = build_dataset(data_dir, subjects=[102, 101])
    assert features.shape == (6, N_FEATURES)
    assert groups.tolist() == [102, 102, 102, 101, 101, 101]
    assert y.tolist() == [5, 5, 5, 4, 4, 4]
    first = build_subject_arrays(data_dir / "subject102.dat")[0]
    assert np.array_equal(features[:3], first)


def test_build_dataset_accepts_any_iterable(data_dir):
    features, y, groups = build_dataset(data_dir, subjects=range(101, 104))
    assert features.shape == (9, N_FEATURES)
    assert sorted(set(groups.tolist())) == [101, 102, 103]


def test_missing_subject_file_raises(data_dir):
    with pytest.raises(FileNotFoundError):
        build_dataset(data_dir, subjects=[101, 104])


def test_empty_subjects_raises(data_dir):
    with pytest.raises(ValueError):
        build_dataset(data_dir, subjects=[])


def test_subject_without_windows_gives_empty_arrays(monkeypatch, data_dir):
    monkeypatch.setattr(dataset, "load_subject", lambda path: synthetic_clean(n_rows=100))
    features, y, groups = build_subject_arrays(data_dir / "subject101.dat")
    assert features.shape == (0, N_FEATURES)
    assert y.shape == (0,)
    assert groups.shape == (0,)
    assert y.dtype == np.int64


def test_windows_with_nan_are_skipped(monkeypatch, data_dir):
    def fake_load(path):
        frame = synthetic_clean(n_rows=1000)
        frame.loc[100, SIGNAL_COLS[0]] = np.nan
        return frame

    monkeypatch.setattr(dataset, "load_subject", fake_load)
    features, y, groups = build_subject_arrays(data_dir / "subject101.dat")
    assert features.shape[0] == 2
