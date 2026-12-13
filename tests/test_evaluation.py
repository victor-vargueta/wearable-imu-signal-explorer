import numpy as np
import pandas as pd
import pytest

from imu_explorer.evaluation import (
    ACTIVITY_LABELS,
    ACTIVITY_NAMES,
    MODEL_NAMES,
    confusion_frame,
    feature_subset_indices,
    fold_table,
    loso_predict,
    make_model,
    per_class_frame,
    summarize,
)
from imu_explorer.features import FEATURE_NAMES, N_FEATURES, STRIKE_FEATURE_NAMES


def make_synthetic(n_per_class=20, n_subjects=4, seed=0):
    rng = np.random.default_rng(seed)
    labels = (1, 4, 5)
    blocks = []
    targets = []
    subjects = []
    for subject in range(101, 101 + n_subjects):
        for k, label in enumerate(labels):
            blocks.append(rng.normal(loc=10.0 * k, scale=1.0, size=(n_per_class, N_FEATURES)))
            targets.append(np.full(n_per_class, label, dtype=np.int64))
            subjects.append(np.full(n_per_class, subject, dtype=np.int64))
    return np.vstack(blocks), np.concatenate(targets), np.concatenate(subjects)


class ProbeModel:
    def __init__(self, log):
        self.log = log

    def fit(self, X, y):
        self.log.append(int(X.shape[0]))
        return self

    def predict(self, X):
        return np.zeros(X.shape[0], dtype=np.int64)


def test_activity_labels_are_the_twelve_pamap2_classes():
    assert ACTIVITY_LABELS == (1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24)


def test_activity_names_cover_every_label():
    assert set(ACTIVITY_NAMES) == set(ACTIVITY_LABELS)
    assert len(set(ACTIVITY_NAMES.values())) == 12


def test_subset_all_keeps_every_feature():
    idx = feature_subset_indices("all")
    assert idx.tolist() == list(range(N_FEATURES))


def test_subset_without_strike_drops_five():
    idx = feature_subset_indices("without_strike")
    assert len(idx) == N_FEATURES - 5
    assert not any(FEATURE_NAMES[i] in STRIKE_FEATURE_NAMES for i in idx)


def test_subset_strike_only_is_last_five():
    idx = feature_subset_indices("strike_only")
    assert [FEATURE_NAMES[i] for i in idx] == list(STRIKE_FEATURE_NAMES)
    assert idx.tolist() == list(range(N_FEATURES - 5, N_FEATURES))


def test_subset_without_dom_freq_drops_three():
    idx = feature_subset_indices("without_dom_freq")
    assert len(idx) == N_FEATURES - 3
    assert not any(FEATURE_NAMES[i].endswith("_dom_freq_hz") for i in idx)


def test_subset_unknown_raises():
    with pytest.raises(ValueError):
        feature_subset_indices("nothing")


def test_make_model_unknown_raises():
    with pytest.raises(ValueError):
        make_model("nothing")


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_make_model_fits_and_predicts(name):
    features, y, _ = make_synthetic()
    model = make_model(name)
    model.fit(features, y)
    pred = model.predict(features)
    assert pred.shape == y.shape
    assert set(np.unique(pred)).issubset(set(np.unique(y)))


def test_majority_predicts_most_frequent_label():
    X = np.zeros((3, 2))
    y = np.array([1, 1, 4])
    model = make_model("majority").fit(X, y)
    assert model.predict(X).tolist() == [1, 1, 1]


def test_loso_predict_returns_one_prediction_per_window():
    features, y, groups = make_synthetic()
    pred = loso_predict(features, y, groups, lambda: make_model("majority"))
    assert pred.shape == y.shape
    assert set(np.unique(pred)).issubset(set(np.unique(y)))


def test_loso_predict_never_trains_on_held_out_subject():
    features, y, groups = make_synthetic()
    log = []
    loso_predict(features, y, groups, lambda: ProbeModel(log))
    expected = [int((groups != s).sum()) for s in np.unique(groups)]
    assert log == expected


def test_loso_predict_separable_data_is_perfect():
    features, y, groups = make_synthetic()
    pred = loso_predict(features, y, groups, lambda: make_model("forest"))
    assert np.array_equal(pred, y)


def test_loso_predict_is_deterministic():
    features, y, groups = make_synthetic()
    first = loso_predict(features, y, groups, lambda: make_model("forest"))
    second = loso_predict(features, y, groups, lambda: make_model("forest"))
    assert np.array_equal(first, second)


def test_loso_predict_needs_two_subjects():
    features, y, _ = make_synthetic()
    groups = np.full(len(y), 101, dtype=np.int64)
    with pytest.raises(ValueError):
        loso_predict(features, y, groups, lambda: make_model("majority"))


def test_loso_predict_length_mismatch_raises():
    features, y, groups = make_synthetic()
    with pytest.raises(ValueError):
        loso_predict(features, y[:-1], groups, lambda: make_model("majority"))


def test_fold_table_perfect_predictions():
    y = np.array([1, 1, 4, 4, 1, 4])
    groups = np.array([101, 101, 101, 102, 102, 102])
    table = fold_table(y, y, groups)
    assert table["subject"].tolist() == [101, 102]
    assert table["n_windows"].tolist() == [3, 3]
    assert table["accuracy"].tolist() == [1.0, 1.0]
    assert table["macro_f1"].tolist() == [1.0, 1.0]


def test_fold_table_flags_single_class_fold():
    y = np.array([24, 24, 24, 1, 4, 1])
    groups = np.array([109, 109, 109, 101, 101, 101])
    table = fold_table(y, y, groups).set_index("subject")
    assert table.loc[109, "n_true_classes"] == 1
    assert table.loc[101, "n_true_classes"] == 2


def test_summarize_perfect_predictions():
    y = np.array([1, 4, 1, 4, 1, 4])
    groups = np.array([101, 101, 102, 102, 103, 103])
    result = summarize(y, y, groups)
    assert set(result) == {
        "pooled_accuracy",
        "pooled_macro_f1",
        "mean_fold_accuracy",
        "mean_fold_macro_f1",
    }
    assert all(value == pytest.approx(1.0) for value in result.values())


def test_summarize_mean_macro_f1_skips_single_class_folds():
    y = np.array([1, 4, 1, 4, 1, 4, 1, 4, 24, 24])
    groups = np.array([101, 101, 101, 101, 102, 102, 102, 102, 109, 109])
    pred = y.copy()
    pred[8:] = 1
    result = summarize(y, pred, groups)
    assert result["mean_fold_macro_f1"] == pytest.approx(1.0)
    assert result["mean_fold_accuracy"] < 1.0


def test_confusion_frame_has_fixed_shape():
    frame = confusion_frame(np.array([1, 4]), np.array([1, 4]))
    assert frame.shape == (12, 12)
    assert "walking" in frame.index
    assert int(frame.to_numpy().sum()) == 2


def test_confusion_frame_counts():
    y = np.array([1, 1, 4, 12])
    pred = np.array([1, 4, 4, 13])
    frame = confusion_frame(y, pred)
    assert frame.loc["lying", "lying"] == 1
    assert frame.loc["lying", "walking"] == 1
    assert frame.loc["walking", "walking"] == 1
    assert frame.loc["ascending stairs", "descending stairs"] == 1
    assert frame.sum(axis=1).loc["lying"] == 2
    assert frame.sum(axis=1).loc["running"] == 0


def test_per_class_frame_columns_and_support():
    y = np.array([1, 1, 4, 12])
    pred = np.array([1, 4, 4, 13])
    frame = per_class_frame(y, pred)
    assert list(frame.columns) == ["precision", "recall", "f1", "support"]
    assert len(frame) == 12
    assert int(frame["support"].sum()) == 4
    assert isinstance(frame, pd.DataFrame)
