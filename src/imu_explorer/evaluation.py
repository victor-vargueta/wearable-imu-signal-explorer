"""Leave one subject out evaluation of movement classifiers on window features.

Every function works on the arrays returned by build_dataset: a feature matrix,
an activityID vector y and a subject id vector groups. Splits are always by
subject: each subject is held out once, the model is trained on all the other
subjects and predicts the held out one. Random splits are never used, because
windows overlap by 50 percent and neighboring windows of one subject are almost
identical, so a random split would leak.

The StandardScaler lives inside the Pipeline, so it is fit on the training
subjects of each fold only.

Metrics:

accuracy is the share of windows predicted correctly.
macro F1 is the unweighted mean of the per class F1 over the classes that occur
in the true or the predicted labels. Pooled metrics use the predictions of all
folds together and are the headline numbers. Per fold macro F1 is not
comparable across folds when a subject lacks some activities, so a fold with a
single true class is flagged through n_true_classes and is left out of
mean_fold_macro_f1.

Confusion matrices always cover the 12 ACTIVITY_LABELS, so their shape is fixed
even when a fold or a model never meets a label.
"""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .features import FEATURE_NAMES, STRIKE_FEATURE_NAMES

ACTIVITY_NAMES = {
    1: "lying",
    2: "sitting",
    3: "standing",
    4: "walking",
    5: "running",
    6: "cycling",
    7: "nordic walking",
    12: "ascending stairs",
    13: "descending stairs",
    16: "vacuum cleaning",
    17: "ironing",
    24: "rope jumping",
}
ACTIVITY_LABELS = tuple(sorted(ACTIVITY_NAMES))
RANDOM_STATE = 0
MODEL_NAMES = ("majority", "logreg", "knn", "tree", "forest")
FEATURE_SUBSETS = ("all", "without_strike", "strike_only", "without_dom_freq")


def feature_subset_indices(subset):
    """Return the column indices of a named feature subset as an int64 array.

    all keeps the 92 features. without_strike drops the 5 ankle strike features.
    strike_only keeps only those 5. without_dom_freq drops the 3 dominant
    frequency columns, which are mostly noise for still activities.
    """
    names = list(FEATURE_NAMES)
    if subset == "all":
        keep = names
    elif subset == "without_strike":
        keep = [n for n in names if n not in STRIKE_FEATURE_NAMES]
    elif subset == "strike_only":
        keep = list(STRIKE_FEATURE_NAMES)
    elif subset == "without_dom_freq":
        keep = [n for n in names if not n.endswith("_dom_freq_hz")]
    else:
        raise ValueError(f"unknown feature subset: {subset}")
    return np.array([names.index(n) for n in keep], dtype=np.int64)


def make_model(name):
    """Return a fresh unfitted model by name, see MODEL_NAMES.

    majority always predicts the most frequent training label. The other four
    are a Pipeline of StandardScaler and the classifier, with fixed random
    states so every run gives the same numbers.
    """
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "logreg":
        estimator = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    elif name == "knn":
        estimator = KNeighborsClassifier(n_neighbors=5)
    elif name == "tree":
        estimator = DecisionTreeClassifier(random_state=RANDOM_STATE)
    elif name == "forest":
        estimator = RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=1
        )
    else:
        raise ValueError(f"unknown model: {name}")
    return Pipeline([("scale", StandardScaler()), ("model", estimator)])


def loso_predict(features, y, groups, model_factory):
    """Return out of fold predictions, one per window, from leave one subject out.

    model_factory is called once per fold and must return a fresh unfitted
    model with fit and predict. Raises ValueError if the three arrays differ in
    length or if there are fewer than 2 subjects.
    """
    features = np.asarray(features, dtype=np.float64)
    y = np.asarray(y)
    groups = np.asarray(groups)
    if not (len(features) == len(y) == len(groups)):
        raise ValueError("features, y and groups must have the same length")
    subjects = np.unique(groups)
    if len(subjects) < 2:
        raise ValueError("leave one subject out needs at least 2 subjects")
    y_pred = np.empty(len(y), dtype=y.dtype)
    for subject in subjects:
        test = groups == subject
        model = model_factory()
        model.fit(features[~test], y[~test])
        y_pred[test] = model.predict(features[test])
    return y_pred


def fold_table(y, y_pred, groups):
    """Return one row per held out subject: n_windows, n_true_classes, accuracy, macro_f1."""
    y = np.asarray(y)
    y_pred = np.asarray(y_pred)
    groups = np.asarray(groups)
    rows = []
    for subject in np.unique(groups):
        mask = groups == subject
        true = y[mask]
        pred = y_pred[mask]
        rows.append(
            {
                "subject": int(subject),
                "n_windows": int(mask.sum()),
                "n_true_classes": int(len(np.unique(true))),
                "accuracy": float(accuracy_score(true, pred)),
                "macro_f1": float(f1_score(true, pred, average="macro", zero_division=0)),
            }
        )
    return pd.DataFrame(rows)


def summarize(y, y_pred, groups):
    """Return pooled and mean per fold accuracy and macro F1 as a dict.

    mean_fold_macro_f1 skips folds whose true labels hold a single class.
    """
    y = np.asarray(y)
    y_pred = np.asarray(y_pred)
    folds = fold_table(y, y_pred, groups)
    multi = folds[folds["n_true_classes"] >= 2]
    return {
        "pooled_accuracy": float(accuracy_score(y, y_pred)),
        "pooled_macro_f1": float(f1_score(y, y_pred, average="macro", zero_division=0)),
        "mean_fold_accuracy": float(folds["accuracy"].mean()),
        "mean_fold_macro_f1": float(multi["macro_f1"].mean()),
    }


def confusion_frame(y, y_pred):
    """Return the 12 by 12 confusion matrix with activity names, rows true and columns predicted."""
    matrix = confusion_matrix(y, y_pred, labels=list(ACTIVITY_LABELS))
    names = [ACTIVITY_NAMES[label] for label in ACTIVITY_LABELS]
    frame = pd.DataFrame(matrix, index=names, columns=names)
    frame.index.name = "true"
    frame.columns.name = "predicted"
    return frame


def per_class_frame(y, y_pred):
    """Return precision, recall, f1 and support for each of the 12 activities."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y, y_pred, labels=list(ACTIVITY_LABELS), average=None, zero_division=0
    )
    names = [ACTIVITY_NAMES[label] for label in ACTIVITY_LABELS]
    return pd.DataFrame(
        {"precision": precision, "recall": recall, "f1": f1, "support": support},
        index=names,
    )
