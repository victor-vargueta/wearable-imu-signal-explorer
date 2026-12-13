"""Run the leave one subject out experiments and save the tables to results/.

Run from the repo root with the project interpreter. The script prints every
table and writes CSV files into results/. The headline setting is all 92
features with strike features built at HEADLINE_HEIGHT. The other heights are a
sensitivity check and the ablation shows what the ankle strike features add.
The last section is a diagnostic sweep at low heights and is only printed.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from imu_explorer.cleaning import clean_subject
from imu_explorer.dataset import DEFAULT_SUBJECTS, build_dataset, subject_path
from imu_explorer.evaluation import (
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
from imu_explorer.loading import load_subject
from imu_explorer.sweep import height_sweep

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "pamap2" / "PAMAP2_Dataset" / "Protocol"
RESULTS_DIR = REPO_ROOT / "results"
HEADLINE_HEIGHT = 30
SENSITIVITY_HEIGHTS = (30, 35, 40)
LOW_HEIGHTS = (15, 20, 25, 30)
ABLATION_MODELS = ("logreg", "forest")
ABLATION_SUBSETS = ("all", "without_strike", "strike_only", "without_dom_freq")
SENSITIVITY_RUNS = (
    ("logreg", "all"),
    ("forest", "all"),
    ("logreg", "strike_only"),
    ("forest", "strike_only"),
)
CONFUSION_MODELS = ("logreg", "forest")
STAIRS_BLOCK = (4, 12, 13)


def predict(datasets, cache, height, model_name, subset):
    key = (height, model_name, subset)
    if key not in cache:
        features, y, groups = datasets[height]
        columns = feature_subset_indices(subset)
        start = time.time()
        cache[key] = loso_predict(
            features[:, columns], y, groups, lambda: make_model(model_name)
        )
        print(f"  ran height {height} model {model_name} subset {subset} in {time.time() - start:.1f} s")
    return cache[key]


def headline_section(datasets, cache, y, groups):
    print()
    print(f"HEADLINE: all 92 features, strike height {HEADLINE_HEIGHT}")
    rows = []
    fold_frames = []
    for model_name in MODEL_NAMES:
        y_pred = predict(datasets, cache, HEADLINE_HEIGHT, model_name, "all")
        summary = summarize(y, y_pred, groups)
        summary["model"] = model_name
        rows.append(summary)
        folds = fold_table(y, y_pred, groups)
        folds.insert(0, "model", model_name)
        fold_frames.append(folds)
    table = pd.DataFrame(rows).set_index("model")
    print(table.round(3).to_string())
    table.to_csv(RESULTS_DIR / f"loso_models_h{HEADLINE_HEIGHT}.csv")
    all_folds = pd.concat(fold_frames, ignore_index=True)
    all_folds.to_csv(RESULTS_DIR / f"loso_folds_h{HEADLINE_HEIGHT}.csv", index=False)
    for metric in ("accuracy", "macro_f1"):
        print()
        print(f"per fold {metric}, rows are the held out subject")
        pivot = all_folds.pivot(index="subject", columns="model", values=metric)
        print(pivot[list(MODEL_NAMES)].round(3).to_string())
    print()
    print("per fold sizes")
    first = all_folds[all_folds["model"] == MODEL_NAMES[0]]
    print(first.set_index("subject")[["n_windows", "n_true_classes"]].to_string())


def confusion_section(datasets, cache, y):
    names = [ACTIVITY_NAMES[label] for label in STAIRS_BLOCK]
    for model_name in CONFUSION_MODELS:
        y_pred = predict(datasets, cache, HEADLINE_HEIGHT, model_name, "all")
        conf = confusion_frame(y, y_pred)
        print()
        print(f"CONFUSION {model_name}, height {HEADLINE_HEIGHT}, pooled over all folds, counts")
        print(conf.to_string())
        print()
        print(f"CONFUSION {model_name}, rows normalized to sum 1")
        print(conf.div(conf.sum(axis=1), axis=0).round(2).to_string())
        print()
        print(f"walking and stairs block, {model_name}")
        print(conf.loc[names, names].to_string())
        per_class = per_class_frame(y, y_pred)
        print()
        print(f"PER CLASS {model_name}")
        print(per_class.round(3).to_string())
        conf.to_csv(RESULTS_DIR / f"loso_confusion_{model_name}_h{HEADLINE_HEIGHT}.csv")
        per_class.to_csv(RESULTS_DIR / f"loso_per_class_{model_name}_h{HEADLINE_HEIGHT}.csv")


def ablation_section(datasets, cache, y, groups):
    print()
    print(f"ABLATION at height {HEADLINE_HEIGHT}")
    rows = []
    for model_name in ABLATION_MODELS:
        for subset in ABLATION_SUBSETS:
            y_pred = predict(datasets, cache, HEADLINE_HEIGHT, model_name, subset)
            row = summarize(y, y_pred, groups)
            row["model"] = model_name
            row["subset"] = subset
            rows.append(row)
    table = pd.DataFrame(rows).set_index(["model", "subset"])
    print(table.round(3).to_string())
    table.to_csv(RESULTS_DIR / f"loso_ablation_h{HEADLINE_HEIGHT}.csv")


def sensitivity_section(datasets, cache, y, groups):
    print()
    print("HEIGHT SENSITIVITY, headline height is not changed by these numbers")
    rows = []
    for height in SENSITIVITY_HEIGHTS:
        for model_name, subset in SENSITIVITY_RUNS:
            y_pred = predict(datasets, cache, height, model_name, subset)
            row = summarize(y, y_pred, groups)
            row["height"] = height
            row["model"] = model_name
            row["subset"] = subset
            rows.append(row)
    table = pd.DataFrame(rows).set_index(["height", "model", "subset"])
    print(table.round(3).to_string())
    table.to_csv(RESULTS_DIR / "loso_height_sensitivity.csv")


def low_height_diagnostic():
    print()
    print(f"DIAGNOSTIC strikes per minute at heights {LOW_HEIGHTS}, printed only")
    for subject in DEFAULT_SUBJECTS:
        clean = clean_subject(load_subject(subject_path(DATA_DIR, subject)))
        table = height_sweep(clean, heights=LOW_HEIGHTS)
        print(f"subject {subject}")
        print(table.to_string())


def main():
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 60)
    RESULTS_DIR.mkdir(exist_ok=True)
    datasets = {}
    for height in SENSITIVITY_HEIGHTS:
        start = time.time()
        datasets[height] = build_dataset(DATA_DIR, DEFAULT_SUBJECTS, height=height)
        features = datasets[height][0]
        print(
            f"height {height}: features {features.shape} built in {time.time() - start:.1f} s, "
            f"nan {int(np.isnan(features).sum())}, inf {int(np.isinf(features).sum())}"
        )
    y = datasets[HEADLINE_HEIGHT][1]
    groups = datasets[HEADLINE_HEIGHT][2]
    for height in SENSITIVITY_HEIGHTS:
        same_y = np.array_equal(datasets[height][1], y)
        same_groups = np.array_equal(datasets[height][2], groups)
        if not (same_y and same_groups):
            raise RuntimeError("labels or groups differ across heights")
    cache = {}
    headline_section(datasets, cache, y, groups)
    confusion_section(datasets, cache, y)
    ablation_section(datasets, cache, y, groups)
    sensitivity_section(datasets, cache, y, groups)
    low_height_diagnostic()


if __name__ == "__main__":
    main()
