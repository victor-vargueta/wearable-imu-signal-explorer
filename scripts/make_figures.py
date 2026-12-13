"""Create the README figures from saved results and the raw signal.

The confusion heatmap is drawn from the saved CSV and nothing is retrained.

The strike rate figure reruns the height sweep on all subjects and saves the
full table to results/strike_rate_vs_height.csv, including an n_samples column
with the number of cleaned rows of each subject and activity. Every row is kept
in the CSV, but a subject is drawn in a panel only when it has at least WINDOW
cleaned samples of that activity, so short stubs (subject 104 has a single
running row) do not appear as fake curves. Each subject keeps the same tab10
color in every panel, picked by its position in DEFAULT_SUBJECTS. One shared
subject legend sits below the panels, and the first panel has a small legend
for the two threshold lines: dashed for height 30 (chosen) and dotted for
height 40 (first pick).

The overlay figure compares the from scratch detector with
scipy.signal.find_peaks on ten seconds of walking of subject 101. The y axis
top is 1.3 times the larger of the signal maximum and the height threshold, and
the legend sits at the upper center in 4 columns, so it stays above the peaks.

scipy is used here only to validate the detector, never inside src.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from imu_explorer.cleaning import clean_subject
from imu_explorer.constants import MIN_GAP, SAMPLE_RATE_HZ, WINDOW
from imu_explorer.dataset import DEFAULT_SUBJECTS, subject_path
from imu_explorer.loading import load_subject
from imu_explorer.peaks import enforce_min_gap, find_candidates
from imu_explorer.strides import add_ankle_magnitude
from imu_explorer.sweep import height_sweep

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "pamap2" / "PAMAP2_Dataset" / "Protocol"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"
SWEEP_HEIGHTS = (15, 20, 25, 30, 35, 40, 45, 50, 60)
PANEL_ACTIVITIES = ((4, "walking"), (5, "running"), (7, "nordic walking"))
OVERLAY_HEIGHT = 40
OVERLAY_SAMPLES = 1000


def confusion_figure():
    conf = pd.read_csv(RESULTS_DIR / "loso_confusion_forest_h30.csv", index_col=0)
    normalized = conf.div(conf.sum(axis=1), axis=0)
    labels = list(normalized.columns)
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(normalized.to_numpy(), vmin=0.0, vmax=1.0, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(list(normalized.index))
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Random forest, leave one subject out, pooled, each row sums to 1")
    for i in range(len(labels)):
        for j in range(len(labels)):
            value = normalized.iloc[i, j]
            color = "white" if value > 0.5 else "black"
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=color, fontsize=7)
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    path = FIGURES_DIR / "loso_confusion_forest_h30.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def strike_rate_figure():
    rows = []
    for subject in DEFAULT_SUBJECTS:
        clean = clean_subject(load_subject(subject_path(DATA_DIR, subject)))
        sizes = clean.groupby("activityID").size()
        table = height_sweep(clean, heights=SWEEP_HEIGHTS)
        for activity in table.index:
            for height in table.columns:
                rows.append(
                    {
                        "subject": subject,
                        "activityID": int(activity),
                        "height": int(height),
                        "strikes_per_min": float(table.loc[activity, height]),
                        "n_samples": int(sizes.loc[activity]),
                    }
                )
        print(f"sweep subject {subject} done")
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS_DIR / "strike_rate_vs_height.csv", index=False)
    palette = plt.get_cmap("tab10")
    subject_lines = {}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharex=True)
    for ax, (activity, name) in zip(axes, PANEL_ACTIVITIES):
        for index, subject in enumerate(DEFAULT_SUBJECTS):
            part = frame[(frame["subject"] == subject) & (frame["activityID"] == activity)]
            part = part.sort_values("height")
            if part.empty or part["n_samples"].iloc[0] < WINDOW:
                continue
            (line,) = ax.plot(
                part["height"],
                part["strikes_per_min"],
                marker="o",
                markersize=3,
                color=palette(index),
                label=str(subject),
            )
            subject_lines[subject] = line
        chosen = ax.axvline(30, color="gray", linestyle="--", linewidth=1, label="height 30 (chosen)")
        first_pick = ax.axvline(40, color="gray", linestyle=":", linewidth=1, label="height 40 (first pick)")
        ax.set_title(name)
        ax.set_xlabel("peak height threshold (m/s2)")
    axes[0].set_ylabel("strikes per minute")
    axes[0].legend(handles=[chosen, first_pick], loc="upper right", fontsize=7)
    shown = sorted(subject_lines)
    fig.legend(
        [subject_lines[subject] for subject in shown],
        [str(subject) for subject in shown],
        loc="lower center",
        ncol=len(shown),
        title="subject",
        fontsize=8,
    )
    fig.suptitle("Strike rate against peak height threshold, one line per subject")
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    path = FIGURES_DIR / "strike_rate_vs_height.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def overlay_figure():
    clean = add_ankle_magnitude(clean_subject(load_subject(subject_path(DATA_DIR, 101))))
    walking = clean[clean["activityID"] == 4]
    segment = walking.groupby("segment").size().idxmax()
    x = walking[walking["segment"] == segment]["ankle_mag"].to_numpy(dtype=np.float64)
    start = min(1000, max(0, len(x) - OVERLAY_SAMPLES))
    x = x[start:start + OVERLAY_SAMPLES]
    candidates = np.asarray(find_candidates(x, OVERLAY_HEIGHT), dtype=np.int64)
    if candidates.size == 0:
        mine = candidates
    else:
        mine = np.sort(np.asarray(enforce_min_gap(x, candidates, MIN_GAP), dtype=np.int64))
    reference, _ = find_peaks(x, height=OVERLAY_HEIGHT, distance=MIN_GAP)
    t = np.arange(len(x)) / SAMPLE_RATE_HZ
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(t, x, color="steelblue", linewidth=0.8, label="ankle acceleration magnitude")
    ax.axhline(OVERLAY_HEIGHT, color="gray", linestyle="--", linewidth=1, label="height threshold")
    ax.plot(t[mine], x[mine], "o", markerfacecolor="none", markeredgecolor="crimson", markersize=9, label=f"from scratch ({len(mine)})")
    ax.plot(t[reference], x[reference], "x", color="black", markersize=6, label=f"scipy find_peaks ({len(reference)})")
    ax.set_ylim(top=1.3 * max(float(x.max()), OVERLAY_HEIGHT))
    ax.set_xlabel("time (s)")
    ax.set_ylabel("m/s2")
    ax.set_title("Subject 101 walking: from scratch detector against scipy")
    ax.legend(loc="upper center", ncol=4, fontsize=8)
    fig.tight_layout()
    path = FIGURES_DIR / "ankle_peaks_subject101_walking.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    FIGURES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    paths = [confusion_figure(), strike_rate_figure(), overlay_figure()]
    for path in paths:
        print(f"saved {path.name} {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
