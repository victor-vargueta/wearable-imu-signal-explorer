"""Compare the from scratch strike detector with scipy.signal.find_peaks on all subjects.

For every subject, activity and cleaned segment, the ankle acceleration
magnitude is passed to both detectors with the same height and minimum gap.
Peaks are matched within 2 samples. The per segment rows are summed per
subject and activity and saved to results/peak_validation.csv, and a summary
per height and activity is printed. The rows where the two detectors differ
are listed explicitly, or a single line says that none differ.

The script also counts, per height, the kept peaks of the from scratch
detector whose next sample has exactly the same value. Such a peak is the left
edge of a flat top, the case where this detector and scipy could pick
different samples. The last sample of a segment is never counted because it
has no next sample. This count is printed only and is not saved to the CSV.

scipy is used here only for validation.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from imu_explorer.cleaning import clean_subject
from imu_explorer.constants import MIN_GAP
from imu_explorer.dataset import DEFAULT_SUBJECTS, subject_path
from imu_explorer.loading import load_subject
from imu_explorer.peaks import enforce_min_gap, find_candidates
from imu_explorer.strides import add_ankle_magnitude
from imu_explorer.validation import agreement

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "pamap2" / "PAMAP2_Dataset" / "Protocol"
RESULTS_DIR = REPO_ROOT / "results"
HEIGHTS = (30, 40)
TOLERANCE = 2
COUNT_COLUMNS = [
    "n_segments",
    "n_identical",
    "n_mine",
    "n_reference",
    "mine_matched",
    "reference_matched",
]


def detect_mine(x, height, min_gap):
    candidates = np.asarray(find_candidates(x, height), dtype=np.int64)
    if candidates.size == 0:
        return candidates
    return np.sort(np.asarray(enforce_min_gap(x, candidates, min_gap), dtype=np.int64))


def detect_reference(x, height, min_gap):
    peaks, _ = find_peaks(x, height=height, distance=min_gap)
    return peaks.astype(np.int64)


def count_flat_starts(x, peaks):
    inside = peaks[peaks + 1 < len(x)]
    return int(np.sum(x[inside + 1] == x[inside]))


def add_rates(frame):
    frame = frame.copy()
    frame["mine_in_reference"] = frame["mine_matched"] / frame["n_mine"]
    frame["reference_in_mine"] = frame["reference_matched"] / frame["n_reference"]
    return frame


def main():
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 60)
    RESULTS_DIR.mkdir(exist_ok=True)
    rows = []
    flat_starts = {height: 0 for height in HEIGHTS}
    for subject in DEFAULT_SUBJECTS:
        clean = add_ankle_magnitude(clean_subject(load_subject(subject_path(DATA_DIR, subject))))
        for (activity, segment), part in clean.groupby(["activityID", "segment"]):
            x = part["ankle_mag"].to_numpy(dtype=np.float64)
            for height in HEIGHTS:
                mine = detect_mine(x, height, MIN_GAP)
                reference = detect_reference(x, height, MIN_GAP)
                flat_starts[height] += count_flat_starts(x, mine)
                row = agreement(mine, reference, TOLERANCE)
                row.update(
                    {
                        "height": height,
                        "subject": subject,
                        "activityID": int(activity),
                        "n_segments": 1,
                        "n_identical": int(np.array_equal(mine, reference)),
                    }
                )
                rows.append(row)
        print(f"subject {subject} done")
    segments = pd.DataFrame(rows)
    per_subject = segments.groupby(["height", "subject", "activityID"])[COUNT_COLUMNS].sum()
    per_subject = add_rates(per_subject)
    per_subject.to_csv(RESULTS_DIR / "peak_validation.csv")
    per_activity = add_rates(segments.groupby(["height", "activityID"])[COUNT_COLUMNS].sum())
    print()
    print("AGREEMENT per height and activity, tolerance", TOLERANCE, "samples")
    print(per_activity.round(4).to_string())
    overall = add_rates(segments.groupby("height")[COUNT_COLUMNS].sum())
    print()
    print("AGREEMENT overall per height")
    print(overall.round(4).to_string())
    differ = per_subject[
        (per_subject["n_identical"] < per_subject["n_segments"])
        | (per_subject["mine_matched"] < per_subject["n_mine"])
        | (per_subject["reference_matched"] < per_subject["n_reference"])
    ]
    print()
    print("ROWS WHERE THE DETECTORS DIFFER, per height, subject and activity")
    if differ.empty:
        print(f"none, all {len(per_subject)} rows have identical peak indices")
    else:
        print(differ.round(4).to_string())
    print()
    print("KEPT PEAKS WHOSE NEXT SAMPLE HAS THE SAME VALUE (start of a flat top), per height")
    print(flat_starts)


if __name__ == "__main__":
    main()
