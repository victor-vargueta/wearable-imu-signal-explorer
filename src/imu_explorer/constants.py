"""Shared constants for the PAMAP2 IMU pipeline.

The raw files have 54 columns: 3 header columns plus 3 sensors of 17 fields.
MAX_GAP is 5 samples, which is 50 ms at 100 Hz.
WINDOW is 500 samples (5 s) and STEP is 250 (50 percent overlap).
HEIGHT is 40 because a threshold sweep on subject 101 showed a plateau for
walking, running and Nordic walking from 30 to 50. Recheck it on other subjects.
"""

SAMPLE_RATE_HZ = 100
LOCATIONS = ("hand", "chest", "ankle")

_IMU_FIELDS = (
    ["temp"]
    + [f"acc16_{a}" for a in "xyz"]
    + [f"acc6_{a}" for a in "xyz"]
    + [f"gyro_{a}" for a in "xyz"]
    + [f"mag_{a}" for a in "xyz"]
    + [f"orient_{i}" for i in range(4)]
)

COLUMN_NAMES = ["timestamp", "activityID", "heart_rate"] + [
    f"{loc}_{field}" for loc in LOCATIONS for field in _IMU_FIELDS
]

SIGNAL_COLS = [
    f"{loc}_{kind}_{axis}"
    for loc in LOCATIONS
    for kind in ("acc16", "gyro")
    for axis in "xyz"
]

MAX_GAP = 5
WINDOW = 500
STEP = 250

HEIGHT = 40
MIN_GAP = 50
MIN_LEN = 50
MAX_LEN = 200
