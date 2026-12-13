import pandas as pd

from .constants import COLUMN_NAMES


def load_subject(path):
    """Read one PAMAP2 Protocol .dat file into a DataFrame with named columns."""
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMN_NAMES)
    if df.shape[1] != len(COLUMN_NAMES):
        raise ValueError(f"expected {len(COLUMN_NAMES)} columns, got {df.shape[1]}")
    return df
