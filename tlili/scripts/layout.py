"""Locations of the immutable release inputs and this run's writable output."""

import os
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "inputs"
WORK = Path(os.environ["TLILI_OUTPUT"]).resolve()


def nuclear_tracks(kind):
    if kind not in ("primary", "geometry"):
        raise ValueError(f"Unknown nuclear tracking rule: {kind}")
    return pd.read_csv(
        DATA / "nuclear_tracks.csv.gz", usecols=["frame", kind, "x", "y"]
    ).rename(columns={kind: "track_id"})
