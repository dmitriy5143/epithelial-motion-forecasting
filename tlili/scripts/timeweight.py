"""Summaries giving each of the 24 issue times equal weight before taking the square root."""

import numpy as np
import pandas as pd
from layout import DATA
from score import HERE, KEY, BASE, LEARNED, score

p = HERE.parent
f = pd.read_csv(HERE / "origins.csv.gz")
q = pd.read_csv(HERE / "paired_primary.csv.gz").query(
    "frame<=144 and origin_distance<=2.5 and phase_ok and nuclear_ok"
)
obs = f.merge(q, on=KEY, validate="one_to_one")
release = pd.read_csv(DATA / "registered/issued.csv.gz")
stats = []
for scope, data, models in [
    ("all_controls", obs, BASE),
    ("coverage_sample", obs.merge(release, on=KEY), BASE + LEARNED),
]:
    for t, d in data.groupby("frame"):
        a, _ = score(d, models, ["phase", "nuclear"], str(t), "primary", scope)
        stats.extend(a)
d = pd.DataFrame(stats)
d.to_csv(p / "results_calibrated/by_start_time.csv", index=False)
z = d.groupby(["scope", "observer", "model"], as_index=False).agg(
    mean_mse=("mse", "mean"), times=("sample", "nunique")
)
z["rmse"] = np.sqrt(z.mean_mse)
z.to_csv(p / "results_calibrated/equal_time.csv", index=False)
