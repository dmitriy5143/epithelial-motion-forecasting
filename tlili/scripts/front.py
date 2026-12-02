"""Exploratory transport by depth into the epithelial strip."""

import pandas as pd
from layout import DATA
from score import HERE, KEY, BASE, LEARNED, score

orig = pd.read_csv(HERE / "origins.csv.gz").query("frame<=144")
pairs = pd.read_csv(HERE / "paired_primary.csv.gz").query("origin_distance<=2.5")
all_starts = orig.merge(pairs, on=KEY, how="left", validate="one_to_one")
all_starts["both"] = all_starts.phase_ok.eq(True) & all_starts.nuclear_ok.eq(True)
edges = [0, 25, 50, 100, 250, float("inf")]
all_starts["depth_band"] = pd.cut(all_starts.front_distance, edges, right=False).astype(
    str
)
summary = all_starts.groupby("depth_band").agg(
    issued=("frame", "size"), matched=("nuclear_id", "count"), both=("both", "sum")
)
summary.to_csv(HERE.parent / "results" / "front_support.csv")
for folder, out in [
    ("native", "results"),
    ("width_estimate", "results_nominal"),
    ("registered", "results_calibrated"),
]:
    models = pd.read_csv(DATA / folder / "issued.csv.gz")
    data = all_starts[all_starts.both]
    all_scores = []
    for band, cut in data.groupby("depth_band"):
        for scope, g, names in [
            ("all_controls", cut, BASE),
            ("coverage_sample", cut.merge(models, on=KEY), BASE + LEARNED),
        ]:
            if len(g):
                stats, _ = score(g, names, ["phase", "nuclear"], band, "primary", scope)
                all_scores.extend(stats)
    pd.DataFrame(all_scores).to_csv(HERE.parent / out / "front_scores.csv", index=False)
