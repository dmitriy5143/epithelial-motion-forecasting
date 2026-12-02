"""Transport sensitivity. No angle selection or field-dependent alignment."""

import pandas as pd
from layout import DATA
from score import HERE, KEY, BASE, LEARNED, score

p = HERE.parent
target = pd.read_csv(HERE / "paired_primary.csv.gz").query(
    "frame<=144 and origin_distance<=2.5 and phase_ok and nuclear_ok"
)
obs = pd.read_csv(HERE / "origins.csv.gz").merge(target, on=KEY, validate="one_to_one")
rows = []
for deg in [0, 90, 180, 270]:
    release = pd.read_csv(DATA / "orientation" / f"issued_{deg:03}.csv.gz")
    d = obs.merge(release, on=KEY, validate="one_to_many")
    for label, q in [("all", d)] + list(d.groupby(((d.frame // 6 - 1) // 5) + 1)):
        a, _ = score(
            q,
            BASE + LEARNED,
            ["phase", "nuclear"],
            str(label),
            str(deg),
            "coverage_sample",
        )
        rows.extend(a)
pd.DataFrame(rows).to_csv(p / "results_nominal/orientations.csv", index=False)
