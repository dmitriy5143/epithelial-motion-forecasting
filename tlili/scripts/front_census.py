"""Re-evaluate every issued origin within 50 pixels of the moving front."""

import pandas as pd
from layout import DATA
from score import HERE, KEY, BASE, LEARNED, score

p = HERE.parent
release = pd.read_csv(DATA / "front/issued.csv.gz")
f = pd.read_csv(HERE / "origins.csv.gz").query("frame<=144 and 0<=front_distance<50")
assert (
    len(release) == 9 * len(f)
    and not release.duplicated(KEY + ["seed", "mc_offset"]).any()
)
assert len(
    f.merge(release[KEY].drop_duplicates(), on=KEY, validate="one_to_one")
) == len(f)
q = pd.read_csv(HERE / "paired_primary.csv.gz").query(
    "origin_distance<=2.5 and phase_ok and nuclear_ok"
)
scored = f.merge(q, on=KEY, validate="one_to_one").merge(
    release, on=KEY, validate="one_to_many"
)
tabs = []
for name, d in [
    ("0-50", scored),
    ("0-25", scored[scored.front_distance < 25]),
    ("25-50", scored[scored.front_distance >= 25]),
]:
    st, _ = score(
        d, BASE + LEARNED, ["phase", "nuclear"], name, "primary", "front_census"
    )
    tabs.extend(st)
pd.DataFrame(tabs).to_csv(p / "results_calibrated/front_census.csv", index=False)
