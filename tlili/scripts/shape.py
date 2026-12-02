"""Exploratory orientation control, conditional on exactly the same cloud mean and spread."""

import re
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from banks import HERE, KEY


def run(folder, dest):
    a = pd.read_csv(HERE / "paired_primary.csv.gz").query(
        "frame<=144 and origin_distance<=2.5 and phase_ok and nuclear_ok"
    )
    tables = []
    for path in sorted(folder.glob("bank_seed*_offset*.npz")):
        seed, offset = map(int, re.search(r"seed(\d+)_offset(\d+)", path.stem).groups())
        with np.load(path) as b:
            keys = pd.DataFrame({k: b[k] for k in KEY})
            keys["i"] = np.arange(len(keys))
            d = keys.merge(a, on=KEY, validate="one_to_one")
            v = b["candidates"][d.i.to_numpy()].astype(float)
        center = v.mean(axis=1, keepdims=True)
        residual = v - center
        spread = np.array([pdist(w).sum() for w in residual]) / (64 * 63)
        for deg in range(0, 360, 30):
            angle = deg * np.pi / 180
            c, s = np.cos(angle), np.sin(angle)
            rotated = center + residual @ np.array([[c, -s], [s, c]])
            np.testing.assert_allclose(rotated.mean(axis=1), center[:, 0], atol=1e-12)
            q = d[KEY].copy()
            q["degrees"], q["seed"], q["mc_offset"] = deg, seed, offset
            for obs in ["phase", "nuclear"]:
                truth = d[[obs + "_dx", obs + "_dy"]].to_numpy()
                q[obs] = (
                    np.linalg.norm(rotated - truth[:, None, :], axis=2).mean(axis=1)
                    - spread
                )
            tables.append(q)
    m = pd.concat(tables, ignore_index=True)
    m.groupby("degrees")[["phase", "nuclear"]].mean().to_csv(
        dest / "fixed_mean_angles.csv"
    )
    m["block"] = ((m.frame // 6 - 1) // 5) + 1
    m["original"] = m.degrees == 0
    m.groupby(["block", "original"])[["phase", "nuclear"]].mean().to_csv(
        dest / "fixed_mean_blocks.csv"
    )
