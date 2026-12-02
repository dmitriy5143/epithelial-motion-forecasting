"""Frozen 64-candidate ensembles and same-radius isotropic directional controls."""

import hashlib
import re
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

from layout import WORK

HERE = WORK / "intermediate"
KEY = ["frame", "track_id"]


def scores(v, truth):
    dist = np.linalg.norm(v - truth[:, None, :], axis=2)
    k = v.shape[1]
    correction = np.array([pdist(w).sum() for w in v]) / (k * (k - 1))
    return dist.min(axis=1) ** 2, dist.mean(axis=1) - correction


def run(folder, dest):
    targets = pd.read_csv(HERE / "paired_primary.csv.gz").query(
        "frame<=144 and origin_distance<=2.5 and phase_ok and nuclear_ok"
    )
    pred = pd.read_csv(folder / "issued.csv.gz")
    tables = []
    for path in sorted(folder.glob("bank_seed*_offset*.npz")):
        seed, offset = map(int, re.search(r"seed(\d+)_offset(\d+)", path.stem).groups())
        with np.load(path) as bank:
            keys = pd.DataFrame({k: bank[k] for k in KEY})
            all_v = bank["candidates"].astype(float)
        keys["i"] = np.arange(len(keys))
        p = keys.merge(targets, on=KEY, validate="one_to_one").merge(
            pred[(pred.seed == seed) & (pred.mc_offset == offset)],
            on=KEY,
            validate="one_to_one",
        )
        center = p[["proposal_x", "proposal_y"]].to_numpy()
        v = all_v[p.i]
        radii = np.linalg.norm(v - center[:, None, :], axis=2)
        ensemble = [("directed", v)]
        for rep in range(3):
            angles = []
            for f, t in p[KEY].itertuples(index=False, name=None):
                sid = f"TliliS1|{71000000 + t}|{f}"
                raw = hashlib.sha256(
                    f"radius_match_20261026|{seed * 1000000 + offset + rep}|{sid}".encode()
                ).digest()
                angles.append(
                    np.random.default_rng(int.from_bytes(raw[:16], "little")).uniform(
                        0, 2 * np.pi, 64
                    )
                )
            a = np.stack(angles)
            w = center[:, None, :] + radii[:, :, None] * np.stack(
                (np.cos(a), np.sin(a)), axis=2
            )
            np.testing.assert_allclose(
                np.linalg.norm(w - center[:, None, :], axis=2), radii, atol=1e-10
            )
            ensemble.append((f"random{rep}", w))
        for name, w in ensemble:
            q = p[KEY].copy()
            q["seed"], q["mc_offset"], q["distribution"] = seed, offset, name
            for obs in ["phase", "nuclear"]:
                q[obs + "_min_sq"], q[obs + "_energy"] = scores(
                    w, p[[obs + "_dx", obs + "_dy"]].to_numpy()
                )
            tables.append(q)
    df = pd.concat(tables, ignore_index=True)
    assert df.seed.nunique() == 3 and df.mc_offset.nunique() == 3
    df.to_csv(dest / "ensemble_rows.csv.gz", index=False)
    df["distribution"] = np.where(
        df.distribution == "directed", "directed", "random_angles"
    )
    q = df.groupby("distribution")[
        ["phase_min_sq", "phase_energy", "nuclear_min_sq", "nuclear_energy"]
    ].mean()
    for obs in ["phase", "nuclear"]:
        q[obs + "_nearest_rmse"] = np.sqrt(q[obs + "_min_sq"])
    q.to_csv(dest / "ensemble_scores.csv")
