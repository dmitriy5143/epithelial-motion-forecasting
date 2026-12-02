"""Pair phase and nuclear observers at origin. Endpoints join only afterwards."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

KEY = ["frame", "track_id"]


def frame_tables(df):
    return {f: g.set_index("track_id").sort_index() for f, g in df.groupby("frame")}


def pos(tab, ids):
    return tab[["x", "y"]].reindex(ids).to_numpy()


def build(phase, nuclear, origins):
    outputs = []
    for frame, cohort in origins.groupby("frame"):
        p, n = phase[frame], nuclear[frame]
        x, y = p[["x", "y"]].to_numpy(), n[["x", "y"]].to_numpy()
        tree = cKDTree(y)
        d, j = tree.query(x, k=2)
        b, i = cKDTree(x).query(y, k=2)
        j0 = j[:, 0]
        matched = (i[j0, 0] == np.arange(len(x))) & (d[:, 0] <= (2 / 3) * d[:, 1])
        matched &= (b[j0, 0] <= (2 / 3) * b[j0, 1]) & (d[:, 0] <= 3.5)
        matched &= p.index.isin(cohort.track_id)
        a = np.flatnonzero(matched)
        ids = p.index.to_numpy()[a]
        nuclei = n.index.to_numpy()[j0[a]]
        pairs = pd.DataFrame(
            dict(frame=frame, track_id=ids, nuclear_id=nuclei, origin_distance=d[a, 0])
        )
        initial = y[j0[a]]
        phase_start = x[a]
        # A nearby wrong nucleus controls for correlated local sheet motion.
        side = np.where(ids % 2, 1, -1)
        offset = initial.copy()
        offset[:, 0] += 12 * side
        _, k = tree.query(offset)
        separation = np.linalg.norm(y[k] - initial, axis=1)
        donor_ids = n.index.to_numpy()[k]
        plausible = (separation >= 8) & (separation <= 16) & (donor_ids != nuclei)
        pairs["wrong_id"] = np.where(plausible, donor_ids, -1)
        ph = np.stack([pos(phase[t], ids) for t in range(frame, frame + 7)], axis=1)
        nu = np.stack(
            [pos(nuclear[t], nuclei) for t in range(frame, frame + 7)], axis=1
        )
        assert np.allclose(ph[:, 0], phase_start) and np.allclose(nu[:, 0], initial)
        for label, series in [("phase", ph), ("nuclear", nu)]:
            dx = series[:, -1] - series[:, 0]
            pairs[label + "_dx"], pairs[label + "_dy"] = dx.T
            pairs[label + "_ok"] = np.isfinite(series).all(axis=(1, 2))
        pairs["max_separation"] = np.linalg.norm(ph - nu, axis=2).max(axis=1)
        donor = pos(nuclear[frame + 6], donor_ids) - y[k]
        donor[~plausible] = np.nan
        pairs["wrong_dx"], pairs["wrong_dy"] = donor.T
        outputs.append(pairs)
    return pd.concat(outputs, ignore_index=True)
