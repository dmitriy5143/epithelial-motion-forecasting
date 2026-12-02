"""Issue four scale-equivariant, fixed-origin controls from phase history alone."""

import numpy as np
import pandas as pd


def issue(tracks):
    a = tracks.set_index(["frame", "track_id"]).sort_index()
    issued = []
    for frame in range(6, min(150, int(tracks.frame.max())) + 1, 6):
        now = a.loc[frame]
        history = [
            a.loc[f].reindex(now.index)[["x", "y"]].to_numpy()
            for f in range(frame - 6, frame + 1)
        ]
        hist = np.stack(history, axis=1)
        keep = np.isfinite(hist).all(axis=(1, 2))
        idx = now.index[keep]
        hist = hist[keep]
        t = pd.DataFrame(
            dict(
                frame=frame,
                track_id=idx,
                x=hist[:, -1, 0],
                y=hist[:, -1, 1],
                front_distance=now.loc[idx, "front_distance"].values,
            )
        )
        displacement = hist[:, -1] - hist[:, 0]
        predictions = dict(
            zero=np.zeros_like(displacement),
            hour=displacement,
            half_hour=0.5 * displacement,
            last=6 * (hist[:, -1] - hist[:, -2]),
        )
        for key, pred in predictions.items():
            t[key + "_x"], t[key + "_y"] = pred.T
        t["history_path_px"] = np.linalg.norm(np.diff(hist, axis=1), axis=2).sum(axis=1)
        issued.append(t)
    return pd.concat(issued, ignore_index=True)
