"""Refit both registrations using the deposited tile correspondences."""

import json
import numpy as np
import pandas as pd
from layout import DATA, WORK


def run():
    directory = DATA / "registration"
    data = pd.read_csv(directory / "calibration_tiles.csv")
    z = np.column_stack((data.density_x, data.density_y, np.ones(len(data))))
    observations = data[["movie_x", "movie_y"]].to_numpy()

    def density_fit(mask):
        first = np.linalg.lstsq(z[mask], observations[mask], rcond=None)[0]
        keep = mask & (
            np.linalg.norm(observations - np.einsum("ij,jk->ik", z, first), axis=1)
            < 1.6
        )
        return np.linalg.lstsq(z[keep], observations[keep], rcond=None)[0]

    reference = json.loads((directory / "physical_scale.json").read_text())
    matrix = density_fit(data.f < 17)
    widths = reference["source_axis_um"] / np.linalg.norm(matrix[:2], axis=1)
    errors = np.linalg.norm(observations - np.einsum("ij,jk->ik", z, matrix), axis=1)
    hold = errors[data.f.between(17, 34)]
    late = errors[data.f > 34]
    density = dict(
        grid_index_to_movie_mat=matrix.T.tolist(),
        scale_um_per_pixel_xy=widths.tolist(),
        n_qualified_train=int((data.f < 17).sum()),
        n_qualified_temporal_holdout=len(hold),
        heldout_residual_median_px=np.median(hold),
        heldout_residual_p95_px=np.quantile(hold, 0.95),
        late_tiles=len(late),
        late_median_px=np.median(late),
        late_p95_px=np.quantile(late, 0.95),
        disjoint_time_sensitivity=[
            (
                reference["source_axis_um"]
                / np.linalg.norm(density_fit(data.f.between(lo, hi))[:2], axis=1)
            ).tolist()
            for lo, hi in [(0, 8), (9, 16), (17, 25), (26, 34)]
        ],
    )
    for key, value in density.items():
        np.testing.assert_allclose(value, reference[key], rtol=1e-10, atol=1e-10)
    data = pd.read_csv(directory / "zoom_tiles.csv")
    x = np.column_stack((data.x4, data.y4, np.ones(len(data))))
    y = data[["x2_matched", "y2_matched"]].to_numpy()
    train = data.s4_frame % 4 == 0
    matrix = np.linalg.lstsq(x[train], y[train], rcond=None)[0]
    residuals = y - np.einsum("ij,jk->ik", x, matrix)
    errors = np.linalg.norm(residuals[~train], axis=1)
    summaries = [
        np.median(residuals[data.s4_frame == f], axis=0)
        for f in sorted(data.s4_frame.unique())
    ]
    zoom = dict(
        s4_to_s2_affine=matrix.T.tolist(),
        tiles_train=int(train.sum()),
        tiles_test=int((~train).sum()),
        frames_with_accepted_tiles=len(summaries),
        heldout_median_px=np.median(errors),
        heldout_p95_px=np.quantile(errors, 0.95),
        heldout_max_px=errors.max(),
        range_across_frames_median_xy_residual_px=np.ptp(summaries, axis=0).tolist(),
    )
    reference = json.loads((directory / "zoom_affine.json").read_text())
    for key, value in zoom.items():
        np.testing.assert_allclose(value, reference[key], rtol=1e-10, atol=1e-10)
    (WORK / "registration.json").write_text(
        json.dumps({"density_grid": density, "zoom": zoom}, indent=2) + "\n"
    )
