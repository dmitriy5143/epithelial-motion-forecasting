"""Re-measure matched full-movie starts in the overlapping S4 crop."""

import hashlib
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from layout import DATA, WORK, nuclear_tracks

OUT = WORK / "zoom"
BASE = WORK
SOURCE = DATA
P = json.loads((DATA / "zoom_protocol.json").read_text())
TIMES = P["times_source_S2"]
KEY = ["frame", "track_id"]
MATRIX = np.array(
    json.loads((DATA / "registration/zoom_affine.json").read_text())["s4_to_s2_affine"]
)
VARIANTS = {
    "green": "s4_pseudotracks.csv.gz",
    "excess": "s4_pseudotracks_green_excess.csv.gz",
}


def convert(xy):
    return np.einsum("ni,ji->nj", xy, MATRIX[:, :2]) + MATRIX[:, 2]


def in_zoom(xy):
    local = np.einsum("ni,ji->nj", xy - MATRIX[:, 2], np.linalg.inv(MATRIX[:, :2]))
    assert np.isfinite(local).all()
    assert np.allclose(convert(local), xy, atol=1e-8)
    return (
        (local[:, 0] >= 16)
        & (local[:, 0] < 791 - 16)
        & (local[:, 1] >= 16)
        & (local[:, 1] < 519 - 16)
    )


def xy(frame, fields):
    return frame[list(fields)].to_numpy()


def build_tables():
    paired = pd.read_csv(BASE / "intermediate/paired_primary.csv.gz")
    paired = paired[paired.frame.isin(TIMES) & (paired.origin_distance <= 2.5)].copy()
    origins = pd.read_csv(BASE / "intermediate/origins.csv.gz")
    paired = paired.merge(origins, on=KEY, how="left", validate="one_to_one")
    nucleus = nuclear_tracks("primary")
    nucleus = nucleus[nucleus.frame.isin(TIMES)].rename(
        columns={"track_id": "nuclear_id", "x": "n_x", "y": "n_y"}
    )
    paired = paired.merge(nucleus, on=["frame", "nuclear_id"], validate="one_to_one")
    stages = []
    allrows = []
    for variant, filename in VARIANTS.items():
        zoom = pd.read_csv(SOURCE / filename)
        for t in TIMES:
            t4 = 2 * (t - 62)
            n = nucleus[nucleus.frame == t].copy()
            starts = paired[paired.frame == t].copy()
            z = zoom[zoom.source_frame_zero_based == t4].copy().reset_index(drop=True)
            zloc = xy(z, ("x_px", "y_px"))
            nz = convert(zloc)
            nn = xy(n, ("n_x", "n_y"))
            dn, iz = cKDTree(nz).query(nn, k=2)
            dz, izn = cKDTree(nn).query(nz, k=2)
            ii = iz[:, 0]
            accepted = (izn[ii, 0] == np.arange(len(n))) & (dn[:, 0] <= 1.25)
            accepted &= (dn[:, 0] <= 2 / 3 * dn[:, 1]) & (
                dz[ii, 0] <= 2 / 3 * dz[ii, 1]
            )
            accepted &= in_zoom(nn) & in_zoom(nz[ii, :])
            n = n.loc[accepted, ["nuclear_id"]].reset_index(drop=True)
            idx = ii[accepted]
            n["registration_distance"] = dn[accepted, 0]
            n["zoom_id"] = z.algorithm_track_id.to_numpy()[idx]
            n["zx"] = nz[idx, 0]
            n["zy"] = nz[idx, 1]
            region = starts[in_zoom(xy(starts, ("n_x", "n_y")))]
            matches = region.merge(n, on="nuclear_id", validate="one_to_one")
            endpoint = zoom[zoom.source_frame_zero_based == t4 + 12].copy()
            mapped_end = convert(xy(endpoint, ("x_px", "y_px")))
            endpoint["zoom_end_x"] = mapped_end[:, 0]
            endpoint["zoom_end_y"] = mapped_end[:, 1]
            matches = matches.merge(
                endpoint.rename(columns={"algorithm_track_id": "zoom_id"})[
                    ["zoom_id", "zoom_end_x", "zoom_end_y"]
                ],
                how="left",
                on="zoom_id",
                validate="one_to_one",
            )
            matches["zoom_dx"] = matches.zoom_end_x - matches.zx
            matches["zoom_dy"] = matches.zoom_end_y - matches.zy
            matches["zoom_ok"] = np.isfinite(matches.zoom_dx) & np.isfinite(
                matches.zoom_dy
            )
            matches["triple_complete"] = (
                matches.phase_ok & matches.nuclear_ok & matches.zoom_ok
            )
            matches["variant"] = variant
            counts = dict(
                variant=variant,
                frame=t,
                all_phase_S2_start=len(starts),
                in_zoom=len(region),
                fullpair_continuous_in_zoom=int(
                    (region.phase_ok & region.nuclear_ok).sum()
                ),
                three_at_start=len(matches),
                fullpair_complete_among_matched=int(
                    (matches.phase_ok & matches.nuclear_ok).sum()
                ),
                zoom_complete_among_matched=int(matches.zoom_ok.sum()),
                all_complete=int(matches.triple_complete.sum()),
            )
            stages.append(counts)
            allrows.append(matches)
    return pd.concat(allrows, ignore_index=True), pd.DataFrame(stages)


def compute(rows):
    based = {}
    for channel in ("phase", "nuclear", "zoom"):
        truth = xy(rows, (channel + "_dx", channel + "_dy"))
        rmse = {}
        for name in P["controls"]:
            pred = xy(rows, (name + "_x", name + "_y"))
            rmse[name] = float(np.sqrt(np.mean(np.sum((pred - truth) ** 2, axis=1))))
        based[channel] = dict(rmse=rmse, order=sorted(rmse, key=rmse.get))
    diffs = {}
    for channel in ("phase", "nuclear"):
        dist = np.linalg.norm(
            xy(rows, (channel + "_dx", channel + "_dy"))
            - xy(rows, ("zoom_dx", "zoom_dy")),
            axis=1,
        )
        diffs[channel + "_vs_zoom"] = dict(
            rms=float(np.sqrt(np.mean(dist**2))),
            median=float(np.median(dist)),
            p90=float(np.quantile(dist, 0.9)),
        )
    return dict(
        n=len(rows),
        errors=based,
        displacement_differences=diffs,
        median_start_separation_pixels=float(rows.registration_distance.median()),
    )


def main():
    allrows, stages = build_tables()
    stages.to_csv(OUT / "flow.csv", index=False)
    allrows.to_csv(OUT / "matched_rows.csv.gz", index=False, float_format="%.8f")
    selected = allrows[allrows.triple_complete]
    common = selected.groupby(KEY).size()
    common = common[common == len(VARIANTS)].index
    sumstats = {}
    for v in VARIANTS:
        dr = selected[selected.variant == v].copy()
        dr["common"] = pd.MultiIndex.from_frame(dr[KEY]).isin(common)
        sumstats[v] = dict(
            all=compute(dr) if len(dr) else None,
            common=compute(dr[dr.common]) if dr.common.any() else None,
            by_time={str(t): compute(sub) for t, sub in dr.groupby("frame")},
        )
    common_keys = selected.set_index(KEY).index.isin(common)
    a = selected[common_keys & (selected.variant == "green")].sort_values(KEY)
    b = selected[common_keys & (selected.variant == "excess")].sort_values(KEY)
    assert a[KEY].reset_index(drop=True).equals(b[KEY].reset_index(drop=True))
    diff = xy(a, ("zoom_dx", "zoom_dy")) - xy(b, ("zoom_dx", "zoom_dy"))
    result = dict(
        summary=sumstats,
        paired_both_variants_n=len(a),
        both_variants_zoom_rms=float(np.sqrt(np.mean(np.sum(diff**2, axis=1))))
        if len(a)
        else None,
        attrition=stages.groupby("variant")
        .sum(numeric_only=True)
        .drop(columns="frame")
        .T.to_dict(),
        protocol_sha256=hashlib.sha256(
            (DATA / "zoom_protocol.json").read_bytes()
        ).hexdigest(),
    )
    (OUT / "summary.json").write_text(json.dumps(result, indent=2))
