"""Reproduce the fixed-origin motion controls and the two statistical controls."""
import argparse
import hashlib
import itertools
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, qr, solve_triangular


HERE = Path(__file__).resolve().parent
REPO = HERE.parent
HISTORY = REPO / "study/modules/historical/input"
KEY = ["frame", "track_id"]
EDGE_METHODS = ("hour", "half_hour", "last", "zero", "proposal", "selected")
COVARIANCES = tuple(itertools.product((0., 0.8), (0., 0.5, 0.9)))


def edge_endpoint():
    films = []
    for film in ("03", "10", "11"):
        with np.load(HERE / f"data/edge_{film}.npz", allow_pickle=False) as data:
            index = pd.MultiIndex.from_arrays([data["cell"], data["frame"]])
            coords = data["xy"]
        if not index.is_unique:
            raise ValueError(f"Duplicated track/frame in film {film}")
        errors = []
        for seed in (7, 42, 123):
            for draw in (0, 100000, 200000):
                with np.load(HISTORY / f"seed{seed}_movie{film}_mc{draw}.npz", allow_pickle=False) as packet:
                    ids = packet["example_id"]
                    if draw == 0:
                        origin_ids = ids
                        cell, frame = np.array([s.split("|")[1:] for s in ids], dtype=int).T
                        required = pd.MultiIndex.from_arrays(
                            [np.repeat(cell, 13), (frame[:, None] + np.arange(-6, 7)).ravel()])
                        positions = index.get_indexer(required)
                        if (positions < 0).any() or len(set(ids)) != 9000:
                            raise ValueError(f"Invalid track history or evaluation roster in film {film}")
                        path = coords[positions.reshape(-1, 13)]
                        hour = path[:, 6] - path[:, 0]
                        last = path[:, 6] - path[:, 5]
                        observed = path[:, 12] - path[:, 6]
                    np.testing.assert_array_equal(ids, origin_ids)
                    target = packet["target"].astype(float)
                    np.testing.assert_allclose(observed, target, atol=1e-3, rtol=0)
                    predictions = (hour, 0.5 * hour, 6 * last, np.zeros_like(hour),
                                   packet["proposal"], packet["validation_selected_selector"])
                    errors.append([((p - target) ** 2).sum(axis=1).mean() for p in predictions])
        films.append(np.sqrt(np.mean(errors, axis=0)))
    films.append(np.mean(films, axis=0))
    return pd.DataFrame([dict(recording=r, method=m, endpoint_rmse_px=v)
                         for r, values in zip(("03", "10", "11", "equal_movie_mean"), films)
                         for m, v in zip(EDGE_METHODS, values)])


def tlili_endpoint():
    # The original pairing routine requires complete tracks in both channels.
    sys.path.insert(0, str(REPO / "tlili/scripts"))
    from kinematics import issue
    from pair import build, frame_tables

    inputs = REPO / "tlili/inputs"
    phase = pd.read_csv(inputs / "phase_tracks.csv.gz")
    nuclear = pd.read_csv(inputs / "nuclear_tracks.csv.gz", usecols=["frame", "primary", "x", "y"])
    nuclear.rename(columns={"primary": "track_id"}, inplace=True)
    issued = pd.read_csv(inputs / "registered/issued.csv.gz")
    starts = issue(phase)
    # Match each start against all nuclei and phase tracks present in that frame.
    roster = issued[KEY].drop_duplicates()
    starts = starts.merge(roster, on=KEY, validate="one_to_one")
    pairs = build(frame_tables(phase), frame_tables(nuclear), starts)
    pairs = pairs[pairs.origin_distance.le(2.5) & pairs.frame.le(144) & pairs.phase_ok & pairs.nuclear_ok]
    paired = starts.merge(pairs, on=KEY, validate="one_to_one").merge(issued, on=KEY, validate="one_to_many")
    if len(pairs) != 868 or not paired.groupby(KEY).size().eq(9).all():
        raise ValueError("Unexpected Tlili paired evaluation roster")
    stats = []
    methods = ("hour", "half_hour", "last", "zero", "proposal", "selected", "ridge", "point_mlp", "mean64")
    for channel in ("phase", "nuclear"):
        target = paired[[f"{channel}_dx", f"{channel}_dy"]].to_numpy()
        for method in methods:
            forecast = paired[[f"{method}_x", f"{method}_y"]].to_numpy()
            delta = forecast - target
            stats.append(dict(observer=channel, model=method, origins=len(pairs),
                              rmse=np.sqrt(np.einsum("ij,ij->i", delta, delta).mean())))
    return tlili_table(pd.DataFrame(stats))


def tlili_table(rows):
    frame = rows[["observer", "model", "origins", "rmse"]].copy()
    frame = frame.rename(columns={"model": "method", "rmse": "endpoint_rmse_px"})
    return frame.sort_values(["observer", "method"]).reset_index(drop=True)


def gaussian_rng(batch, stream):
    key = f"gaussian_control_v1|20261106|{batch}|{stream}".encode()
    return np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(key).digest()[:16], "little")))


def gaussian_spread():
    sigmas = (1., 1.25)
    batches = []
    for batch in range(20):
        target = gaussian_rng(batch, "targets").standard_normal((10000, 2))
        # The original protocol nested the displayed 64 members in a 256-member draw.
        draws = gaussian_rng(batch, "candidates").standard_normal((10000, 256, 2))[:, :64]
        batches.append([((s * draws - target[:, None]) ** 2).sum(axis=2).min(axis=1).mean()
                        for s in sigmas])
    return pd.DataFrame([dict(candidate_sd=s, ensemble_size=64,
                              nearest_mse=mean, nearest_mse_mcse=se,
                              population_energy=np.sqrt(np.pi / 2 * (1 + s ** 2)) - s * np.sqrt(np.pi) / 2)
                         for s, mean, se in zip(sigmas, np.mean(batches, axis=0),
                                                np.std(batches, axis=0, ddof=1) / np.sqrt(len(batches)))])


def functional_series():
    frame = pd.read_csv(HISTORY / "functional_transitions.csv", float_precision="round_trip")
    pieces = []
    for _, g in frame.groupby("group", sort=True):
        g = g.sort_values("frame")
        np.testing.assert_array_equal(np.diff(g.frame), 1)
        initial, observed = g.common_initial.to_numpy(), g.common_observed.to_numpy()
        np.testing.assert_array_equal(initial[1:], observed[:-1])
        values = np.r_[initial[0], observed]
        if not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError("Invalid functional series on common spatial support")
        pieces.append(np.log(values))
    if len(pieces) != 22 or sum(len(s) - 1 for s in pieces) != 398:
        raise ValueError("Incomplete shared-support functional series")
    return pieces


def decrease_frequency(series, lengths):
    start = 0
    fractions = []
    for length in lengths:
        part = series[start:start + length]
        fractions.append((part[1:] < part[:-1]).mean(axis=0))
        start += length
    return np.mean(fractions, axis=0)


def simulate_trend(pieces, rho, shared_weight):
    t = np.concatenate([np.linspace(-1, 1, len(s)) for s in pieces])
    groups = np.repeat(np.arange(len(pieces)), [len(s) for s in pieces])
    design = np.zeros((len(t), 3 * len(pieces)))
    for island in range(len(pieces)):
        mask = groups == island
        design[mask, 3 * island:3 * island + 3] = np.stack(
            [np.ones(mask.sum()), t[mask], t[mask] ** 2], axis=1)
    progress = (t + 1) / 2
    lag = 26 * abs(progress[:, None] - progress)
    kernel = np.isclose(lag, 0, atol=1e-12).astype(float) if rho == 0 else rho ** lag
    cov = kernel * (shared_weight + (1 - shared_weight) * (groups[:, None] == groups))
    chol = cholesky(cov, lower=True)
    x = solve_triangular(chol, design, lower=True)
    y = solve_triangular(chol, np.concatenate(pieces), lower=True)
    q, _ = qr(x, mode="full")
    basis = q[:, x.shape[1]:]
    fit = np.dot(chol, np.dot(x, np.linalg.lstsq(x, y, rcond=None)[0]))
    radius = np.linalg.norm(np.dot(basis.T, y))
    rng = np.random.default_rng(111001100 + int(100 * rho) + int(10 * shared_weight))
    # 9,999 test draws followed by 1,000 calibration draws in the original protocol.
    directions = rng.normal(size=(basis.shape[1], 10999))
    directions /= np.linalg.norm(directions, axis=0)
    draws = fit[:, None] + radius * np.dot(np.dot(chol, basis), directions[:, :9999])
    if not np.isfinite(draws).all():
        raise ValueError("Nonfinite simulated functional series")
    return decrease_frequency(draws, [len(s) for s in pieces])


def functional_trend(regenerate=False):
    pieces = functional_series()
    observed = decrease_frequency(np.concatenate(pieces)[:, None], [len(s) for s in pieces])[0]
    with np.load(HERE / "data/temporal_draws.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(COVARIANCES, data["covariance_parameters"])
        reference = data["decrease_frequency"]
    results = []
    for (rho, shared), saved in zip(COVARIANCES, reference):
        draws = simulate_trend(pieces, rho, shared) if regenerate else saved
        p = (1 + np.count_nonzero(draws >= observed)) / (1 + len(draws))
        results.append(dict(time_correlation=rho, shared_covariance_weight=shared,
                            observed_decrease_frequency=observed, reference_draws=len(draws),
                            null_decrease_frequency=draws.mean(), conditional_p=p))
    return pd.DataFrame(results)


def tables(tlili_scores=None):
    return {"edge_endpoint": edge_endpoint(),
            "tlili_endpoint": tlili_endpoint() if tlili_scores is None else tlili_table(tlili_scores),
            "gaussian_spread": gaussian_spread(), "functional_trend": functional_trend()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New or empty destination directory.")
    parser.add_argument("--regenerate-trend", action="store_true", help="Also resimulate 9,999 conditional draws per model.")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if any(args.out.iterdir()):
        parser.error("--out must be a new or empty directory")
    frames = tables()
    if args.regenerate_trend:
        replay = functional_trend(regenerate=True)
        # QR-complement conventions can differ by LAPACK build. Conditional draws
        # can then differ sample-wise while sampling the same spherical law.
        np.testing.assert_allclose(replay.conditional_p, frames["functional_trend"].conditional_p, atol=0.03, rtol=0)
        frames["functional_trend_resimulated"] = replay
    for name, frame in frames.items():
        frame.to_csv(args.out / f"{name}.csv", index=False, lineterminator="\n", float_format="%.15g")
        print(f"{name}: {len(frame)} rows")


if __name__ == "__main__":
    main()
