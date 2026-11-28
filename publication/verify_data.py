"""Recalculate the main figure panels and Table 1 from the supporting data."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def compare(calculated, reported):
    np.testing.assert_allclose(calculated, reported, rtol=1e-9, atol=3e-8)


def read_tables(archive):
    with ZipFile(archive) as bundle:
        members = bundle.namelist()
        if len(set(members)) != len(members):
            raise ValueError("Duplicate archive members")
        digests = dict(line.split("  ", 1)[::-1] for line in
                       bundle.read("SHA256SUMS.txt").decode().splitlines())
        if set(digests) != set(members) - {"SHA256SUMS.txt"}:
            raise ValueError("Incomplete checksum manifest")
        for member, expected in digests.items():
            if hashlib.sha256(bundle.read(member)).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {member}")
        index = pd.read_csv(bundle.open("files.csv"))
        frames = {}
        for row in index.itertuples():
            frame = pd.read_csv(bundle.open(row.file),
                                dtype={"film": str, "recording": str})
            if len(frame) != row.rows:
                raise ValueError(f"Incorrect row count for {row.file}")
            frames[Path(row.file).stem] = frame
        return frames


def check_cell_forecasts(tables):
    edge = tables["Fig1A"].set_index("method")
    compare(tables["edge_movies"][edge.index].mean(), edge.endpoint_rmse_px)
    energy = tables["edge_energy_scores"].set_index("method")
    compare(tables["edge_movies"][energy.index].mean(), energy.fair_energy_px)
    dcis = tables["Fig1B"].set_index("repeat")
    columns = ["source_proposal", "validation_chosen_continuous", "validation_chosen_selector"]
    field_mse = tables["dcis_fields"].groupby(["repeat", "condition"])[columns].mean()
    compare(np.sqrt(field_mse.groupby("repeat").mean()), dcis.loc[sorted(dcis.index), columns])


def interval(values, seed):
    values = np.asarray(values)
    indices = np.random.default_rng(seed).integers(len(values), size=(20000, len(values)))
    return np.quantile(values[indices].mean(axis=1), [.025, .975])


def check_spatial_models(tables):
    islands = tables["island_velocity"]
    for table in ["Fig2A", "smoothing_comparisons"]:
        for row in tables[table].itertuples():
            gains = 100 * (1 - islands[row.method] / islands[row.comparator])
            compare([gains.mean(), *interval(gains, 11100112), (gains > 0).sum()],
                    [row.mean_paired_gain_pct, row.lower_pct, row.upper_pct, row.n_positive])
    transitions = tables["functional_transitions"]
    fractions = []
    for _, tissue in transitions.groupby("group"):
        tissue = tissue.sort_values("frame")
        initial = tissue.common_initial.to_numpy()
        observed = tissue.common_observed.to_numpy()
        shifted = [np.mean(np.roll(observed, lag) < initial)
                   for lag in range(2, len(tissue) - 1)]
        fractions.append([(tissue.model_final < tissue.model_initial).mean(),
                          (observed < initial).mean(), np.mean(shifted)])
    percentages = 100 * np.array(fractions)
    difference = percentages[:, 1] - percentages[:, 2]
    row = tables["Fig2B"].iloc[0]
    compare([*percentages.mean(axis=0), difference.mean(), *interval(difference, 271001),
             len(transitions), len(fractions)],
            [row.model_pct, row.observed_pct, row.shifted_pct, row.paired_difference_pp,
             row.lower_pp, row.upper_pp, row.transitions, row.recordings])


MODELS = ["persistence", "scalar", "three_bin", "shrink", "direct_ridge"]


def check_external_forecasts(tables):
    summary = tables["Fig3"].set_index(["study", "condition"])
    records = tables["external_recordings"]
    columns = MODELS + ["dir_oracle_rmse", "null_oracle_rmse", "corrected_dir_es",
                        "corrected_rand_es", "scalar_dir_es", "scalar_rand_es",
                        "corrected_direction_gain_pct", "scalar_direction_gain_pct"]
    blocks = records.groupby(["study", "condition", "analysis_group"])[columns].mean()
    means = blocks.groupby(["study", "condition"]).mean()
    means["oracle_gain_retained_pct"] = (
        100 * (means.scalar - means.null_oracle_rmse) / (means.scalar - means.dir_oracle_rmse))
    compare(means, summary.loc[means.index, means.columns])
    intervals = tables["external_intervals"]
    counts = intervals[~intervals.terminal].groupby("study")["observed"].sum()
    compare(counts, summary.groupby("study").n.sum().loc[counts.index])


def check_traction(tables):
    registered = tables["traction_recordings"].copy()
    registered["dataset"] = registered.dataset.str.capitalize()
    mean = registered.groupby(["dataset", "model"]).matched.mean()
    compare(mean, tables["Fig4A"].set_index(["dataset", "model"]).loc[mean.index, "mean"])
    mechanical = tables["mechanical_recordings"].copy()
    mechanical["increase"] = 100 * (mechanical.full_rmse / mechanical.base_rmse - 1)
    increase = mechanical.groupby("world").increase.mean()
    compare(increase, tables["Fig4B"].set_index("world").loc[increase.index, "rmse_increase_pct"])
    tissue_medians = tables["traction_frames"].groupby(["world", "recording"]).matched.median()
    means = tissue_medians.groupby("world").mean()
    displayed = tables["Fig4C"].set_index("world")
    compare(means.loc[displayed.index], displayed["mean"])


def check_table(tables):
    points = tables["point_recordings"]
    for row in tables["Table1"].to_dict("records"):
        group = points[points.dataset == row["dataset"]]
        if row["recording"] != "all":
            group = group[group.recording == row["recording"]]
        compare(group[MODELS].mean(), [row[model] for model in MODELS])
        compare(len(group), row["n_recordings"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path,
                        default=Path(__file__).with_name("S1_Data.zip"))
    tables = read_tables(parser.parse_args().archive)
    check_cell_forecasts(tables)
    check_spatial_models(tables)
    check_external_forecasts(tables)
    check_traction(tables)
    check_table(tables)
    print(f"Verified checksums and {len(tables)} indexed tables. Recalculated Figs 1–4 and Table 1.")
