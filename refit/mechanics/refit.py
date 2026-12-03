"""Fit the two models behind Figure 4B from frozen numerical features.

The expected squared errors are read only after prediction. They are used for
verification and play no role in fitting, fold construction or model selection.
"""
import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parents[1] / "study/modules/historical/input/mechanical_sse.csv"
MANIFEST = HERE / "manifest.json"
SHAPES = {"kinematic": (105890, 25), "mechanical": (105890, 79), "innovation": (105890, 2)}
DTYPES = {"kinematic": np.float64, "mechanical": np.float32, "innovation": np.float64}
ATOL_RMSE = 1e-8


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_file(directory, name, expected):
    path = directory / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing refit input {path}. See README.md for available feature archives.")
    if digest(path) != expected:
        raise ValueError(f"Incorrect SHA-256 for {path.name}.")
    return path


def load_groups(directory, manifest):
    path = check_file(directory, "groups.npy", manifest["sha256"]["groups.npy"])
    groups = np.load(path, allow_pickle=False)
    if groups.shape != (105890,) or groups.dtype != np.uint8:
        raise ValueError("Invalid group vector shape or dtype.")
    if not np.array_equal(np.unique(groups), np.arange(len(manifest["recordings"]))):
        raise ValueError("Island assignments are incomplete.")
    return groups


def load_world(path):
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(SHAPES):
            raise ValueError(f"Unexpected arrays in {path.name}.")
        arrays = {key: archive[key] for key in SHAPES}
    for key, array in arrays.items():
        if array.dtype != DTYPES[key] or array.shape != SHAPES[key] or not np.isfinite(array).all():
            raise ValueError(f"Invalid {key} matrix in {path.name}.")
    return arrays


def initialize_worker(path, groups):
    global kinematics, full, target, group, counts
    arrays = load_world(path)
    kinematics = arrays["kinematic"]
    full = np.column_stack((kinematics, arrays["mechanical"]))
    target = arrays["innovation"]
    group = groups
    counts = np.bincount(group)


def fit_fold(fold):
    validation = (fold + 1) % len(counts)
    train = (group != fold) & (group != validation)
    test = group == fold
    weight = 1.0 / counts[group[train]]
    weight /= weight.mean()
    seed = 42 + 101 * fold
    result = []
    with threadpool_limits(limits=1):
        for predictors in (kinematics, full):
            x_train, x_test = predictors[train], predictors[test]
            predict = []
            for axis in (0, 1):
                fit = HistGradientBoostingRegressor(
                    loss="squared_error", learning_rate=0.06, max_iter=120, max_leaf_nodes=31,
                    l2_regularization=10.0, early_stopping=False, random_state=seed + axis,
                )
                fit.fit(x_train, target[train, axis], sample_weight=weight)
                predict.append(fit.predict(x_test))
            error = np.column_stack(predict) - target[test]
            result.append(float(np.sum(error ** 2, dtype=float)))
    return len(weight), int(test.sum()), *result


def refit(world, path, groups, recordings, jobs):
    options = dict(max_workers=jobs, initializer=initialize_worker, initargs=(path, groups))
    with ProcessPoolExecutor(**options) as pool:
        for fold, (train_rows, n, base_sse, full_sse) in enumerate(pool.map(fit_fold, range(len(recordings)))):
            yield dict(world=world, recording=recordings[fold], validation=recordings[(fold + 1) % len(recordings)],
                       train_rows=train_rows, n=n, base_sse=base_sse, full_sse=full_sse)


def check_predictions(rows, reference):
    with reference.open(newline="") as stream:
        original = {(row["world"], row["recording"]): row for row in csv.DictReader(stream)}
    differences = []
    for row in rows:
        key = (row["world"], row["recording"])
        expected = original[key]
        if row["n"] != int(expected["n"]):
            raise ValueError(f"Test row count changed for {key}.")
        for score in ("base_sse", "full_sse"):
            actual_rmse = (row[score] / row["n"]) ** 0.5
            expected_rmse = (float(expected[score]) / row["n"]) ** 0.5
            difference = abs(actual_rmse - expected_rmse)
            if difference > ATOL_RMSE:
                raise ValueError(f"{key} {score}: expected RMSE {expected_rmse}, obtained {actual_rmse}.")
            differences.append(difference)
    return max(differences)


def write_rows(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "inputs",
                        help="Directory holding the checksummed feature archives.")
    parser.add_argument("--out", type=Path, required=True, help="New or empty destination directory.")
    parser.add_argument("--reference", type=Path, default=REFERENCE,
                        help="Published feature-ablation squared errors for verification.")
    parser.add_argument("--world", default="zero", help="Scenario identifier or 'all'.")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    choices = tuple(manifest["scenarios"])
    names = choices if args.world == "all" else (args.world,)
    if args.jobs < 1:
        parser.error("--jobs must be positive.")
    if not set(names) <= set(choices):
        parser.error(f"--world must be one of {', '.join(choices)}, or all.")
    args.out.mkdir(exist_ok=True, parents=True)
    if any(args.out.iterdir()):
        parser.error("--out must be a new or empty directory.")
    groups = load_groups(args.data, manifest)
    paths = {world: check_file(args.data, world + ".npz", manifest["sha256"][world + ".npz"]) for world in names}
    rows = []
    for world, path in paths.items():
        rows.extend(refit(world, path, groups, manifest["recordings"], args.jobs))
        print(f"Completed 22 folds for {world}.", flush=True)
    max_difference = check_predictions(rows, args.reference)
    summary = []
    for world in names:
        score = [100.0 * (np.sqrt(r["full_sse"] / r["base_sse"]) - 1.0) for r in rows if r["world"] == world]
        summary.append({"world": world, "n_recordings": len(score), "mean_paired_rmse_increase_pct": float(np.mean(score))})
    write_rows(args.out / "refit_by_recording.csv", rows)
    write_rows(args.out / "refit_by_scenario.csv", summary)
    result = {"scenarios": len(names), "island_pairs": len(rows), "scalar_fits": 4 * len(rows),
              "max_absolute_rmse_difference": max_difference, "absolute_rmse_tolerance": ATOL_RMSE}
    (args.out / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
