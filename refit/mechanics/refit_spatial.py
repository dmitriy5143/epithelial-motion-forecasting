"""Refit the spatial and scalar motion predictors behind Figure 2A."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parents[1] / "study/modules/historical/input/kinematics.npz"
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
THRESHOLDS = (0.0, 0.01, 0.03)
EPS = 1e-12


def load_checked(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Incorrect SHA-256 for {path.name}.")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def radial_clip(vectors, limit):
    magnitude = np.linalg.norm(vectors, axis=-1)
    factors = np.minimum(1.0, limit / np.maximum(magnitude, EPS))
    return vectors * np.where(limit > 0, factors, 1.0)[..., None]


def prepare(features, innovation, indices):
    training = features[indices]
    limits = np.quantile(np.linalg.norm(training, axis=2), 0.999, axis=0)
    clipped = radial_clip(training, limits)
    scales = np.maximum(np.sqrt(np.mean(clipped ** 2, axis=(0, 2))), EPS)
    design = np.column_stack([(clipped[:, j, :] / scales[j]).ravel() for j in range(len(scales))])
    y = innovation[indices]
    response = radial_clip(y, np.quantile(np.linalg.norm(y, axis=1), 0.999)).ravel()
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        gram = design.T @ design
        rhs = design.T @ response
    if not np.isfinite(gram).all() or not np.isfinite(rhs).all():
        raise ValueError("Nonfinite fitted normal equations.")
    return gram, rhs, scales, limits


def predict(prepared, predictors, alpha, threshold):
    gram, rhs, scales, limits = prepared
    regularized = gram + alpha * np.eye(len(scales))
    coefficients = np.linalg.solve(regularized, rhs)
    active = np.ones(len(scales), dtype=bool)
    if threshold > 0 and len(scales) > 1:
        cutoff = threshold * max(np.max(abs(coefficients)), EPS)
        active = abs(coefficients) >= cutoff
        if not active.any():
            active[np.argmax(abs(coefficients))] = True
        coefficients = np.linalg.solve(regularized[np.ix_(active, active)], rhs[active])
    clipped = radial_clip(predictors[:, active, :], limits[active])
    contributions = [coefficient * clipped[:, i, :] / scale
                     for i, (coefficient, scale) in enumerate(zip(coefficients, scales[active], strict=True))]
    return sum(contributions)


def validation_group(recordings, fold):
    name = recordings[fold]
    condition = name.split("/", 1)[0]
    other_islands = [i for i in range(len(recordings)) if i != fold]
    candidates = [i for i in other_islands if recordings[i].startswith(condition + "/")] or other_islands
    selection = int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "little")
    return candidates[selection % len(candidates)]


def fit_variant(features, innovation, training, validation, test):
    prepared = prepare(features, innovation, training)
    best = None
    for alpha in ALPHAS:
        for threshold in THRESHOLDS:
            residual = predict(prepared, features[validation], alpha, threshold) - innovation[validation]
            candidate = (float(np.sqrt(np.mean(residual ** 2))), alpha, threshold)
            if best is None or candidate < best:
                best = candidate
    _, alpha, threshold = best
    selected = prepare(features, innovation, np.r_[training, validation])
    return predict(selected, features[test], alpha, threshold), alpha, threshold


def write_rows(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Extracted spatial feature archive.")
    parser.add_argument("--out", type=Path, required=True, help="New or empty destination directory.")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if any(args.out.iterdir()):
        parser.error("--out must be a new or empty directory.")
    manifest = json.loads((HERE / "spatial_manifest.json").read_text())
    fields = load_checked(args.data, manifest["feature_sha256"])
    reference = load_checked(REFERENCE, manifest["public_observations_sha256"])
    expected = {"spatial_terms": (105890, 6, 2), "raw_acceleration": (105890, 1, 2), "innovation": (105890, 2)}
    if fields.keys() != expected.keys():
        raise ValueError("Unexpected spatial feature names.")
    for key, shape in expected.items():
        if fields[key].shape != shape or fields[key].dtype != np.float64 or not np.isfinite(fields[key]).all():
            raise ValueError(f"Invalid spatial feature array {key}.")
    recordings = reference["recordings"].tolist()
    group, base, outcome = (reference[key] for key in ("group", "persistence", "target"))
    assert recordings == sorted(recordings) and len(recordings) == 22
    assert np.array_equal(np.unique(group), np.arange(len(recordings)))

    variants = {"scalar_smoothed": fields["spatial_terms"][:, :1, :],
                "scalar_raw": fields["raw_acceleration"], "spatial": fields["spatial_terms"]}
    predictions = {label: np.empty_like(base) for label in variants}
    rows = []
    with threadpool_limits(limits=1):
        for fold, recording in enumerate(recordings):
            held_validation = validation_group(recordings, fold)
            training = np.flatnonzero((group != fold) & (group != held_validation))
            validation = np.flatnonzero(group == held_validation)
            test = np.flatnonzero(group == fold)
            row = {"recording": recording, "validation": recordings[held_validation], "n": len(test),
                   "persistence_rmse": float(np.sqrt(np.mean((base[test] - outcome[test]) ** 2)))}
            for label, inputs in variants.items():
                estimate, alpha, threshold = fit_variant(inputs, fields["innovation"], training, validation, test)
                prediction = base[test] + estimate
                predictions[label][test] = prediction
                row[f"{label}_alpha"] = alpha
                row[f"{label}_threshold"] = threshold
                row[f"{label}_rmse"] = float(np.sqrt(np.mean((prediction - outcome[test]) ** 2)))
            rows.append(row)
    differences = {}
    for label, key in (("scalar_raw", "scalar"), ("spatial", "spatial")):
        differences[label] = float(np.max(np.abs(predictions[label] - reference[key])))
        if differences[label] > 1e-8:
            raise ValueError(f"Published {label} predictions disagree by {differences[label]:.3g}.")
    contrasts = (("spatial", "persistence"), ("scalar_raw", "persistence"), ("spatial", "scalar_raw"),
                 ("scalar_raw", "scalar_smoothed"), ("spatial", "scalar_smoothed"))
    subsamples = np.random.default_rng(11100112).integers(len(rows), size=(20000, len(rows)))
    scores = []
    for method, baseline in contrasts:
        values = np.array([100 * (1 - row[f"{method}_rmse"] / row[f"{baseline}_rmse"]) for row in rows])
        lower, upper = np.quantile(values[subsamples].mean(axis=1), (0.025, 0.975))
        scores.append(dict(method=method, comparator=baseline, mean_paired_gain_pct=float(np.mean(values)),
                           lower_pct=float(lower), upper_pct=float(upper), n_positive=int((values > 0).sum())))
    result = {"rows": len(base), "islands": len(recordings), "final_fits": len(rows) * len(variants),
              "max_absolute_prediction_difference": differences,
              "reported_spatial_gain_vs_raw_pct": scores[2]["mean_paired_gain_pct"]}
    write_rows(args.out / "spatial_refit_by_recording.csv", rows)
    write_rows(args.out / "spatial_refit_contrasts.csv", scores)
    np.savez_compressed(args.out / "spatial_refit_predictions.npz", **predictions)
    (args.out / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
