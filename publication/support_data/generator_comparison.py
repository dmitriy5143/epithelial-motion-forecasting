"""Rescore issued MDCK displacement ensembles and their paired reference controls."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist


ROOT = Path(__file__).resolve().parents[2]
RECORDINGS = ("03", "10", "11")
SEEDS = (7, 42, 123)
OFFSETS = (0, 100000, 200000)
METHODS = ("proposal", "selected", "ensemble_mean", "nearest")
MSE = [method + "_mse_px2" for method in METHODS]
RMSE = [method + "_rmse_px" for method in METHODS]
ENERGY = "fair_energy_px"
FOLDER = "generators/"
TABLE_KEYS = {
    "generator_banks": ["generator", "recording", "training_seed", "draw_offset"],
    "generator_recordings": ["generator", "recording"],
    "generator_macro": ["generator"],
    "generator_shared_origins": ["generator", "recording"],
    "mixture_centres": ["sample_scope", "recording"],
    "residual_control_banks": ["control", "recording", "training_seed", "draw_offset"],
    "residual_controls": ["control", "recording"],
}


def bank_name(film, seed, offset):
    return f"seed{seed}_movie{film}_mc{offset}.npz"


def read_manifest(directory):
    hashes = {name: digest for digest, name in
              (line.split() for line in (directory / "SHA256SUMS").read_text().splitlines())}
    if set(hashes) != {file.name for file in directory.glob("*.npz")}:
        raise ValueError(f"Incomplete checksum manifest in {directory.name}.")
    return hashes


def check_digest(directory, hashes, name):
    file = directory / name
    if hashlib.sha256(file.read_bytes()).hexdigest() != hashes[name]:
        raise ValueError(f"Incorrect forecast file checksum for {name}.")
    return file


def shared_ids(issued, film):
    seed_ids = {}
    endpoints = {}
    for seed in SEEDS:
        with np.load(issued / bank_name(film, seed, 0), allow_pickle=False) as base:
            ids = base["example_id"]
            if len(ids) != 9000 or len(np.unique(ids)) != len(ids):
                raise ValueError(f"Unexpected number of distinct origins for film {film}, seed {seed}.")
            seed_ids[seed] = ids
            truth = base["target"]
            for key, value in zip(ids, truth):
                if key in endpoints and not np.array_equal(endpoints[key], value):
                    raise ValueError(f"Different endpoints for the same origin {key}")
                endpoints[key] = value
    common = set.intersection(*(set(ids) for ids in seed_ids.values()))
    return seed_ids, sorted(common), endpoints


def score_members(vectors, truth, selected=None):
    vectors = vectors.astype(float, copy=False)
    if vectors.shape != (len(truth), 64, 2) or not np.isfinite(vectors).all():
        raise ValueError("Invalid candidate displacements.")
    if selected is not None and not (vectors == selected[:, None, :]).all(axis=2).any(axis=1).all():
        raise ValueError("Issued selection is not among the 64 candidates.")
    distance = np.linalg.norm(vectors - truth[:, None, :], axis=2)
    nearest = vectors[np.arange(len(truth)), distance.argmin(axis=1)]
    spread = np.array([pdist(row).sum() for row in vectors]) / (64 * 63)
    return nearest, distance.mean(axis=1), spread


def score_point(prediction, truth):
    if prediction.shape != truth.shape or not np.isfinite(prediction).all():
        raise ValueError("Invalid endpoint forecast.")
    return np.square(prediction.astype(float) - truth).sum(axis=1)


def paired_controls(ids, proposal, pool, seed):
    """Regenerate the archived bootstrap draws and their radius-matched angular control."""
    k = 64
    empirical = np.empty((len(ids), k, 2), dtype=np.float32)
    isotropic = np.empty_like(empirical)
    for i, origin in enumerate(ids):
        # The namespace forms part of the original deterministic sampling specification.
        key = f"coverage_paired_control_pool_v4|{seed}|{origin}".encode()
        digest = hashlib.sha256(key).digest()[:16]
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(digest, "little")))
        errors = pool[rng.integers(len(pool), size=k)]
        radius = np.linalg.norm(errors, axis=1)
        angle = rng.uniform(0, 2 * np.pi, k)
        empirical[i] = errors
        isotropic[i, :, 0] = radius * np.cos(angle)
        isotropic[i, :, 1] = radius * np.sin(angle)
    return {"empirical": empirical + proposal[:, None, :], "isotropic": isotropic + proposal[:, None, :]}


def summarize(rows, labels, squared, direct=()):
    """Average banks within film, take the RMSE, then weight films equally."""
    values = [*squared, *direct]
    per_film = pd.DataFrame(rows).groupby([*labels, "recording"], as_index=False)[values].mean()
    roots = [col.replace("_mse_px2", "_rmse_px") for col in squared]
    per_film[roots] = np.sqrt(per_film[squared].to_numpy())
    per_film = per_film[[*labels, "recording", *roots, *direct]]
    macro = per_film.groupby(labels, as_index=False)[[*roots, *direct]].mean()
    return per_film, macro


def with_macro(rows, labels, squared, direct=()):
    per_film, macro = summarize(rows, labels, squared, direct)
    return pd.concat([per_film, macro.assign(recording="macro")], ignore_index=True)


def calculate():
    directory = ROOT / "ensembles"
    mixture = directory / "mixture"
    vectors = mixture / "vectors"
    controls = directory / "residual_controls"
    issued = ROOT / "study/modules/historical/input"
    mixture_hashes = read_manifest(mixture)
    vector_hashes = read_manifest(vectors)
    control_hashes = read_manifest(controls)
    pools = {}
    for seed in SEEDS:
        with np.load(check_digest(controls, control_hashes, f"seed{seed}.npz"), allow_pickle=False) as bank:
            if set(bank.files) != {"residuals"}:
                raise ValueError("Unexpected residual-control fields.")
            pools[seed] = bank["residuals"]
            if pools[seed].dtype != np.float32 or pools[seed].shape[1:] != (2,) or not np.isfinite(pools[seed]).all():
                raise ValueError("Invalid residual-control pool.")

    rows, shared, centres, control_rows = [], [], [], []
    counts = {}
    for film in RECORDINGS:
        seed_ids, common, endpoints = shared_ids(issued, film)
        counts[film] = len(common)
        for seed in SEEDS:
            ids = seed_ids[seed]
            on_common = np.isin(ids, common)
            truth = np.array([endpoints[key] for key in ids]).astype(float)
            digest = hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()
            for offset in OFFSETS:
                name = bank_name(film, seed, offset)
                with (np.load(issued / name, allow_pickle=False) as base,
                      np.load(directory / "input" / name, allow_pickle=False) as diffusion,
                      np.load(check_digest(mixture, mixture_hashes, name), allow_pickle=False) as other,
                      np.load(check_digest(vectors, vector_hashes, name), allow_pickle=False) as raw):
                    np.testing.assert_array_equal(diffusion["example_id"], ids)
                    np.testing.assert_array_equal(base["example_id"], ids)
                    np.testing.assert_array_equal(base["target"], truth)
                    if str(other["origin_order_sha256"]) != digest:
                        raise ValueError(f"Unpaired forecast arrays for {name}")
                    if set(raw.files) != {"candidates", "conditional_mean"}:
                        raise ValueError(f"Unexpected vector fields in {name}")
                    draws = raw["candidates"]
                    conditional_mean = raw["conditional_mean"]
                    if draws.dtype != np.float32 or conditional_mean.dtype != np.float32:
                        raise ValueError(f"Unexpected numeric precision in {name}")
                    selected = other["selected"]
                    nearest, distance, spread = score_members(draws, truth, selected)
                    sample_mean = draws.mean(axis=1, dtype=float)
                    np.testing.assert_array_equal(nearest, other["nearest"])
                    np.testing.assert_allclose(sample_mean, other["ensemble_mean"], rtol=0, atol=1e-12)
                    np.testing.assert_allclose(distance, other["mean_distance"], rtol=0, atol=1e-12)
                    np.testing.assert_allclose(spread, other["fair_spread"], rtol=0, atol=1e-12)
                    proposal = base["proposal"]
                    if offset == 0:
                        first_mean = conditional_mean
                    else:
                        np.testing.assert_array_equal(first_mean, conditional_mean)
                    diffusion_draws = diffusion["candidates"]
                    diffusion_selected = base["validation_selected_selector"]
                    diffusion_nearest, diffusion_distance, diffusion_spread = score_members(
                        diffusion_draws, truth, diffusion_selected)
                    diffusion_energy = diffusion_distance - diffusion_spread
                    np.testing.assert_array_equal(diffusion_nearest, base["oracle64"])
                    np.testing.assert_allclose(diffusion_energy, base["directed_energy"], rtol=0, atol=1e-12)
                    predictions = {
                        "diffusion": (diffusion_selected, diffusion_draws.mean(axis=1, dtype=float),
                                      diffusion_nearest, diffusion_energy),
                        "gaussian_mixture": (selected, sample_mean, nearest, distance - spread),
                    }
                    bank_id = dict(recording=film, training_seed=seed, draw_offset=offset)
                    for family, (choice, mean, hindsight, energy) in predictions.items():
                        scores = {m: score_point(x, truth) for m, x in zip(MSE, [proposal, choice, mean, hindsight])}
                        if energy.shape != (len(ids),) or not np.isfinite(energy).all():
                            raise ValueError(f"Invalid energy scores in {name}")
                        if np.any(scores[MSE[-1]] > scores[MSE[1]] + 1e-10):
                            raise ValueError(f"Selected candidate beats hindsight nearest in {name}")
                        scores[ENERGY] = energy
                        rows.append(dict(generator=family, **bank_id, origins_per_bank=len(ids), ensemble_size=64,
                                         **{key: loss.mean() for key, loss in scores.items()}))
                        shared.append(dict(generator=family, recording=film,
                                           **{key: loss[on_common].mean() for key, loss in scores.items()}))
                    centre_scores = dict(proposal_mse_px2=score_point(proposal, truth),
                                         ensemble_mean_mse_px2=score_point(sample_mean, truth),
                                         conditional_mean_mse_px2=score_point(conditional_mean, truth))
                    for scope, mask in (("seed_sample", slice(None)), ("shared_origins", on_common)):
                        centres.append(dict(sample_scope=scope, recording=film,
                                            **{key: loss[mask].mean() for key, loss in centre_scores.items()}))
                    for label, ensemble in paired_controls(ids, proposal, pools[seed], seed + offset).items():
                        closest, dist, pair_spread = score_members(ensemble, truth)
                        control_rows.append(dict(control=label, **bank_id,
                                                 nearest_mse_px2=score_point(closest, truth).mean(),
                                                 fair_energy_px=(dist - pair_spread).mean()))

    per_film, macro = summarize(rows, ["generator"], MSE, [ENERGY])
    shared_table = with_macro(shared, ["generator"], MSE, [ENERGY])
    counts["macro"] = sum(counts.values())
    shared_table["distinct_shared_origins"] = shared_table["recording"].map(counts)
    return {"generator_banks": pd.DataFrame(rows), "generator_recordings": per_film, "generator_macro": macro,
            "generator_shared_origins": shared_table,
            "mixture_centres": with_macro(centres, ["sample_scope"], list(centre_scores)),
            "residual_control_banks": pd.DataFrame(control_rows),
            "residual_controls": with_macro(control_rows, ["control"], ["nearest_mse_px2"], [ENERGY])}


def add_to_archive(contents, index, encode, records):
    frames = calculate()
    descriptions = {
        "generator_banks": ("generator, recording, training seed and draw",
                            "Mean squared Euclidean endpoint errors and fair energy per bank, in native coordinates."),
        "generator_recordings": ("generator and recording",
                                 "Within-movie RMSE after averaging squared errors over nine paired banks. Fair energy is averaged directly."),
        "generator_macro": ("generator", "Equal-movie means of four RMSE values and fair energy. Supplementary comparison of generator families."),
        "generator_shared_origins": ("generator and recording, plus equal-recording summary",
                                     "Scores restricted to origins common to all three model initializations."),
        "mixture_centres": ("origin sample and recording, plus equal-recording summary",
                            "Point RMSE for the original proposal, 64-draw mixture mean and exact conditional mixture mean."),
        "residual_control_banks": ("control, recording, training seed and draw",
                                   "Nearest-member squared error and fair energy for empirical residual draws and their radius-matched isotropic counterparts."),
        "residual_controls": ("control and recording, plus equal-recording summary",
                              "Nearest-member RMSE and fair energy of residual controls sampled from training films."),
    }
    contents[FOLDER + "Guide.txt"] = (
        "Comparison of two conditional displacement generators on the previously studied MDCK Edge movies 03, 10 and 11.\n"
        "The diffusion and five-component Gaussian mixture generators used a common frozen representation of motion history "
        "and neighbours. Each candidate set contains 64 displacements. Each initialization uses 9,000 windows per movie. "
        "Both generators and all three draws for that initialization share the same windows. Different initializations "
        "use partially overlapping samples of the same three recordings.\n\n"
        "generator_macro.csv gives the equal-movie summary. generator_recordings.csv gives each movie. generator_banks.csv "
        "gives the mean squared distances and energy for every fitted model, draw and movie. For each endpoint forecast, "
        "average squared Euclidean distances across origins and draws within movie before taking the square root. "
        "Then give each of the three movie RMSEs equal weight. Fair energy is the mean distance to the target minus "
        "the sum of distinct inter-candidate distances divided by 64 x 63. It is averaged directly. "
        "All distances are in native movie pixels. The selected member is issued before observing the endpoint. "
        "The nearest member uses the measured endpoint.\n\n"
        "generator_shared_origins.csv uses only the origins present at all three initializations, matched by movie, "
        "track and start frame. mixture_centres.csv contrasts the exact conditional mixture mean with its finite-sample "
        "estimate. residual_control_banks.csv and residual_controls.csv describe bootstrap draws of training-film "
        "displacement errors and a paired draw with the same error lengths and uniform directions. All control "
        "members are regenerated before scoring. Recording='macro' gives equal weight to each movie.\n"
    ).encode()
    # Replacing the complete generator section keeps a stable order on repeated builds.
    index = [row for row in index if not row["file"].startswith(FOLDER)]
    for name, frame in frames.items():
        path = FOLDER + name + ".csv"
        contents[path] = frame.to_csv(index=False, lineterminator="\n", float_format="%.15g").encode()
        unit, description = descriptions[name]
        index.append(dict(file=path, rows=len(frame), unit_of_observation=unit, description=description))
    contents["files.csv"] = encode(index)
    columns = {r["column"]: r for r in records(contents["columns.csv"])}
    glossary = {
        "generator": ("label", "Conditional diffusion or five-component Gaussian mixture."),
        "training_seed": ("integer", "Numerical initialization for the trained forecast models."),
        "draw_offset": ("integer", "Monte Carlo draw offset within one fitted forecast model."),
        "ensemble_size": ("count", "Number of candidate endpoint displacements at each origin."),
        "origins_per_bank": ("count", "Scored windows in a bank. Draws and families share origins within initialization; samples overlap across initializations."),
        "distinct_shared_origins": ("count", "Distinct origins shared by all three initializations in a movie. The macro row gives the sum of those counts."),
        "sample_scope": ("label", "seed_sample uses all 9,000 windows per initialization and movie; shared_origins restricts the analysis to their three-way intersection."),
        "conditional_mean_rmse_px": ("px", "Euclidean endpoint RMSE of the exact analytic conditional mean of the Gaussian mixture."),
        "control": ("label", "empirical resamples training-film errors; isotropic assigns uniform angles to the same sampled lengths."),
    }
    names = ("source proposal", "candidate selected before outcome observation",
             "mean of the 64 candidates", "closest candidate after outcome observation")
    for method, meaning in zip(METHODS, names):
        glossary[method + "_mse_px2"] = ("px²", "Mean squared Euclidean endpoint error for the " + meaning + ".")
        glossary[method + "_rmse_px"] = ("px", "Euclidean endpoint RMSE for the " + meaning + ".")
    for field, (unit, definition) in glossary.items():
        entry = dict(column=field, unit=unit, definition=definition)
        if field in columns and columns[field]["unit"] != unit:
            raise ValueError(f"Inconsistent units for generator column: {field}")
        columns[field] = entry
    contents["columns.csv"] = encode([columns[key] for key in sorted(columns)])
