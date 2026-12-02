"""Rescore issued endpoint forecasts from two generators on the same MDCK movies."""
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RECORDINGS = ("03", "10", "11")
METHODS = ("proposal", "selected", "ensemble_mean", "nearest")
MSE = [method + "_mse_px2" for method in METHODS]
RMSE = [method + "_rmse_px" for method in METHODS]
ENERGY = "fair_energy_px"
FOLDER = "generators/"


def calculate():
    """Return one row per bank, recording and generator, respectively."""
    mixture = ROOT / "ensembles/mixture"
    issued = ROOT / "study/modules/historical/input"
    hashes = {name: digest for digest, name in
              (line.split() for line in (mixture / "SHA256SUMS").read_text().splitlines())}
    rows = []
    for film, seed, offset in product(RECORDINGS, (7, 42, 123), (0, 100000, 200000)):
        name = f"seed{seed}_movie{film}_mc{offset}.npz"
        source = mixture / name
        if hashlib.sha256(source.read_bytes()).hexdigest() != hashes[name]:
            raise ValueError(f"Mixture forecast digest differs for {name}.")
        with (np.load(issued / name, allow_pickle=False) as base,
              np.load(ROOT / "ensembles/input" / name, allow_pickle=False) as diffusion,
              np.load(source, allow_pickle=False) as other):
            ids = base["example_id"]
            np.testing.assert_array_equal(diffusion["example_id"], ids)
            id_digest = hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()
            if str(other["origin_order_sha256"]) != id_digest:
                raise ValueError(f"Origin identifiers do not agree across families for {name}.")
            truth = base["target"].astype(float)
            proposal = base["proposal"].astype(float)
            candidates = diffusion["candidates"]
            if candidates.shape != (9000, 64, 2) or truth.shape != (9000, 2):
                raise ValueError(f"Unexpected historical bank dimensions for {name}.")
            results = {
                "diffusion": (base["validation_selected_selector"], candidates.mean(axis=1, dtype=float),
                              base["oracle64"], base["directed_energy"]),
                "gaussian_mixture": (other["selected"], other["ensemble_mean"], other["nearest"],
                                     other["mean_distance"] - other["fair_spread"]),
            }
            for family, (selected, mean, nearest, energy) in results.items():
                vectors = (proposal, selected, mean, nearest)
                if any(vector.shape != truth.shape for vector in vectors) or energy.shape != (len(ids),):
                    raise ValueError(f"Unexpected issued forecast dimensions for {name}.")
                losses = [np.square(vector.astype(float) - truth).sum(axis=1) for vector in vectors]
                if not all(np.isfinite(values).all() for values in [*losses, energy]):
                    raise ValueError(f"Missing forecast values for {name}.")
                if np.any(losses[-1] > losses[1] + 1e-10):
                    raise ValueError(f"A selected candidate is closer than the hindsight nearest in {name}.")
                row = dict(generator=family, recording=film, training_seed=seed, draw_offset=offset,
                           origins_per_bank=len(ids), ensemble_size=candidates.shape[1])
                row.update({metric: loss.mean() for metric, loss in zip(MSE, losses)})
                row[ENERGY] = energy.mean()
                rows.append(row)

    banks = pd.DataFrame(rows)
    per_record = banks.groupby(["generator", "recording"], as_index=False)[[*MSE, ENERGY]].mean()
    per_record[RMSE] = np.sqrt(per_record[MSE].to_numpy())
    per_record = per_record[["generator", "recording", *RMSE, ENERGY]]
    macro = per_record.groupby("generator", as_index=False)[[*RMSE, ENERGY]].mean()
    return {"generator_banks": banks, "generator_recordings": per_record, "generator_macro": macro}


def add_to_archive(contents, index, encode, records):
    frames = calculate()
    descriptions = {
        "generator_banks": ("generator, recording, training seed and draw",
                            "Mean squared Euclidean endpoint errors and fair energy per bank, in native coordinates."),
        "generator_recordings": ("generator and recording",
                                 "Within-movie RMSE after averaging squared errors over nine paired banks. Fair energy is averaged directly."),
        "generator_macro": ("generator", "Equal-movie means of four RMSE values and fair energy. Supplementary comparison of generator families."),
    }
    contents[FOLDER + "Guide.txt"] = (
        "Comparison of two conditional displacement generators on the previously studied MDCK Edge movies 03, 10 and 11.\n"
        "The diffusion and five-component Gaussian mixture generators used a common frozen representation of motion history "
        "and neighbours. Each candidate set contains 64 displacements. The 9,000 windows per movie recur across three model "
        "initializations and three Monte Carlo draws. These repeats share the same biological observations.\n\n"
        "generator_macro.csv gives the equal-movie summary. generator_recordings.csv gives each movie. generator_banks.csv "
        "gives the mean squared distances and energy for every fitted model, draw and movie. For each endpoint forecast, "
        "average squared Euclidean distances across origins and draws within movie before taking the square root. "
        "Then give each of the three movie RMSEs equal weight. Fair energy is the mean distance to the target minus "
        "the sum of distinct inter-candidate distances divided by 64 x 63. It is averaged directly. "
        "All distances are in native movie pixels. The selected member is issued before observing the endpoint. "
        "The nearest member uses the measured endpoint.\n"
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
        "origins_per_bank": ("count", "Number of scored windows in each bank; windows recur across initializations and draws."),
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
        columns.setdefault(field, entry)
    contents["columns.csv"] = encode([columns[key] for key in sorted(columns)])
