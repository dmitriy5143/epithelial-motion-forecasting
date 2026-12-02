"""Rescore saved 64-member cell forecasts against the measured endpoints."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist


ROOT = Path(__file__).resolve().parent
ISSUED = ROOT.parent / "study/modules/historical/input"


def score(vectors, truth):
    distances = np.linalg.norm(vectors - truth[:, None], axis=2)
    k = vectors.shape[1]
    pair_distances = np.array([pdist(row).sum() for row in vectors])
    return distances.min(axis=1) ** 2, distances.mean(axis=1) - pair_distances / (k * (k - 1))


def random_angles(example_ids, seed, n_candidates):
    angles = np.empty((len(example_ids), n_candidates))
    for row, example in enumerate(example_ids):
        key = f"radius_match_20261026|{seed}|{example}".encode()
        digest = hashlib.sha256(key).digest()
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(digest[:16], "little")))
        angles[row] = rng.uniform(0, 2 * np.pi, n_candidates)
    return angles


def check_bank(job):
    seed, film, offset, expected_hash = job
    name = f"seed{seed}_movie{film}_mc{offset}.npz"
    source = ROOT / "input" / name
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"{name}: file checksum differs")
    differences = {}

    def compare(key, value, expected):
        np.testing.assert_allclose(value, expected, rtol=2e-10, atol=2e-9, err_msg=f"{name}: {key}")
        differences[key] = float(np.max(np.abs(value - expected)))

    with np.load(source, allow_pickle=False) as bank, np.load(ISSUED / name, allow_pickle=False) as issued:
        vectors = bank["candidates"].astype(float)
        ids = bank["example_id"]
        np.testing.assert_array_equal(ids, issued["example_id"])
        if vectors.shape != (9000, 64, 2) or len(np.unique(ids)) != len(ids):
            raise ValueError(f"{name}: unexpected forecast shape or duplicate origins")
        truth = issued["target"].astype(float)
        centre = issued["proposal"].astype(float)
        nearest, energy = score(vectors, truth)
        reference_nearest = ((issued["oracle64"].astype(float) - truth) ** 2).sum(axis=1)
        compare("nearest_squared_error", nearest, reference_nearest)
        compare("directed_energy", energy, issued["directed_energy"])
        lengths = np.linalg.norm(vectors - centre[:, None], axis=2)
        for rep in range(3):
            angles = random_angles(ids, seed * 1000000 + offset + rep, vectors.shape[1])
            directions = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
            control = centre[:, None] + lengths[:, :, None] * directions
            nearest_control, energy_control = score(control, truth)
            compare(f"random_oracle_mse_{rep}", nearest_control, issued[f"random_oracle_mse_{rep}"])
            compare(f"random_energy_{rep}", energy_control, issued[f"random_energy_{rep}"])
    return {"recording": film, "seed": seed, "draw_offset": offset, "windows": len(ids),
            "max_abs_differences": differences}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new verification JSON file")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.out.exists() or args.workers < 1:
        parser.error("Choose a new output file and at least one worker.")
    hashes = {Path(path).name: digest for digest, path in
              (line.split(maxsplit=1) for line in (ROOT / "SHA256SUMS").read_text().splitlines())}
    jobs = [(s, f, o, hashes[f"seed{s}_movie{f}_mc{o}.npz"]) for s in (7, 42, 123)
            for f in ("03", "10", "11") for o in (0, 100000, 200000)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(check_bank, jobs))
    summary = {"banks": len(rows), "windows_including_repeated_draws": sum(r["windows"] for r in rows),
               "max_discrepancy": max(max(r["max_abs_differences"].values()) for r in rows)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as handle:
        json.dump({**summary, "records": rows}, handle, indent=2)
        handle.write("\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
