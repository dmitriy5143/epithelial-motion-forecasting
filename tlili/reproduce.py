"""Rebuild the Tlili paired comparison in a new directory and check the published summaries."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
SCALES = {
    "registered": "results_calibrated",
    "width_estimate": "results_nominal",
    "native": "results",
}
KEY = ["frame", "track_id"]


def verify_inputs():
    manifest = json.loads((ROOT / "inputs.sha256.json").read_text())
    inputs = {
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "inputs").rglob("*")
        if path.is_file()
    }
    if inputs != set(manifest):
        raise ValueError("Input inventory does not match the release manifest.")
    for rel, expected in manifest.items():
        with (ROOT / rel).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"Checksum failed: {rel}")
    return len(manifest)


def verify_roster(origins):
    """Recreate the seeded, observer-independent origin selection and validate the issued panel."""
    keys = origins[KEY].copy()
    if keys.duplicated().any():
        raise ValueError("Duplicate phase origin.")
    keys["key"] = [
        hashlib.sha256(f"20261202|{t}|{i}".encode()).hexdigest()
        for t, i in keys.itertuples(index=False, name=None)
    ]
    roster = keys.sort_values(["frame", "key", "track_id"]).groupby("frame").head(64)
    expected = set(roster[KEY].itertuples(index=False, name=None))
    for scale in SCALES:
        data = ROOT / "inputs" / scale
        issued = pd.read_csv(data / "issued.csv.gz")
        if issued.duplicated(KEY + ["seed", "mc_offset"]).any():
            raise ValueError(f"{scale}: duplicate realization.")
        for (seed, offset), rows in issued.groupby(["seed", "mc_offset"]):
            if set(rows[KEY].itertuples(index=False, name=None)) != expected:
                raise ValueError(f"{scale}: uneven origin roster.")
            with np.load(
                data / f"bank_seed{seed}_offset{offset}.npz", allow_pickle=False
            ) as bank:
                if set(bank.files) != {"frame", "track_id", "candidates"} or bank[
                    "candidates"
                ].shape != (len(roster), 64, 2):
                    raise ValueError("Invalid ensemble columns or shape.")
                positions = pd.DataFrame({key: bank[key] for key in KEY})
                if set(positions.itertuples(index=False, name=None)) != expected:
                    raise ValueError("Wrong ensemble origin roster.")
                if not np.isfinite(bank["candidates"]).all():
                    raise ValueError("Nonfinite candidate.")
                by_id = rows.set_index(KEY).reindex(pd.MultiIndex.from_frame(positions))
                np.testing.assert_allclose(
                    bank["candidates"].astype(float).mean(axis=1),
                    by_id[["mean64_x", "mean64_y"]],
                    rtol=2e-6,
                    atol=6e-6,
                )
        if len(issued) != 9 * len(roster):
            raise ValueError("Incomplete training-seed or draw-offset coverage.")
    return len(roster)


def compare_json(expected, actual):
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise ValueError("Unexpected summary keys.")
        for key in expected:
            compare_json(expected[key], actual[key])
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            raise ValueError("List length mismatch.")
        for e, a in zip(expected, actual):
            compare_json(e, a)
    elif isinstance(expected, (float, int)):
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
    elif expected != actual:
        raise ValueError("Summary value mismatch.")


def compare_reference(work):
    counts = {"csv_checked": 0, "csv_byte_identical": 0, "zoom_json_checked": False}
    with ZipFile(ROOT / "reference/tables.zip") as archive:
        for name in archive.namelist():
            expected = archive.read(name)
            if name.endswith(".csv"):
                path = work / name
                actual = path.read_bytes()
                if actual == expected:
                    counts["csv_byte_identical"] += 1
                else:
                    pd.testing.assert_frame_equal(
                        pd.read_csv(io.BytesIO(expected)),
                        pd.read_csv(io.BytesIO(actual)),
                        check_dtype=False,
                        check_exact=False,
                        rtol=1e-10,
                        atol=1e-10,
                    )
                counts["csv_checked"] += 1
            else:
                summary = json.loads((work / name).read_text())
                summary.pop("protocol_sha256")
                compare_json(json.loads(expected), summary)
                counts["zoom_json_checked"] = True
    if counts["csv_checked"] != 39 or not counts["zoom_json_checked"]:
        raise ValueError("Incomplete reference set.")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="A new or empty output directory, outside the package",
    )
    work = parser.parse_args().out.resolve()
    if work.is_relative_to(ROOT) or (work.exists() and any(work.iterdir())):
        parser.error("Choose an empty output directory outside tlili/.")
    work.mkdir(parents=True, exist_ok=True)
    os.environ["TLILI_OUTPUT"] = str(work)
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path.insert(0, str(SCRIPTS))
    import banks, figure, kinematics, pair, registration, score, shape, zoom
    from layout import DATA, nuclear_tracks

    input_count = verify_inputs()
    print(
        "Verified input checksums. Rebuilding the phase-history controls and the paired observations.",
        flush=True,
    )
    intermediate = work / "intermediate"
    intermediate.mkdir()
    (work / "zoom").mkdir()
    registration.run()
    phase = pd.read_csv(DATA / "phase_tracks.csv.gz")
    origins = kinematics.issue(phase)
    roster_size = verify_roster(origins)
    origins.to_csv(intermediate / "origins.csv.gz", index=False, float_format="%.8f")
    phase_tables = pair.frame_tables(phase)
    for variant in ("primary", "geometry"):
        nuclei = nuclear_tracks(variant)
        delta = nuclei.groupby("track_id").frame.diff().dropna()
        if not delta.eq(1).all():
            raise ValueError("Discontinuous nuclear ID.")
        paired = pair.build(phase_tables, pair.frame_tables(nuclei), origins)
        paired.to_csv(
            intermediate / f"paired_{variant}.csv.gz", index=False, float_format="%.8f"
        )
    for scale, folder in SCALES.items():
        print(f"Rescoring {scale} predictions, ensembles and controls.", flush=True)
        score.run(DATA / scale, work / folder)
        banks.run(DATA / scale, work / folder)
        shape.run(DATA / scale, work / folder)
    for script in ("front", "front_census", "orientations", "timeweight"):
        runpy.run_path(str(SCRIPTS / f"{script}.py"))
    zoom.main()
    figure.draw(work / "results_calibrated/scores.csv", work / "Fig5.tif")
    report = compare_reference(work)
    report.update(
        input_files=input_count,
        hashed_origins_including_dim_frame=roster_size,
        figure="Fig5.tif",
    )
    (work / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
