"""Rebuild the paired cell forecasts, ensemble scores and controls in S1 Data."""
import argparse
import csv
import hashlib
import io
import json
import math
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import pandas as pd

from generator_comparison import add_to_archive
from review_controls import add_to_archive as add_review_controls

REPO = Path(__file__).resolve().parents[2]
KEY = ["frame", "track_id"]
PRIMARY = "results_calibrated/"
NOTE = "\n\nTlili paired observation study (Fig 5)"
MODELS = {"hour": "Previous hour", "half_hour": "Half previous-hour displacement",
          "point_mlp": "Continuous neural correction", "selected": "Selected candidate",
          "last": "Six times last 10-min displacement", "ridge": "Ridge correction",
          "mean64": "Mean of 64 candidates", "proposal": "Generator proposal",
          "zero": "Zero displacement"}


def records(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def encode(rows):
    if not rows:
        raise ValueError("An analytical table cannot be empty")
    dest = io.StringIO(newline="")
    writer = csv.DictWriter(dest, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return dest.getvalue().encode()


def flow_from_tracks():
    # The same fitted model outputs are issued for all nine realizations.
    # An unobserved endpoint must contribute to attrition counts as well.
    sys.path.insert(0, str(REPO / "tlili/scripts"))
    from kinematics import issue
    from pair import build, frame_tables

    inputs = REPO / "tlili/inputs"
    phase = pd.read_csv(inputs / "phase_tracks.csv.gz")
    nuclear = pd.read_csv(inputs / "nuclear_tracks.csv.gz", usecols=["frame", "primary", "x", "y"])
    nuclear = nuclear.rename(columns={"primary": "track_id"})
    origins = issue(phase)
    paired = build(frame_tables(phase), frame_tables(nuclear), origins)
    paired = paired[paired.origin_distance.le(2.5)]
    issued = pd.read_csv(inputs / "registered/issued.csv.gz", usecols=KEY).drop_duplicates()
    panels = {"all_controls": origins[KEY], "coverage_sample": issued}
    rows = []
    for cohort, keys in panels.items():
        subset = keys.merge(paired, how="left", on=KEY, validate="one_to_one")
        for frame, group in subset.groupby("frame", sort=True):
            phase_ok = group.phase_ok.eq(True)
            nuclear_ok = group.nuclear_ok.eq(True)
            rows.append(dict(cohort=cohort, frame=frame, issued=len(group),
                             matched=int(group.nuclear_id.notna().sum()),
                             phase_survives=int(phase_ok.sum()), nuclear_survives=int(nuclear_ok.sum()),
                             both=int((phase_ok & nuclear_ok).sum())))
    return rows


def write_archive(contents, path):
    with ZipFile(path, "w") as archive:
        for name, data in sorted(contents.items()):
            info = ZipInfo(name, date_time=(2026, 12, 2, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compresslevel=9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=REPO / "publication/S1_Data.zip")
    parser.add_argument("--tables", type=Path, default=REPO / "tlili/reference/tables.zip",
                        help="Directory created by tlili/reproduce.py or the numerical reference zip.")
    parser.add_argument("--out", type=Path, required=True, help="Destination zip file (must be new).")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new file")
    with ZipFile(args.base) as archive:
        contents = {f: archive.read(f) for f in archive.namelist()
                    if not f.startswith(("tlili/", "figures/Fig5")) and f != "SHA256SUMS.txt"}
    index = [row for row in records(contents["files.csv"])
             if not row["file"].startswith(("tlili/", "figures/Fig5"))]
    if args.tables.is_dir():
        def read(name):
            return (args.tables / name).read_bytes()
    else:
        with ZipFile(args.tables) as tables:
            source = {name: tables.read(name) for name in tables.namelist()}
        read = source.__getitem__

    def add(name, rows, unit, desc):
        contents[name] = encode(rows)
        index.append(dict(file=name, rows=len(rows), unit_of_observation=unit, description=desc))

    scores = records(read(PRIMARY + "scores.csv"))
    main_rows = [r for r in scores if r["scope"] == "coverage_sample" and r["variant"] == "primary"]
    fig_a = [r for r in main_rows if r["sample"] == "primary"]
    fig_b = [r for r in main_rows if r["sample"].startswith("block_")
             and r["model"] in ("hour", "half_hour", "point_mlp")]
    add("figures/Fig5A.csv", fig_a, "method and target channel",
        "Paired 60-minute endpoint errors (movie pixels); 868 origins in one MDCK movie.")
    add("figures/Fig5B.csv", fig_b, "time block, method and target channel",
        "Five successive groups of issue times in the same movie. First four contain five times, last contains four.")
    flow = flow_from_tracks()
    add("tlili/tlili_flow.csv", flow, "issue frame and forecast cohort",
        "Counts before matching and through complete ascertainment. Main frames 6 to 144; frame 150 is diagnostic.")
    group = "cohort, method, observer and analysis subset"
    sources = {
        "point": ("scores", group, "Registered scale. Complete paired comparison and tracker, radius, time and availability sensitivities."),
        "by_frame": ("by_start_time", "cohort, issue frame, observer and method", "Origin-weighted model losses at each of 24 issue times."),
        "equal_time": ("equal_time", "cohort, method and observer", "Equal weight on each of 24 issue times before square root."),
        "by_seed": ("by_seed", group, "Each training initialization evaluated separately; 3 draws per origin."),
        "agreement": ("observer_disagreement", "tracker and analysis subset", "Distribution of distances between two displacement estimates, in movie pixels."),
        "nearby_control": ("decoy_by_frame", "issue frame", "Paired MSE against the matched and a different nearby nucleus on the identical support (pixel squared)."),
        "front": ("front_census", "front band, observer and model", "Additional census of all eligible origins within 50 pixels of the visible front. Bands in pixels."),
        "bank": ("ensemble_scores", "candidate distribution", "Nearest-candidate error and fair energy score; both in movie pixels, squared components in pixel squared."),
        "angles": ("fixed_mean_angles", "rotation about the mean, degrees", "Unrotated and 11 rigidly rotated ensembles at registered scale; columns phase and nuclear are fair energy scores, in movie pixels.")
    }
    for name, (file, unit, desc) in sources.items():
        add("tlili/tlili_" + name + ".csv", records(read(PRIMARY + file + ".csv")), unit, desc)
    add("tlili/tlili_front_flow.csv", records(read("results/front_support.csv")), "depth band",
        "Eligible, matched and continuously observed origins by distance from the visible front at issue (pixels).")
    scale_rows = []
    for label, src in [("native", "results"), ("width", "results_nominal"), ("registered", "results_calibrated")]:
        for row in records(read(src + "/scores.csv")):
            if row["scope"] == "coverage_sample" and row["sample"] == row["variant"] == "primary":
                scale_rows.append(dict(input_scale=label, **row))
    add("tlili/tlili_scale.csv", scale_rows, "input scale, method and observer",
        "Identical target units throughout; inputs in unconverted pixels, width-based estimate, or registered physical scale.")
    add("tlili/tlili_camera.csv", records(read("results_nominal/orientations.csv")),
        "rotation angle, method and observer", "Four camera orientations with the width-based scale. Variant is the rotation angle in degrees.")
    add("tlili/tlili_zoom_flow.csv", records(read("zoom/flow.csv")), "zoom processing variant and issue frame",
        "S4 front crop; staged counts for both variants. All distances in the S2 coordinate system.")
    zoom = json.loads(read("zoom/summary.json"))["summary"]
    rows = []
    for variant, populations in zoom.items():
        for support in ("all", "common"):
            data = populations[support]
            for observer, stats in data["errors"].items():
                for rank, model in enumerate(stats["order"], 1):
                    rows.append(dict(zoom_variant=variant, support=support, observer=observer, model=model,
                                     origins=data["n"], rmse=stats["rmse"][model], rank=rank))
    add("tlili/tlili_zoom.csv", rows, "zoom variant, support, channel and method",
        "RMSE in full-movie pixels for phase, full-field nuclei and zoom nuclei. Common support is identical across both zoom variants.")

    # Some earlier tables use the same bare field name for a different quantity
    # (notably "matched"). Keep its earlier meaning and state the Tlili meaning.
    glossary = {}
    groups = [
        ("movie pixels", {"mae": "Mean Euclidean endpoint error.", "rmse": "Root mean squared Euclidean endpoint error.",
                           "rms": "Root mean squared distance between the two displacement vectors.",
                           "median": "Median inter-observer distance.", "p90": "90th percentile of inter-observer distance.",
                           "phase": "Phase-observer fair energy score after rigid rotation.", "nuclear": "Nuclear-observer fair energy score after rigid rotation."}),
        ("movie pixels squared", {"mse": "Mean squared Euclidean endpoint error.", "mean_mse": "MSE averaged equally across issue times.",
                                  "paired_mse": "Mean squared disagreement with the matched nucleus.", "wrong_mse": "Mean squared disagreement with a nearby different nucleus."}),
        ("count", {"origins": "Distinct issue-frame and cell-ID pairs.", "evaluations": "Forecast realizations evaluated.",
                   "times": "Distinct issue frames.", "issued": "Origins with eligible phase history.",
                   "matched": "Origins meeting the mutual start matching rule.", "both": "Matched origins continuously observed in both channels.",
                   "phase_survives": "Matched origins continuously observed in phase.", "nuclear_survives": "Matched origins continuously observed in nuclei.",
                   "n": "Matched, decoy and phase triplets with complete displacements.",
                   "all_phase_S2_start": "Phase:nuclear matches before the zoom-field filter.", "in_zoom": "Start pairs in the S4 crop.",
                   "three_at_start": "Full phase and nuclear pairs that also match zoom nuclei at issue.",
                   "fullpair_continuous_in_zoom": "Continuously observed full-field pairs in the crop.",
                   "fullpair_complete_among_matched": "Three-way matches with complete full-field paths.",
                   "zoom_complete_among_matched": "Three-way matches with complete zoom paths.", "all_complete": "Three-way matches with all paths complete."}),
        ("label/index", {"frame": "Zero-based frame at forecast issue.", "rank": "Ascending RMSE rank on the specified support.",
                         "cohort": "All controls or hash-selected origins.", "scope": "Forecast cohort.",
                         "model": "Issued forecast rule; see tlili/Guide.txt.", "observer": "Channel used to measure target displacement.",
                         "sample": "Analysis subset, or issue frame in the by-frame table.", "variant": "Linker, training seed, or camera rotation, depending on table.",
                         "subset": "Eligibility rule used to select the scored origins.", "tracker": "Nuclear tracking rule.",
                         "depth_band": "Distance band from the front in movie pixels at issue.", "distribution": "Original directed candidates or matched-radius random-angle control.",
                         "zoom_variant": "Green or green-excess processing of S4.", "support": "All valid origins per processing rule or their common intersection.",
                         "input_scale": "Native pixels, width-derived scale or registered scale."}),
        ("degrees", {"degrees": "Angle of rigid rotation about the candidate mean."})
    ]
    for unit, descriptions in groups:
        for column, meaning in descriptions.items():
            glossary[column] = (unit.replace("movie pixels", "movie pixels"), meaning)
    for channel in ("phase", "nuclear"):
        for coord in ("dx", "dy"):
            glossary["mean_" + channel + "_" + coord] = ("movie pixels", "Mean signed displacement along the indicated image axis.")
        for ending, unit, meaning in [("min_sq", "movie pixels squared", "Mean squared distance to nearest candidate."),
                                      ("nearest_rmse", "movie pixels", "RMSE of retrospectively nearest candidate."),
                                      ("energy", "movie pixels", "Finite-ensemble fair energy score.")]:
            glossary[channel + "_" + ending] = (unit, meaning)
    columns = {r["column"]: r for r in records(contents["columns.csv"])}
    for field, (unit, meaning) in glossary.items():
        previous = columns.get(field, {})
        definition = previous.get("definition", "").split("Tlili: ")[0].rstrip()
        old_unit = previous.get("unit", "").split(" | Tlili: ")[0]
        if not definition:
            old_unit = ""
        displayed_unit = old_unit if old_unit == unit else (old_unit + " | Tlili: " + unit if old_unit else unit)
        columns[field] = dict(column=field, unit=displayed_unit, definition=(definition + " " if definition else "") + "Tlili: " + meaning)
    added_columns = set().union(*(set(records(contents[row["file"]])[0])
                                  for row in index if row["file"].startswith(("figures/Fig5", "tlili/"))))
    if not added_columns <= glossary.keys():
        raise ValueError(f"Undocumented fields in Tlili tables: {added_columns - glossary.keys()}")
    contents["columns.csv"] = encode([columns[key] for key in sorted(columns)])

    sources_list = [r for r in records(contents["sources.csv"]) if r["dataset_doi"] != "10.5061/dryad.sk512"]
    sources_list.append(dict(data_creators="Tlili and colleagues", original_deposit="Collective cell migration without proliferation",
                             dataset_doi="10.5061/dryad.sk512", original_deposit_terms="CC0 1.0",
                             calculations_in_this_study="Paired hourly predictions from phase history; S1 and S2 endpoints, S4 zoom and S3 registration. Article DOI 10.1098/rsos.172421."))
    contents["sources.csv"] = encode(sources_list)
    contents["files.csv"] = encode(index)
    readme = contents["README.txt"].decode().split(NOTE)[0].rstrip()
    new_note = """
One acquisition, 157 frames at 10-min intervals. The forecast is issued from seven past/current phase positions and is held fixed for 60 min. S1 and S2 denote Tlili's full-field phase and nuclear movie names, not the names of this article's supplements. The immediate forecast targets are displacements in the coordinate system of each channel. Rows reuse cells and times; training initializations and candidate draws are not biological replicates. The two paired outcomes must be observed throughout the forecast window. Frame 150 is excluded from the primary comparison because of fluorescence dropout at frame 151.

See tlili/Guide.txt for the dictionary specific to these files. Fig5A and Fig5B have one row per displayed marker. MSE is the arithmetic mean of squared Euclidean distances across starts and issues. RMSE is its square root. For nine-model comparisons each selected origin has three initialization by three generation runs. Only the targets change between the paired channels. Radius and track-definition sensitivity analyses and S4 zoom data do not establish expert identities.
"""
    contents["README.txt"] = (readme + NOTE + "\n" + new_note.strip() + "\n").encode()
    guide = """Tlili paired-observer tables. See files.csv for population, row counts and units by table.
Model codes: """ + "; ".join(k + " = " + v for k, v in MODELS.items()) + """.
frame = zero-based index of forecast issue; sample = support label (by_frame: integer issue frame). scope/cohort: all_controls = complete eligible simple forecast panel; coverage_sample = hash-selected origins; front_census = separate near-front cohort. variant = primary nuclear linker or geometry-only linker; in by_seed it is the training seed; in camera it is rotation in degrees. Observer = phase or nuclear endpoint, texture = alternate phase landmark; zoom is the S4 nuclear endpoint. tracker denotes the nuclear linking rule. For all counts an origin is a cell landmark at a given issue time. Multiple times can include the same cell.
origins = distinct origins; evaluations = number of origin by forecast-realization rows. rmse, mae, rms, median, p90, mean_phase_dx/dy and mean_nuclear_dx/dy are in S1/S2 movie pixels. MAE = mean Euclidean distance. mse, mean_mse, paired_mse and wrong_mse are in squared pixels. rank = ascending RMSE. The by_frame table supports reconstructing Fig 5 by weighting MSE with evaluations, before taking its square root.
primary = all complete matched origins at frames 6 through 144 and start separation <=2.5 px. shared_trackers = origins eligible under both nuclear linkers; radius_1p5/radius_3p5 change the start-radius cap; path_close requires maximum subsequent separation <=3 px; alternate_starts leaves a two-hour gap between successive issue times; include_dim allows issue at frame 150. block_1 to block_5 index successive scheduled issue times; drop_i omits that block; first_8/last_8 use the first/last eight times. single_observer_support requires continuity of the named observer; texture_shared uses the alternative phase observer on common support. subset has the same meaning as sample for agreement.
issued = eligible phase histories; matched = unambiguous at issue; phase_survives/nuclear_survives = matched origins with a continuous track in the channel; both = both tracks continuous. Two channel counts overlap. A nearby-control row has n valid triplets, paired_mse with the matched nucleus and wrong_mse with a different spatially nearby nucleus. Depth bands are distance from the visible front at issue in movie pixels; [a,b) includes a and excludes b. No endpoint-proximity restriction is applied to the primary comparison.
distribution = directed generator or random_angles (same radii about proposal, resampled angles); *_min_sq = mean squared distance to nearest member; *_nearest_rmse is its root; *_energy = fair energy score. In angles.csv, degrees gives rigid rotations about the ensemble mean, phase/nuclear are the resulting fair energy scores. These rotations preserve pair distances and mean. In equal_time, times counts issue frames.
input_scale = native (screen pixels), width (3.831 µm/px), registered (3.817 µm/px); the training archive scale is 0.73 µm/px. S4 zoom_variant = green intensity or excess green after subtracting the mean of red and blue. support = all available per variant or common intersection. In zoom_flow: all_phase_S2_start counts full-field phase:nuclear pairs at issue; in_zoom additionally requires the zoom field; fullpair_continuous_in_zoom requires complete full-field trajectories there; three_at_start counts successful three-way start matches; fullpair_complete_among_matched and zoom_complete_among_matched count complete full and zoom paths separately; all_complete requires both. At five issue frames the same registered crop of the original movie provided a third image readout. The zoom is not an independent experiment.
"""
    contents["tlili/Guide.txt"] = guide.encode()
    add_to_archive(contents, index, encode, records)
    add_review_controls(contents, records(contents["files.csv"]), encode, records)
    contents["SHA256SUMS.txt"] = "".join(hashlib.sha256(data).hexdigest() + "  " + name + "\n"
                                              for name, data in sorted(contents.items())).encode()
    check = pd.DataFrame(records(read(PRIMARY + "by_start_time.csv")))
    check = check[check.scope.eq("coverage_sample")].astype({"sample": int, "mse": float, "evaluations": int})
    for row in fig_a + fig_b:
        points = check[check.model.eq(row["model"]) & check.observer.eq(row["observer"])]
        if row["sample"] != "primary":
            block = int(row["sample"].split("_")[1])
            points = points[((points["sample"] // 6 - 1) // 5 + 1).eq(block)]
        actual = math.sqrt(np.average(points.mse, weights=points.evaluations))
        if not math.isclose(actual, float(row["rmse"]), rel_tol=1e-12):
            raise ValueError("Fig 5 does not agree with the issue-time losses")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_archive(contents, args.out)


if __name__ == "__main__":
    main()
