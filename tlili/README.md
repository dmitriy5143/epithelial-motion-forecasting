# Paired motion measurements in the Tlili MDCK movie

This analysis asks how the ranking of fixed-origin, 60-minute displacement forecasts changes when two observers measure the same movement. A phase-contrast landmark and a fluorescent nuclear marker supply independent image channels from one previously examined field. Their positions and temporal identities are assigned algorithmically. Repeated starts, time blocks and fluorescence crops all belong to the same recording.

## Run the analysis

Use Python 3.12 with the versions in [requirements.txt](requirements.txt). From the repository root, run the following commands. The output directory must be new or empty and outside `tlili/`.

```sh
python3.12 -m venv .venv-tlili
.venv-tlili/bin/python -m pip install -r tlili/requirements.txt
.venv-tlili/bin/python tlili/reproduce.py --out ./tlili-results
```

The run reads only packaged inputs and requires no network after installation. It validates their SHA-256 digests, refits two affine registrations from matched tiles, constructs the four motion controls from the observed phase histories, matches the two sets of tracks, scores all eligible releases and generates `Fig5.tif` (RGB, LZW, 450 dpi). It checks 38 main and sensitivity CSVs, the cropped-field flow table and the nested crop summary against deposited reference values. The output includes the verification counts, generated paired endpoints and per-origin ensemble losses. Use `tlili-results/verification.json` to inspect the check. The checked tables are also available directly in [tables.zip](reference/tables.zip).

The standalone analysis keeps `Fig5.tif` and the S1 Data identifiers `Fig5A` and `Fig5B`. [Manuscript Figure 6](../publication/figures/Fig6.tif) displays the same measurements in a 600 dpi layout. Use the [journal figure build](../publication/README.md#reproduce-the-comparisons) for all six plates. To use the newly calculated Tlili table alone, run the command below in the journal environment. Append `--font "DejaVu Sans"` if Arial is unavailable.

```sh
python -B publication/draw_tlili.py tlili-results/results_calibrated/scores.csv tlili-results/Fig6.tif --report tlili-results/paired_observations.json
```

The starting materials for this evaluation are tracked positions, texture displacements, tile correspondences, and previously issued forecasts and candidate coordinates. A reviewer can change the matching, scoring, temporal weighting or spatial strata without fitting a prediction model. The evaluation does not estimate new model weights. See the [original experiment](https://doi.org/10.1098/rsos.172421), [open data](https://doi.org/10.5061/dryad.sk512), and [archive mirror](https://zenodo.org/records/4991621) for the source images and calibration data.

## Observers and units

S1 and S2 cover 157 frames spaced 10 min apart. At each sixth frame from 6 to 150, the phase track must be present at seven consecutive frames through issue time. Four controls predict zero displacement, the previous 60-minute displacement, half that displacement or six times the previous 10-minute displacement. A deterministic SHA-256 ordering of `(frame, phase ID)` selects 64 origins per issue time for the fixed learned forecasts. The primary panel uses 24 start times through frame 144; the final issued cohort provides a sensitivity check through a dim nuclear frame. The observed denominator is 48,592 shared origins for the controls and 868 for the complete model panel. Three training seeds and three draw offsets per origin are repeated numerical realizations.

At issue time, a match must be the mutual nearest phase–nuclear pair and must lie within 2.5 movie pixels. The nearest distance must be at most two thirds of the second-nearest distance in both directions. Each 60-minute target uses the difference between the starting and ending position of its own observer. Primary evaluation requires continuous tracks in both channels through the endpoint. Errors are Euclidean distances in exported movie pixels. Physical scaling for the learned forecasts comes from a 10.4-µm density grid and matched density tiles. The fitted scale of 3.817 µm per movie pixel was obtained after the initial analysis using the published density grid. Endpoint errors played no part in the calibration. Pixel and approximate strip-width calibrations provide transport sensitivities. The front census and quarter-turn transformations are exploratory comparisons. Registration measures image correspondence; independent landmark and identity errors remain unknown.

## Input and output guide

| Inputs | Contents |
|---|---|
| `phase_tracks.csv.gz`, `phase_texture.csv.gz` | Phase landmark coordinates and front distance; optical-flow displacement on phase texture |
| `nuclear_tracks.csv.gz` | Frame, shared detection coordinates and detection ID, with nuclear temporal IDs under the primary and geometry-only rules |
| `registered/`, `width_estimate/`, `native/` | Per-origin forecast vectors and 64 candidate coordinates, separately for 3 seeds × 3 draw offsets at each scale |
| `front/`, `orientation/` | Forecasts for all phase origins within 50 pixels of the moving front; predictions under four fixed coordinate rotations |
| `s4_pseudotracks*.csv.gz`, `zoom_protocol.json` | Tracked coordinates from two color treatments of the overlapping zoom and its five designated issue times |
| `registration/` | Channel frame registration, calibrated density-grid and zoom tile coordinates, and reference geometry |

| Generated files | Interpretation |
|---|---|
| `results_calibrated/scores.csv` | Primary point-forecast errors. Select `scope=coverage_sample`, `sample=primary`, `variant=primary`; `phase` and `nuclear` denote the two independently scored observations. `all_controls` covers the larger four-control panel. |
| `results_calibrated/contrasts.csv`, `observer_disagreement.csv`, `support_by_frame.csv`, `attrition.csv` | Paired differences in mean squared loss, disagreement between measured endpoints, issue-to-endpoint counts and dependence of retention on past movement and front depth |
| `results_calibrated/ensemble_scores.csv`, `fixed_mean_angles.csv`, `fixed_mean_blocks.csv` | Nearest-candidate RMSE and fair energy score; directional controls with identical candidate radii; rotation of a bank at fixed centroid and spread |
| `results_calibrated/front_census.csv`, `equal_time.csv`, `by_seed.csv` | All origins within 50 pixels of the front, equal weighting of issue times and per-seed errors |
| `results/`, `results_nominal/` | Pixel-native and approximate strip-width analyses, respectively; the latter also contains the orientation sensitivity |
| `zoom/flow.csv`, `zoom/summary.json` | S4 support and four-control scores on the overlapping crop for green-channel and green-excess tracks, their joint support and each issue time |
| `registration.json`, `intermediate/` | Independent affine fits and their held-out errors; public origin, control and paired-target tables regenerated during evaluation |

**Manuscript Figure 6.** Sensitivity of 60-minute endpoint error to the motion measurement in the Tlili MDCK movie. (A) Root mean squared error for nine forecasts on the same 868 phase–nuclear origins, evaluated separately against phase-landmark and nuclear-marker displacements. (B) Error for three forecasts in five consecutive blocks from the same recording. Solid lines show phase landmarks and dashed lines show nuclear markers. Error is measured in exported movie pixels.
