# Sensitivity of epithelial-motion forecast comparisons

Four secondary analyses examine whether forecast comparisons depend on when a forecast starts, how the endpoint is identified, how traction is reconstructed, or whether the same fields were studied previously. The main forecast scores were known when these checks were designed. MDCK Edge denotes the Edge recording series of Madin–Darby canine kidney epithelial cells in the LaChance dataset. A forecast origin is the tracked cell and frame from which its six-interval displacement is predicted. The [study definitions](../study/README.md#reading-the-figures-and-tables) explain coordinate units, root mean squared error (RMSE) and retrospective candidate selection. All issued forecasts remain fixed.

## Run from a clean checkout

From the repository root, use Python 3.12 with NumPy, SciPy and pandas installed. The validated environment is listed in [requirements.txt](requirements.txt). Run the following commands in an activated environment.

```sh
python -m pip install -r sensitivity/requirements.txt
python -B sensitivity/replay_all.py results/sensitivity
```

Choose a new output directory. After installation the replay works offline. It verifies the input checksums, reads the 27 files of issued Edge predictions from `study/modules/historical/input/`, and compares eight resulting tables against the numerical references in this directory. Edge comparisons give each recording equal weight. The traction analysis summarizes islands, and the DCIS.COM analysis summarizes biological repeats after equal weighting of the four conditions. Repeated forecast fits, candidate draws, frames and cells within one movie share observations.

| Experiment | Inputs and comparison | Interpretation |
|---|---|---|
| **Start frames and weighting** (`edge_time/`) | Three original Edge movies and five previously examined additional movies, six fits evaluated on each. Within each fit, compare a continuous ridge correction and a validation-selected discrete forecast against the issued base. Evaluate all available start frames and the restricted set of frames 18–24, each with equal weights per origin and then with equal weights per frame. Repeat while omitting each movie. | In the original three movies, the small positive gain for ridge changes sign when starts are restricted to the shared window. Common frame indices can still represent different biological times. |
| **Endpoint coordinates and identities** (`edge_positions/`) | Three Edge movies, 27 files of issued predictions. Compute the smallest bound on coordinate offsets sufficient to erase a within-movie squared-error difference and perturb the assignment of observed endpoints within reciprocal nearest-neighbor pairs. | These are conditional sensitivity bounds. Estimating the frequency of true identity switches or the size of real position errors would require independent tracking measurements. [Perturbation definitions](edge_positions/METHODS.md) |
| **Traction reconstruction** (`traction/`) | Twenty-two MDCK islands, 398 scored frames and 92,003 locations over time per reconstruction. Compare observed associations for the registered traction map, three rotated maps and one shifted in time across five reconstructions. | The recording bootstrap quantifies variation across the archived islands. The unknown measurement-error amplitude limits physical interpretation. [Measurement details](traction/METHODS.md) |
| **Previous field use** (`dcis_reuse/`) | Two DCIS.COM biological repeats, 39 fields each and four conditions. Split repeat 2 into 12 fields used in an earlier evaluation and the remaining 27. Use equal field weights within condition and equal condition weights within repeat. | The continuous correction improves on the base in both subsets and in repeat 3. Selecting the nearest finite candidate increases the error relative to that correction. |

## Files and underlying data

`inputs.sha256.json` identifies the tables, geometry and files of previously issued predictions. `reference/` contains the eight reference result tables. The scripts reproduce these tables from the packaged sufficient statistics and issued predictions. They do not retrain the original neural generator or reconstruct traction from raw microscopy. [Sources, attribution and modifications](SOURCES.md)

To regenerate the three compact geometry arrays, download `MDCK_Edge_XMLs.zip` from the LaChance data deposit and keep the issued packets in the standard checkout layout. The script verifies the original ZIP checksum before parsing the track coordinates.

```sh
python -B sensitivity/edge_positions/prepare_geometry.py MDCK_Edge_XMLs.zip regenerated-geometry
```
