# Epithelial motion forecasts, candidate coverage and mechanics

This directory rebuilds the point, ensemble, traction and observer comparisons. The six figures cover three tasks. We forecast a cell’s displacement over six observation intervals from its starting frame, forecast local tissue velocity over the next interval, and compare subsequent velocity errors with earlier traction measurements. [Six figures and principal tables](results/README.md) · [Figure captions](CAPTIONS.md) · [Study populations and prior use](PANEL_PROVENANCE.md) · [Data sources and terms](DATA_SOURCES.md)

## Reading the figures and tables

| Term or table label | Meaning in this study |
|---|---|
| MDCK Edge | TrackMate cell trajectories from the recording series named Edge in the LaChance dataset. MDCK stands for Madin–Darby canine kidney. |
| Forecast origin | A cell and frame, or a field location and frame, at which a prediction is issued. Subsequent observations provide the target for scoring. |
| Candidate set ($K=64$) | Sixty-four possible displacements or velocities drawn for one origin. In filenames and table keys, `k64` denotes the set size. |
| Retrospective closest candidate (“oracle”) | The candidate with the smallest error after the target has been measured. An issued selector commits to a candidate using only information available at the origin. |
| RMSE | Root mean squared error. For cell displacements, square the Euclidean endpoint distance, average over observations, and take the square root (native pixels). The field comparison averages squared velocity errors over observations **and both vector components** before taking the square root (µm/min). |
| Fair energy score | The ensemble's average distance to the observed vector minus half the average distance over distinct candidate pairs. Lower values indicate better distributional forecasts. |
| Scalar memory and persistence | Persistence carries forward the last measured velocity. Scalar memory also uses the change between the two most recent completed velocities. |
| Forecast residual | The observed vector minus the vector predicted at the corresponding origin. In the field experiment, errors measured on training recordings supply the candidates’ corrections. |
| Recording mean (`macro`) | Each recording contributes equal weight to the named summary. The methods for each panel specify the order of averaging over candidates, observations, recordings and experimental groups. |

## Reproduce the tables and figures

From this **study** directory, use Python 3.12. The following commands work on macOS or Linux. On Windows use the interpreter under the virtual environment’s Scripts directory.

~~~sh
python3.12 -m venv ../study-env
../study-env/bin/python -m pip install -r requirements-imaging.txt
../study-env/bin/python -B modules/forecast/rebuild_ssbd.py ../study-cache/images ../study-cache/fields --fetch
../study-env/bin/python -B reproduce.py ../study-results --ssbd-fields ../study-cache/fields
~~~

The first data command fetches 273 source TIFFs directly from SSBD, verifies each SHA-256, and measures the two-dimensional motion fields for three recording dates. The provider licenses these images under CC BY-NC 4.0. Retain the cache for subsequent runs. With the original TIFFs already in the indicated tree, omit the fetch option to recompute the fields offline. The final command works offline and requires a new results directory. The bundled numerical inputs, code and metadata can be verified without accessing the network or installing third-party Python packages.

~~~sh
python3.12 -B reproduce.py --verify-only
~~~

| Output directory | Recalculation and principal outcomes |
|---|---|
| historical | Issued points and retrospective best candidate on MDCK Edge, endpoint losses in external DCIS.COM repeats, finite-training sensitivity, held-recording kinematics, functionals and mechanical perturbation scenarios |
| controls | Fair ensemble energy scores at matched forecast means, and scalar lag controls |
| forecast | Source held-recording refits, frozen point predictors, the three-date candidate comparison in the Systems Science of Biological Dynamics database (SSBD), and associations between prior traction and subsequent forecast error |
| observers | Texture and cell-centroid velocities measured on the same Devany image windows and scored with identical issued predictions |
| figures | Six numbered 300-dpi TIFFs plus the figure index. PNG source plots remain alongside the numerical tables. |

Historical inputs include measured targets, issued vectors, retained example-level scores and sufficient statistics as specified per panel. These support reanalysis of the reported contrasts. The [27 saved candidate arrays](../ensembles/README.md) permit exact rescoring of the original draws on the three MDCK Edge recordings. Model retraining would require the original training state. The runner performs the source-island inference and specified regression fits, new SSBD candidate draws, and paired Devany optical remeasurement. The publicly deposited biological data and the independent units of analysis are identified in the module notes. [Historical tables](modules/historical/SOURCES.md) · [Temporal and directional controls](modules/controls/SOURCES.md) · [Field methods](modules/forecast/README.md) · [Paired observers](modules/observers/SOURCES.md)

A [record of the numerical checks](REPRODUCTION_CHECK.json) gives the number of reconstructed images, tables, figures and comparison tolerances observed in a clean replay. Differences in installed fonts can affect plot pixels without changing the computed numbers.
