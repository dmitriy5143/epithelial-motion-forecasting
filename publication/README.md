# Supporting materials for the epithelial motion forecasting study

The study compares two forecasts made from time-lapse microscopy. One predicts where an individual cell will move over the next hour. The other predicts the local velocity of an epithelial sheet over its next imaging interval. The evidence below links each comparison to the observations on which it was evaluated.

**Russian manuscript** · [Download the Word file](Manuscript_RU.docx). The figure captions are in the manuscript. The six figures are available below as separate TIFFs.

**Reproducibility.** The manuscript and supplement cite v0.5.1. We [refitted the MDCK Edge point predictors from published coordinates](../refit/displacements/HISTORICAL.md#evidence-from-release-verification) for seed 7. We retrained both generators and their selection rules from the saved numerical inputs for seeds 7, 42 and 123. S1 Data retains the same numerical values and file identifiers as in v0.5.0.

**Supplementary methods in Russian** · [Read the PDF](S1_Text.pdf) · [Download the editable Word file](S1_Text.docx). Section 2 compares two conditional generators and reports a separate refit using only individual cell tracks. Section 7 links each hypothesis to its controls and experimental units. Section 8 describes the paired measurements in the Tlili recording and compares the same four kinematic rules on the historical MDCK Edge films.

**Numerical data** · [Download S1 Data](S1_Data.zip). Its 63 analytical tables include figure and table values, results by recording, frozen coefficients and the additional control comparisons. The archive also contains a file index and variable definitions. [External velocity fields and checksums](../transfer/README.md) · [Download the versioned field archives](https://github.com/dmitriy5143/epithelial-motion-forecasting/releases/tag/v0.1.0).

In the data tables, `Source` and `Islands` denote the 22 islands from the Saraswathibatla datasets. `GigaDB` and `Zaritsky` refer to the same ten wound-healing recordings. `SSBD265` identifies the three Matsuda recording dates from deposit 265. In the field archive filenames, `known` denotes the Heinrich tissues. [Source datasets and identifiers](../study/DATA_SOURCES.md)

## What each comparison establishes

| Question | Evidence | Scope of the comparison |
| --- | --- | --- |
| Does a candidate that falls close to the observed endpoint identify a better forecast in advance? | [Three MDCK recordings](../study/results/historical/edge_macro.csv) · [Two DCIS.COM evaluation repeats](../study/results/historical/dcis_by_biological_repeat.csv) · [Earlier field use](../sensitivity/reference/dcis_reuse/by_subset.csv) | The MDCK recordings were used during development. DCIS.COM evaluates a procedure calibrated on repeat 1. Scoring the closest candidate after observation and selecting one before observation use different information. |
| Does the spatial model improve on recent velocity history, and is its proposed relaxation visible in the tissue? | [Paired island comparisons](../study/results/historical/physics_velocity_contrasts.csv) · [Lagged history control](../study/results/controls/lag_contrasts.csv) · [Observed and time-shifted transitions](../study/results/historical/functional_macro.csv) | The spatial comparison covers 22 islands. The relaxation test compares the fitted functional on observed transitions with time-shifted transitions. |
| How much does the direction of the sampled corrections contribute? | [Previously examined recording sets](../study/results/historical/k64_by_dataset.csv) · [External conditions](../transfer/manuscript_table.csv) · [Documented experimental subgroup](../transfer/known/middle_density_groups.csv) | The external data comprise two Wolf recordings and 68 Heinrich tissues. Near-retention of the retrospective gain and a change in the energy score at a common centre describe different properties of the same forecast. |
| Is measured traction informative about the magnitude or direction of subsequent errors? | [Traction by dataset and predictor](../study/results/forecast/traction_macro.csv) · [Vector forecast under perturbations](../study/results/historical/mechanical_by_scenario.csv) · [Reconstruction sensitivity](../sensitivity/reference/traction/summary.csv) | The error-magnitude analysis covers 22 source islands and one additional Bera island. The perturbations test sensitivity to specified measurement errors. Their amplitudes would require independent calibration to estimate the actual uncertainty. |

### Individual cell forecasts

“MDCK Edge” is the name of the recording series. In the [main comparison](../refit/displacements/EDGE_INPUTS.md#cohort-and-timing), we selected cells separately in each of ten recordings. The initial search rectangle around the first-frame coordinate medians was empty in all ten. We therefore ranked cells by Euclidean distance from those medians, scaling each axis by its sample standard deviation. We retained the closest 8% of first-frame cells, rounding up within each recording. The fixed groups comprised 5,439 of 67,952 first-frame identifiers in total. We used neither subsequent motion nor distance to the tissue boundary to select cells.

We used five recordings for training, two for validation and three for evaluation. Each scored window covered 13 consecutive positions of one cell at 10-minute intervals. We issued the forecast at the seventh position and scored the displacement over the following hour. The recording split and the [nested training procedure](../refit/displacements/HISTORICAL.md#fitting-design) are described in Section 2 of S1 Text.

On three previously examined MDCK Edge recordings, the diffusion and five-component Gaussian mixture generators each produced 64 candidate displacements for the same forecast origins. When a rule chosen on validation data selected one candidate before the endpoint was measured, recording-averaged RMSE was 20.90 and 20.83 native pixels, respectively. The shared starting forecast scored 20.67 pixels. Selecting the closest candidate after measuring the endpoint gave 5.48 and 5.79 pixels, respectively. The exact conditional mean of the mixture scored 20.682 pixels, compared with 20.850 for the mean of its 64 sampled displacements. The comparison tests whether the selection gap occurs in both families on these recordings. [Diffusion candidates](../ensembles/README.md) · [Gaussian mixture vectors and conditional means](../ensembles/mixture/README.md)

In a separate refit, we sampled training and validation windows across the entire field of view. A ridge regression predicted displacement from the six preceding steps of the focal cell. For evaluation we used the same 9,000 forecast origins per recording as in the main comparison for seed 7. The Gaussian mixture's validation-selected candidate scored 23.602 pixels against 24.317 for the ridge starting forecast, improving all three evaluation films. Diffusion gave 24.345 pixels. The hindsight errors were 6.204 and 6.284 pixels for diffusion and the mixture. A [follow-up analysis](../refit/displacements/reference/track_only_centers_diagnostic.csv) compared the exact mixture mean (23.236 pixels) with the archived starting forecast based on a richer set of predictors (20.357 pixels). Both use the same forecast origins in this single-seed check. The improvement over the track-only ridge therefore depends on which starting forecast is used for comparison. [Source-track protocol, fitting code and results](../refit/displacements/)

On the historical MDCK Edge recordings, the learned base scored 20.672 pixels and repeating the previous hour scored 34.157. The learned base had lower error than all four kinematic rules on each film. In the Tlili recording, repeating the previous hour ranked first by both phase and nuclear tracking. Pixel units are specific to each collection. The comparison across acquisitions concerns the ranking of methods. [Kinematic and statistical controls](../controls/README.md)

### External velocity fields

The Wolf and Heinrich velocity collections come from the same laboratory. The Heinrich starting-density subgroup documents five experimental preparations per size and 16 tissues per size. Some preparations contributed tissues of both sizes. Sampling more locations or frames increases the number of scored forecasts within the same experimental material. [External measurement, aggregation and replication details](../transfer/RESULTS.md)

## Figures

The gallery follows the manuscript order. The filenames in [S1 Data](S1_Data.zip) are stable identifiers. The table maps each manuscript figure to the matching files inside that archive.

| Manuscript | Comparison | S1 Data files |
| --- | --- | --- |
| 1 | Forecasts and closest matches at two scales | `observations/edge_movies.csv`, `island_velocity.csv` and `historical_ensemble_recordings.csv` in the same folder, plus the [velocity map and attribution](overview/) |
| 2 | Individual cell endpoints | `figures/Fig1A.csv`, `figures/Fig1B.csv` |
| 3 | Island velocities and model functional | `figures/Fig2A.csv`, `figures/Fig2B.csv` |
| 4 | Transfer to other recordings | `figures/Fig3.csv` |
| 5 | Traction and error | `figures/Fig4A.csv`, `figures/Fig4B.csv`, `figures/Fig4C.csv` |
| 6 | Two measurements in one movie | `figures/Fig5A.csv`, `figures/Fig5B.csv` |

### Figure 1. Forecast accuracy and the closest match in hindsight at two scales of epithelial motion

![Forecast accuracy and the closest match in hindsight at two scales of epithelial motion.](figures/previews/fig1.png)

A. Seven observed positions define the history of one cell. The diamond marks the candidate chosen before measurement. The ring marks the closest of 64 candidates after measurement (cross). The sketches show a subset. Across three MDCK recordings, the root mean squared error (RMSE) was 20.67 pixels for the baseline, 20.90 for the selected candidate and 5.48 for the closest candidate. B. Both models used the preceding two intervals to predict velocity at the marked site. The map shows the latest interval. Teal dots indicate neighboring sites schematically. Bars show mean reductions in component RMSE across 22 islands, each held out in turn. C. We tested the endpoints in A and, separately, 64 velocities formed by adding errors from other islands to the local forecast in B. Each correction rotates independently around the baseline (square), retaining its length, color and symbol. The table scores the closest candidate after measurement. MDCK, Madin–Darby canine kidney. Velocity map redrawn from A. Saraswathibatla, Low density islands, island 1, frames 7–8 (CC BY 4.0, doi:10.6084/m9.figshare.12158757.v1).

[Download Figure 1 as TIFF](figures/Fig1.tif) · [Velocity map, original measurements and CC BY 4.0 attribution](overview/#velocity-map)

### Figure 2. Endpoint errors for individual cell forecasts

![Endpoint errors for individual cell forecasts.](figures/previews/fig2.png)

A. Six-interval forecasts for selected cells in the MDCK Edge recordings. Navy bars show forecasts issued before observing the endpoint. Orange bars show the closest of 64 candidates to the observed endpoint, using either the generated directions or random directions with the same correction lengths. The three previously examined recordings have equal weight. B. DCIS.COM cells in two biological repeats. The rule fitted on repeat 1 produced a continuous forecast. The orange bar shows the error of the candidate closest to this forecast, chosen before the endpoint was observed. Twelve of 39 fields in repeat 2 had previously been analysed. In both panels, root mean squared error (RMSE) measures the endpoint displacement error in the native coordinate units of each dataset.

[Download Figure 2 as TIFF](figures/Fig2.tif)

### Figure 3. Velocity prediction and the model functional on 22 epithelial islands

![Velocity prediction and the model functional on 22 epithelial islands.](figures/previews/fig3.png)

A. Positive values indicate lower component root mean squared error (RMSE) for the first method in each comparison. Persistence predicts that velocity will remain constant. The mean and conditional 95% bootstrap interval are calculated across recordings with predictions held fixed. B. The model functional decreased in all 398 model updates. The fractions for the observed and time-shifted fields were averaged with equal weight per recording. The paired difference between those fractions was 0.97 percentage points (conditional 95% interval −2.05 to 3.97).

[Download Figure 3 as TIFF](figures/Fig3.tif)

### Figure 4. Velocity forecasts on 70 external MDCK recordings

![Velocity forecasts on 70 external MDCK recordings.](figures/previews/fig4.png)

Wolf contributed one control and one electrically stimulated tissue sampled every 10 min. Heinrich contributed 45 small and 23 large expanding tissues sampled every 20 min. A. Component root mean squared error (RMSE) across the two velocity components in µm/min. The minimum in each condition is outlined. B. Percentage of the gain over scalar memory retained after randomizing correction directions. Gain is measured using the closest of 64 candidates to the observed velocity. Values above 100% indicate a slightly lower error for the randomized ensemble. C. Positive values indicate a lower fair energy score for directed corrections than for randomized corrections at the same expected centre. Points in panels B and C follow the row order in panel A. For Heinrich, tissues receive equal weight within a source block and blocks receive equal weight within size. The two Wolf recordings do not estimate a treatment effect.

[Download Figure 4 as TIFF](figures/Fig4.tif)

### Figure 5. Traction, forecast error and reconstruction sensitivity

![Traction, forecast error and reconstruction sensitivity.](figures/previews/fig5.png)

A. Partial Spearman correlations between prior traction magnitude and subsequent velocity error magnitude, adjusted for prior speed, persistence error and radial position. Frame correlations were summarized by the median for each recording. Circles show the mean across 22 islands. Diamonds show one Bera tissue. B. Relative increase in velocity root mean squared error (RMSE) when mechanical predictors were added to the kinematic model. The diamond shows the nominal reconstruction. Each circle is the mean paired change across the 22 islands for one of eight joint perturbation scenarios. C. Correlations for the three-bin forecast after reconstructing traction with aligned component axes. For each draw we perturbed the measured bead displacements using spatially correlated position errors in the loaded and reference frames (standard deviation 0.20 pixels per component). The measured velocities and forecast errors were held fixed. Panel A uses the original traction maps. Error bars in A and C are conditional 95% bootstrap intervals over the 22 islands.

[Download Figure 5 as TIFF](figures/Fig5.tif)

### Figure 6. One-hour displacement forecasts scored against two measurements in one MDCK movie

![One-hour displacement forecasts scored against two measurements in one MDCK movie.](figures/previews/fig6.png)

A. Root mean squared endpoint error for nine methods at the same 868 origins. Circles show errors measured against dark phase-image landmarks. Diamonds show errors measured against fluorescent nuclear centers. The two endpoints are measured from their respective positions at issue. B. Three point forecasts across five successive time blocks in the same recording. Solid lines show phase-based errors and dashed lines show nucleus-based errors. Smaller values indicate more accurate forecasts. One movie pixel corresponds to 3.817 µm. MLP, multilayer perceptron.

[Download Figure 6 as TIFF](figures/Fig6.tif) · [Paired measurements and checks](../tlili/README.md)

## Reproduce the comparisons

Use Python 3.12 from the repository root. On macOS or Linux, create and activate a virtual environment.

~~~sh
python3.12 -m venv .venv
. .venv/bin/activate
~~~

On Windows PowerShell, run `py -3.12 -m venv .venv` and then `.\.venv\Scripts\Activate.ps1`. Install the pinned packages and select a new output directory. Once dependencies are installed, the figure build uses only the files in the repository.

~~~sh
python -m pip install -r publication/requirements.lock.txt
python -B publication/build_figures.py journal-figures
~~~

The build runs both numerical checks. [verify_data.py](verify_data.py) validates the archive manifest and recalculates the main results from the recording, field and interval tables. [verify_forecasts.py](verify_forecasts.py) reconstructs the five frozen rules from the two parameter tables in S1 Data and checks their output on 360 velocity pairs, including zero speed, speed-bin boundaries and clipping of velocity changes.

The output includes six TIFFs, PNG previews, the source table digests for Figures 2–5 and a report on paired observations in Figure 6. The build verifies the [reference hashes](figure_checksums.json), checks the dimensions, resolution, colour mode and compression of each new TIFF, and records the image hashes in `checks.json`. To require all six hashes to match, use a fresh directory and append `--exact`.

~~~sh
python -B publication/build_figures.py journal-figures-exact --exact
~~~

The [reference TIFFs](figures/) were rendered on macOS with Arial Regular and Bold. Font files and rendering libraries can affect the image bytes. If Arial is unavailable, the scripts can render with DejaVu Sans. The overview also supports Liberation Sans. These alternatives retain the numerical checks. No fonts are distributed.

The [overview script](overview/) uses the recording tables and a measured velocity map. [make_figures.py](make_figures.py) retains the original S1 Data numbering for its four plots. The build maps these to Figures 2–5. [draw_tlili.py](draw_tlili.py) reads the calibrated score table in [the paired-measurement archive](../tlili/reference/tables.zip) for Figure 6. It also accepts a regenerated `results_calibrated/scores.csv` as its first argument.

The [reviewer instructions](../REPRODUCE.md) cover rebuilding the Tlili supplement tables and rescoring the archived forecasts. To repeat training for Figure 2A and S1, follow the [MDCK Edge training guide](../refit/displacements/HISTORICAL.md). The [track-only analysis](../refit/displacements/) provides a separate benchmark using the focal cell's displacement history.

The [spatial and mechanical refits](../refit/mechanics/README.md) start from versioned numerical inputs. They reproduce the Figure 3A forecasts and the Figure 5B comparison across all nine reconstruction scenarios. The [nominal Figure 5B reconstruction](../refit/mechanics/reconstruct_nominal/README.md) additionally starts from archived displacement measurements. The [figure-by-figure reproducibility table](../REPRODUCIBILITY.md) gives the input, command and verification target for each principal comparison.
