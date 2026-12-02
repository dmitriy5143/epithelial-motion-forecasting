# Endpoint forecasts and statistical controls

From the repository root, use the Python environment described in [REPRODUCE.md](../REPRODUCE.md). Both commands work offline and write to a new directory. The second additionally regenerates the conditional randomization.

~~~sh
python controls/reproduce.py --out reproduced/controls
python controls/reproduce.py --out reproduced/controls-full --regenerate-trend
~~~

## Endpoint comparisons

The four rules issue a single 60-minute displacement from the same seven positions at ten-minute intervals: the previous hour's displacement (`hour`), half that displacement (`half_hour`), six times the last ten-minute displacement (`last`), or zero (`zero`). The trained base is `proposal`; `selected` is the generator candidate selected before observing the endpoint. The additional Tlili readouts are a continuous linear correction (`ridge`), a continuous neural correction (`point_mlp`), and the mean of 64 candidates (`mean64`).

In `edge_endpoint.csv` each method is scored against the same source targets in native recording pixels. For each of three training initializations on MDCK Edge movie 03, 10 or 11, 9,000 origins recur in three ensemble draws. The subsamples overlap partially across initializations. Mean squared Euclidean errors are averaged across the nine equally sized samples and then converted to RMSE per movie. The final row group gives the unweighted mean of the three movie RMSEs. These movies were previously examined. The kinematic rules were compared on the source movies after they had been evaluated on Tlili.

The coordinate extracts in `data/edge_*.npz` contain the original XY positions, integer frame index, and one-based XML particle ordinal. Only positions required for the thirteen consecutive frames spanning each scored window are included. No interpolation or joining of tracks is performed. Particle continuity follows the archived tracker identifiers. Source: Julienne LaChance, Kevin Suh and Daniel Cohen, [collective cell migration tracking data](https://doi.org/10.5281/zenodo.4959169), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). To rebuild the extracts, download `MDCK_Edge_XMLs.zip` from the deposit and run:

~~~sh
python controls/prepare_tracks.py MDCK_Edge_XMLs.zip --out reproduced/edge-positions
~~~

The script verifies the source archive's SHA-256 and checks every required frame. The issued neural point predictions and targets are read from the matching public forecast packets. The endpoint computed from XML must agree with the archived target to 0.001 native pixel in each coordinate.

In `tlili_endpoint.csv` the same four rules and five trained forecasts are scored on the same 868 origins of one movie, using separately tracked phase-contrast and fluorescent nuclear targets. Forecasts are issued from the phase channel in both comparisons. The program rebuilds the two-channel matching, requires both tracks to be observed throughout the subsequent hour, and averages all issue-time losses before taking the square root. The nine repeated fits and draws at each origin represent numerical replication. The image scales and observation protocols differ between the source and Tlili movies. Compare the ordering within each dataset. [Tlili data](https://doi.org/10.5061/dryad.sk512)

## Effect of ensemble spread in a Gaussian example

In `gaussian_spread.csv`, the target follows a standard bivariate normal distribution. Each of the 64 independent candidate vectors follows a centred isotropic Gaussian with component standard deviation s. We evaluate s = 1 and 1.25 using the same standard-normal draws for both conditions. We report the MSE of the closest member after the target is observed and the exact population energy score, sqrt(pi/2) sqrt(1+s²) − s sqrt(pi)/2. The formula follows from the mean length of a bivariate isotropic Gaussian. The MSE simulation uses 20 independent batches of 10,000 targets; its reported Monte Carlo standard error is the sample standard deviation of the batch means divided by sqrt(20). This is a mathematical illustration with known generating distributions. [Energy score definition](https://doi.org/10.1198/016214506000001437)

## Functional decreases with temporal trends

`functional_trend.csv` uses the 398 transitions in the 22 source islands from the public common-spatial-support functional series. The test statistic is the average, across islands, of each island's fraction of frame-to-frame decreases. The conditional Gaussian model for log functional includes a separate quadratic in normalized recording time per island. Six time-covariance matrices cross two temporal correlations (0 and 0.8) with three shared-covariance weights (0, 0.5 and 0.9). Cross-island dependence is defined by normalized recording progress; experimental clocks are unknown. The parameters specify working null models.

For each covariance we whiten the series and design, fit the nuisance trends and condition on their fitted component and the residual norm. We resample the direction of the residual uniformly on the corresponding sphere. The upper-tail Monte Carlo rank p-value is (1 + number of simulated frequencies at least as large as observed) / 10,000. The default replays the statistic and rank from the public functional series and the 9,999 simulated frequencies stored for each covariance. The full command also simulates the reference draws from the series as `functional_trend_resimulated.csv`. The fitted complement basis in a QR decomposition can vary across LAPACK builds; finite Monte Carlo ranks can consequently differ. These tests describe six restrictions on the observed series. They do not measure cellular forces. [Source island data and attribution](../study/DATA_SOURCES.md)

The Bera spatial specificity comparison appears in `study/results/forecast/traction_macro.csv`. Select `measure=matched_minus_rotations`, `variant=primary` and `model=three_bin`, then compare the source and Bera rows. This paired contrast uses the same forecast with the correctly aligned and three rotated traction maps. The external estimate represents one island. [Mechanics calculation](../study/modules/forecast/mechanics.py)
