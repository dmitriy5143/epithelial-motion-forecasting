# Paired displacement generators on MDCK edge recordings

Two generators propose 64 two-dimensional endpoint displacements from the same frozen representation of cell history and neighbourhood. One uses diffusion. The other predicts a mixture of five bivariate Gaussians with full covariance. Both use the same starting forecast. The three evaluation recordings (03, 10 and 11) were previously examined. Within each movie and training initialization the two generators and three Monte Carlo draws share all 9,000 origins. The three initializations use overlapping samples. Their three-way intersections contain 2,083, 1,606 and 1,681 origins, respectively.

Mixture stopping, recipe choice and selector-family selection used validation movies 02 and 07. The two shared point rules had previously been tuned against diffusion draws. The third rule, a candidate-risk predictor, was trained separately for each generator. This comparison tests whether the difference between selecting at issue time and choosing after observation appears with both generators. It does not estimate an independently optimized ranking of the two architectures.

The [training guide](../../refit/displacements/HISTORICAL.md) includes the four-configuration mixture validation grid, selection rules for both families and a direct reconstruction of the three S1 generator tables.

## Forecast data

Filenames identify the training seed, movie and draw offset. Each file in [vectors](vectors/) contains two numeric arrays in native movie pixels. The corresponding [historical forecast inputs](../../study/modules/historical/input/) provide the ordered origin IDs, observed displacements and starting forecasts. The origin-order digest in the issued summary identifies the matching rows. It covers the UTF-8 IDs separated by newlines, including the final newline.

| Source | Array | Contents |
|-------|-------|----------|
| vectors/ | candidates | All 64 issued Cartesian displacement vectors at each of the 9,000 origins, stored as 32-bit floats. |
| vectors/ | conditional_mean | Exact conditional mean of the fitted mixture, evaluated at the origin prior to the outcome. It is the same across the three draws of a fitted model. |
| Current directory | selected | Member selected before the endpoint was observed by the rule chosen on validation. |
| Current directory | nearest | Archived member closest to the measured endpoint. |
| Current directory | ensemble_mean | Component-wise arithmetic mean of the 64 members. |
| Current directory | mean_distance | Mean Euclidean distance of the 64 members to the outcome. |
| Current directory | fair_spread | Sum of all 2,016 distinct pairwise distances divided by 64 × 63. |
| Current directory | origin_order_sha256 | Digest of the ordered forecast identifiers. |

[Summary checksums](SHA256SUMS) · [Vector checksums](vectors/SHA256SUMS) · [Diffusion vectors](../README.md) · [Empirical residual controls](../residual_controls/README.md)

## Reproduction

From the repository root, run the following command using the [study dependencies](../../study/requirements.lock.txt).

~~~sh
python publication/support_data/update_tlili.py --out ../S1_Data.zip
~~~

For every mixture draw the analysis checks the file and row-order digests, membership of the preselected forecast, the nearest member, the sample mean and both terms of the fair energy score. It then scores the exact conditional mean and the matched-start subset. Seven generator tables are written under `generators/` in S1 Data. Within a movie each of its nine banks has equal weight. For point forecasts, the calculation averages squared Euclidean distances before taking their square root. Summary RMSE and fair energy give the three movies equal weight. Draws and fits are numerical repeats within the same recordings.

These files permit direct evaluation and alternative selections from the saved 64-member draws. The packet does not contain trained networks or fresh draws from those networks.
