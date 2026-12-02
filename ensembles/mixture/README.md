# Paired generator evaluation on the MDCK edge recordings

Two conditional generators use the same frozen representation of motion history and neighbourhood. One uses diffusion. The other predicts a mixture of five full-covariance bivariate Gaussian distributions. Both supply 64 forecast displacements from each starting cell and time. The mixture recipe and selector family were chosen on validation recordings. The diagnostic comparison uses three previously studied movies, with 9,000 windows per movie and three fitted initializations by three draw offsets. Each comparison uses identical origins, observed targets and source proposals. The original shared point forecasts were fitted earlier.

The filename identifies the recording, model initialization and draw offset. Within a file, rows follow the corresponding [public historical forecast file](../../study/modules/historical/input/). The origin-order digest covers the UTF-8 identifiers separated by single newlines, including the final newline. The SHA256SUMS manifest identifies the mixture inputs.

| Array | Definition |
|---|---|
| selected | Displacement of the candidate chosen before the endpoint was observed, using the rule selected on validation for this initialization. |
| nearest | Displacement of the ensemble member closest to the measured endpoint. Its retrospective selection uses the endpoint. |
| ensemble_mean | Component-wise arithmetic mean of the 64 members. |
| mean_distance | Arithmetic mean of the 64 Euclidean distances to the observed displacement. |
| fair_spread | Sum of all 2,016 distinct pairwise distances divided by 64 × 63. |
| origin_order_sha256 | Digest of the ordered forecast identifiers for alignment with the identical target and proposal rows. |

All vectors, distances and fair energy scores use native movie pixels. Fair energy is the mean distance to the target minus the fair spread. Each mixture summary was checked against the 64 original vectors, including exact membership of the issued selection and per-origin nearest-member selection. The release preserves the sufficient inputs for the reported comparisons. Resampling the mixture or testing a new selector would require additional model outputs. The historical [diffusion draws](../README.md) are available in full.

From the repository root, run the following command using the [study dependencies](../../study/requirements.lock.txt).

~~~sh
python publication/support_data/update_tlili.py --out ../S1_Data.zip
~~~

This rebuilds all three generator tables along with the Tlili tables. Recalculated Tlili results can be supplied through the tables argument. Within each movie the nine bank MSEs receive equal weight before taking the square root. The final RMSE gives equal weight to the three movie RMSEs. Fair energy is averaged directly. These repeated fits and draws describe numerical variability within the same three recordings.
