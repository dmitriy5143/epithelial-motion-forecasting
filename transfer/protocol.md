# Testing forecasts of local epithelial velocity on external recordings

**Study record.** The analysis plan was fixed locally on 27 November 2026 before forecast errors were measured on either external dataset. This public edition was edited afterwards to explain the terminology and scope. Original and public document checksums are recorded in [the version record](protocol_versions.json).

## Data and measurements

The target is the apparent two-dimensional velocity of a region of an MDCK epithelial monolayer over the next observation interval. Eligible studies provide native microscopy images or two-component fields from consecutive images, a documented spatial scale and sampling interval, and identifiable recordings. Record prior project use of the same observations, including whether they appeared in training or evaluation. A previous literature search may identify a source before any forecast is evaluated.

Use the original interval closest to the approximately ten-minute source task. If the native interval differs, report that condition separately. For images with known acquisition times, two frames a prespecified number of intervals apart may define the measurement. Exclude fields when their units or spatial rescaling cannot be established, their input velocities depend on future frames, or they contain only one-dimensional averages. Before comparing forecasts, document the cohorts, conditions, acquisition times, image axes and scales, eligible frames and recording identifiers. Include all admitted cohorts and report any technical failures.

Identify the most independent documented unit, giving preference to independently prepared cultures. Record culture preparation, experimental batch, date, tissue and field separately when available. Unknown culture identities limit the scope of inference. A new recording with incomplete culture metadata still permits a comparison specific to that recording.

## Forecasts and scores

Apply five rules fitted on the source data to identical locations and intervals. Persistence carries forward the last velocity. Scalar memory adds a bounded fraction of the recent velocity change. Two corrections to scalar memory use either the mean residual in one of three source speed ranges or a single coefficient multiplying the last velocity. The fifth rule uses ridge regression on motion-history features. Keep all fitted parameters, source residuals and random-number seeds fixed.

For each recording report the root mean squared error per Cartesian velocity component (RMSE, µm/min) for all five rules. The primary point comparison is 100 × (RMSE of the three-range correction / RMSE of the single-coefficient correction − 1). Positive values favour the single coefficient. Also compare both corrections with scalar memory and persistence.

Generate 64 candidate velocities using residuals sampled from the source data. Compare directed corrections with corrections of the same lengths rotated through random angles. Once the next velocity has been observed, measure the smallest error among the candidates. Denote the resulting directed and randomized errors by D and R, and scalar-memory error by S. The fraction of the retrospective gain retained after randomization is 100 × (S − R)/(S − D), defined when S > D. Score the complete ensemble separately with the fair energy score at each of two prespecified centres. Only information available at the forecast time enters the issued forecasts. [Scoring and aggregation](pipeline/protocol.md)

## Reporting

Summarize paired results within each recording. Average recordings equally within a documented experiment or culture and then average groups equally within each condition. Present all groups, numbers of eligible and scored observations, sensitivity analyses and any reversals of direction. Report whether the direction of a comparison agrees across the eligible independent groups. Counts of locations, frames and random realizations describe sampling within a recording. The number and independence of biological experiments determine the scope of generalization.

The three prespecified questions concern the retention of retrospective candidate coverage after rotating corrections, the relative error of point forecasts, and the value of direction for the distribution issued at a fixed centre. Report the observed magnitudes and signs. Conclusions about the absolute accuracy of cell positions or forces, or the transfer of entire individual-cell forecasting architectures, require separate measurements and tests.
