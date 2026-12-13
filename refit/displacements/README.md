# Refit displacement generators and selectors

**For Figure 2A and S1, start with the [historical MDCK Edge workflow](HISTORICAL.md).** It constructs the original inputs from public tracks, trains the point predictor for each film subset, and refits the two generators and the selection rules. [Input details and timing checks](EDGE_INPUTS.md).

The two additional paths below fit a track-only benchmark from public coordinates or run individual stages on supplied numerical inputs.

## Track-only check from published observations

The check uses one fixed seed, the original training and validation films, and the 9,000 published seed-7 forecast origins in each of the three diagnostic films. The input consists of six consecutive displacements of the focal cell before forecast issue. A ridge regression gives the starting forecast. Each training residual comes from a ridge fitted on the other training films. The two generators learn from these residuals. Rule selection takes place on the two validation films. The 64 issued vectors, the candidate chosen by the selected rule, the closest vector after seeing the outcome, and the ensemble energy score are evaluated on a common origin set for each film. The exact design is in [the protocol](protocol.json).

Run these commands from the repository root with Python 3.12. Choose an unused output path.

~~~sh
python3.12 -m venv ../displacement-env
../displacement-env/bin/python -m pip install -r refit/displacements/requirements.txt
../displacement-env/bin/python -B refit/displacements/reproduce.py --fetch --out ../track-only-output
../displacement-env/bin/python -B refit/displacements/verify.py ../track-only-output
~~~

For an offline run, replace `--fetch` with `--archive /path/to/MDCK_Edge_XMLs.zip`. The loader checks the published archive digest and scores complete consecutive paths. Origin identities and endpoint alignment are verified against the deposited seed-7 origin roster. Estimated neighbour features, original network parameters and historical forecast vectors are excluded from fitting. Source data are [LaChance et al., Zenodo 4959169](https://doi.org/10.5281/zenodo.4959169), CC BY 4.0.

The Gaussian-mixture selector improved the track-only ridge forecast in each of the three films. Its mean error was 23.602 pixels versus 24.317 for the ridge. The diffusion selector gave 24.345 pixels. The hindsight nearest errors for diffusion and mixture were 6.204 and 6.284 pixels, respectively. The size of the gap between a usable candidate and the closest candidate found after observation persisted with these inputs. The direction of the small comparison with the starting forecast depended on the generator. See the [complete scores](reference/track_only_scores.csv).

The separate [point-center diagnostic](reference/track_only_centers_diagnostic.csv) was added after the primary comparison. The exact mixture center gave an equal-film RMSE of 23.236 pixels, the sampled mixture mean 23.426, and the sampled diffusion mean 24.132. For context on the same starts, the archived starting forecast from the richer representation gave 20.357 and its archived selected member gave 20.630. The historical forecasts enter only this descriptive diagnostic. The analyses reuse previously examined recordings and one numerical initialization. They address a change of prediction representation on the same material.

## Supplying inputs to the conditional fitting stage

Use the following numeric NPZ keys. Numeric data are in the archive's native pixel units.

| Key | Shape | Meaning |
|---|---|---|
| `features` | `(n, d)` | Finite predictors available at issue time. Keep columns in the same order across splits. |
| `proposal_px` | `(n, 2)` | Starting forecast. Training rows use cross-fitted forecasts. |
| `movie`, `example_id` | `(n,)` | Unicode film label and unique origin identifier. Films are disjoint across training, validation and issued forecasts. |
| `target_px` | `(n, 2)` | Observed future displacement for fitting and validation only. |
| `candidates` | `(n, 64, 2)` | Required for selector fitting. Each training ensemble must come from a fit excluding its own film; validation ensembles come from the training films. |

The generator commands fit weights and train-only scales from scratch. The selectors command fits an intercept-bearing regularized point rule, a neural point rule, and a neural candidate-risk rule. It compares all three on the validation bank. Optional `--validation-bank` inputs let point-rule configuration use more than one aligned candidate bank. For example, the historical diffusion comparison used four sampling configurations for selecting the shared point rules. The separately fitted mixture risk model used the mixture bank.

~~~sh
../displacement-env/bin/python -B refit/displacements/fit_conditioned.py diffusion \
  --train TRAIN.npz --validation VALIDATION.npz --issued ISSUE.npz --out ../diffusion-fit
~~~

Use `mixture` or `selectors` as the first argument for the other stages. `--issued` is optional and its predictions use the issue-time inputs. Saved state dictionaries contain the newly fitted parameters. The command checks shapes, finite values and disjoint split films. It relies on the operator to establish which source films produced each fitted input.

The numerical implementation was checked locally against original retained packets using seed 7. The final generator fits and the two final candidate-risk fits recovered the recorded parameters bitwise. [Scalar verification receipt](reference/conditional_refits_seed7.json). The [complete historical workflow](HISTORICAL.md) handles the cross-fitted inputs and film exclusions. [Reproduce the scores of the original ensembles](../../ensembles/README.md).

Generator references: [Ho, Jain and Abbeel, diffusion](https://proceedings.neurips.cc/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html), [Song, Meng and Ermon, implicit sampling](https://arxiv.org/abs/2010.02502) and [Bishop, mixture density networks](https://www.microsoft.com/en-us/research/publication/mixture-density-networks/).
