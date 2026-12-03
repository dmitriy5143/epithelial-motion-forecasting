# Refit the mechanical and spatial comparisons

This workflow fits the two gradient-boosted predictors compared in Figure 4B. It starts with the exact numerical features and velocity changes used in the article. The nine feature arrays cover 22 MDCK islands and 105,890 observations per scenario.

## Run from the repository root

Use Python 3.12. Download `mechanics_refit_inputs_v0.4.2.zip` from the [versioned data release](https://github.com/dmitriy5143/epithelial-motion-forecasting/releases/tag/v0.4.2). The command accepts any local directory containing the extracted files. It checks every input against the SHA-256 digests in [manifest.json](manifest.json).

```sh
python3.12 -m venv .venv-mechanics
.venv-mechanics/bin/python -m pip install -r refit/mechanics/requirements.txt
unzip mechanics_refit_inputs_v0.4.2.zip -d mechanics-inputs
.venv-mechanics/bin/python refit/mechanics/refit.py --data mechanics-inputs \
  --world all --jobs 4 --out mechanics-results
```

Use `--world zero` for the nominal reconstruction alone. The process count can be reduced if memory is limited. Each fit uses one computational thread. The expected scores are read after fitting to verify the result. The check compares both model errors in each test island with the previously published values. Figure 4B averages the percentage change in each island's vector RMSE, giving every island equal weight. Positive values indicate higher error after adding the mechanical features. Output files include the per-island sums of squared errors, their mean percent changes, and a verification report.

## Observations and fitting

The archive provides a shared unsigned integer vector of recording IDs and one numerical file for each scenario. The row order is the same in all nine scenarios. In each file:

| Array | Shape and dtype | Contents |
|---|---|---|
| `kinematic` | 105,890 × 25, float64 | Past velocity, geometry, recording metadata and experimental condition |
| `mechanical` | 105,890 × 79, float32 | Prior traction and monolayer stress with spatial derivatives, lags and interactions |
| `innovation` | 105,890 × 2, float64 | Observed change in the two velocity components, in µm/min |

[Column definitions](columns.json) give the recorded order, units and conventions. For each of the 22 folds, the test island and the next island in lexical order are held out. The latter is the historical validation assignment. Hyperparameters are fixed in this analysis. Each training island receives equal total weight. Separate histogram-gradient-boosting regressors fit the two components for both the 25-column and 104-column predictor sets. Both methods are evaluated on the same positions and target. Adding the same last measured velocity to a predicted and observed change gives the corresponding velocity forecast and observation. This leaves their vector error unchanged.

The nominal input uses the reconstruction with aligned traction components. The other eight inputs come from matched perturbations of bead and cell displacement measurements. Per-image errors were generated using spatially correlated Gaussian fields with a 16-pixel spatial scale and an autoregressive time coefficient of 0.5. One reference error field per island and draw was shared across all loaded frames. Bead displacements received the difference between the loaded and reference error fields. Cell displacements received the difference between consecutive position errors. The model refit tests sensitivity under these specified numerical inputs. The absolute uncertainty of the physical reconstruction remains uncalibrated. Rebuilding the mechanical arrays from microscopy would additionally require displacement extraction, traction inversion and stress reconstruction. The acquisition duration and stress-free reference in the source inputs limit the interpretation to retrospective evaluation.

## Source and attribution

These derived feature matrices and velocity changes use the five published MDCK island deposits by Aashrith Saraswathibatla, Emmett Galles and Jacob Notbohm. The original data carry the [Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/). The archive contains numerical transforms of those published data. The microscopy files remain with the originating authors. [Figshare collection](https://doi.org/10.6084/m9.figshare.c.4945206.v2) · [Data paper](https://doi.org/10.1038/s41597-020-0540-5) · [Source versions and terms](../../study/DATA_SOURCES.md)

## Refit the predictors in Figure 2A

Download `spatial_refit_inputs_v0.4.2.zip` from the same [versioned data release](https://github.com/dmitriy5143/epithelial-motion-forecasting/releases/tag/v0.4.2). Use the environment above and run from the repository root.

```sh
unzip spatial_refit_inputs_v0.4.2.zip -d spatial-inputs
.venv-mechanics/bin/python refit/mechanics/refit_spatial.py \
  --data spatial-inputs/spatial_features.npz --out spatial-results
```

The spatial archive adds one frozen numerical row for every observation in the [published kinematics table](../../study/modules/historical/input/kinematics.npz). Its three float64 arrays contain the six two-component spatial terms, the most recent unsmoothed velocity change, and the original fitted target. The last array preserves the original target precision after conversion from the feature builder. The observed target and last velocity for scoring come from the public kinematics table. [Checksums and term order](spatial_manifest.json)

The full model uses the smoothed velocity change, its Laplacian, the gradient of its divergence, two advective terms and the smoothed velocity change multiplied by its squared magnitude. The scalar models use the unsmoothed or smoothed velocity change. The fit shares each term's coefficient across vector components and has no intercept. It clips vector magnitudes at the training set's 99.9th percentile and divides each term by its root mean squared component. For each held-out island, one other island is used to choose regularization and the pruning threshold. The selected model, scales and clipping levels are then refitted on all 21 available islands. The script checks reconstructed forecasts against the held-out spatial and raw-scalar arrays, and reproduces the per-island comparisons and conditional bootstrap intervals. The six terms are stored at the sampled positions after spatial filtering and finite differences.
