# Reconstruct the nominal comparison in Figure 5B

This procedure reconstructs substrate traction and monolayer stress from archived measured displacements. It uses those fields, cell displacements and binary masks to build the predictors and target, then repeats the kinematic and mechanical comparisons across the 22 islands. The [perturbation scenarios](../README.md) can be refitted separately from the released feature matrices.

## Run from the displacement archive

Download `nominal_physics_inputs_v0.4.3.zip` (886 MB) from the [release](https://github.com/dmitriy5143/epithelial-motion-forecasting/releases/tag/v0.4.3) and check its SHA-256 against the release. Extract it to a new directory. The `--inputs` directory must contain `manifest.json`. The manifest identifies all source recordings and provides the SHA-256 of every converted input. [Input formats, data attribution and versioned sources](INPUTS.md)

From the repository root, with Python 3.12:

```sh
python3.12 -m venv ../mechanics-env
../mechanics-env/bin/python -m pip install -r refit/mechanics/requirements.txt
../mechanics-env/bin/python refit/mechanics/reconstruct_nominal/run.py \
  --inputs ../nominal-physics-inputs --out ../nominal-physics-results --jobs 4 --fit-jobs 4
```

For a short run, add `--recording cn03_1_4/island01`. A run with a subset rebuilds its maps and features. The full run uses 570 bead-displacement frames and 105,890 feature rows. It writes the three feature matrices, the historical fold assignments, errors for both models by island in `refit_by_recording.csv` and a `verification.json` receipt. The verification report retains the identifier `figure_4b` from the original analysis for the comparison now shown in manuscript Figure 5B. Add `--save-maps` only if you also need the component maps. `--compare-features` accepts the directory containing `zero.npz` and `groups.npy` from the [feature release](https://github.com/dmitriy5143/epithelial-motion-forecasting/releases/tag/v0.4.2).

## Reconstruction and evaluation

- The displacement grids preserve the positive image x and y axes in archived pixels. Traction uses Fourier inversion for an elastic half-space with a substrate Young's modulus of 6,000 Pa and Poisson's ratio of 0.48. The displacement and grid coordinates are converted using 0.66 µm per pixel. The maps of the two traction components are in Pa.
- Monolayer stress uses a 5 µm thickness, Poisson's ratio of 0.3, the archived equilibrium adjustment and horizontal boundary constraints. The finite-element mesh and centroid interpolation connectivity are fixed numerical geometry. The three stress components are solved from the reconstructed traction and written in Pa. [Reference traction and stress equations](https://github.com/jknotbohm/Cell-Traction-Stress)
- The feature builder recovers 25 kinematic and contextual features, 79 mechanical features and the two components of the change in velocity. It retains the original acquisition intervals and ordering. Time variables normalized by recording length describe this retrospective analysis on archived movies.
- In each fold, the test island and the original validation island are excluded from model fitting. The verification reads the previously reported errors only after computing the new predictions. Positive mean paired relative RMSE change indicates that adding mechanical predictors increased error.

The starting point is the archived result of image correlation and segmentation. Reconstruction starts from the measured cell and substrate displacements, so readers can repeat the downstream computation while retaining the original displacement reference and the assumed material parameters.

## Verification against the archived analysis

All 2,850 map comparisons passed the original numerical checks across the 570 frames. The largest absolute difference across traction and stress components was 5.63 × 10⁻⁸ Pa, and the largest relative L2 difference was 7.18 × 10⁻¹². The component map checks used limits of 10⁻⁶ Pa and 10⁻⁸ in relative L2. [Map verification by component and island](map_verification.json)

The 88 scalar fits reproduced both model errors in each of the 22 islands. The mean paired change after adding mechanical features was **+0.83514048% RMSE**, identical to the archived comparison. Minor differences from floating-point arithmetic in the mechanical matrix did not affect the fitted comparison. The runtime verifies both models' island RMSE against the archived values with an absolute tolerance of 10⁻⁸ µm/min.
