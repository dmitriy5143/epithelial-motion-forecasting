# Reviewer reproduction guide

Start from a clean checkout of tag `v0.5.1` or extract the corresponding source archive. Run the following commands from its root directory with Python 3.12 and assertions enabled. Use a new output directory for each run. The journal environment renders all six manuscript TIFFs. The separate study environment supports image measurements and independent analyses.

The [figure-by-figure reproducibility table](REPRODUCIBILITY.md) lists inputs, commands and verification targets for the principal findings.

## Manuscript, Table 1 and Figures 1–6

```sh
python3.12 -m venv ../journal-env
../journal-env/bin/python -m pip install -r publication/requirements.lock.txt
../journal-env/bin/python -B publication/build_figures.py ../journal-figures
```

The command verifies all 63 indexed tables, checks the five frozen field rules on 360 inputs and renders six TIFFs and PNG previews. See `checks.json` in the output directory for the image hashes. Append `--exact` to require byte-identical TIFFs. The reference render used Arial Regular and Bold on macOS. Font or library differences can change the hashes while preserving the numerical results.

[Figure 1](publication/overview/) uses recording-level results and one island velocity map. Figures 2–6 use the comparisons originally indexed as 1–5 in S1 Data. The [manuscript gallery](publication/README.md#figures) maps the stable archive identifiers to the current figures. The six [study analysis plots](study/results/README.md) have separate numbering.

## Consolidated offline check

For the full set of offline checks, create two additional environments alongside the journal environment. To include the check of the original coordinates, download [MDCK_Edge_XMLs.zip](https://zenodo.org/records/4959169/files/MDCK_Edge_XMLs.zip?download=1) and place it in the parent directory of the checkout.

```sh
python3.12 -m venv ../study-env
../study-env/bin/python -m pip install -r study/requirements-imaging.txt
python3.12 -m venv ../displacement-env
../displacement-env/bin/python -m pip install -r refit/displacements/requirements.txt
```

Once the environments and inputs are available, this command runs offline.

```sh
../journal-env/bin/python -B verify_release.py --out ../review-check \
  --study-python ../study-env/bin/python --fit-python ../displacement-env/bin/python \
  --tracks ../MDCK_Edge_XMLs.zip
```

Omit `--tracks` if you have no copy of the Zenodo file. To run only the journal checks, omit all three optional arguments and use the journal environment alone. The command records which checks ran in `verification.json` and keeps each log. Add `--exact` to require byte-identical TIFFs, identical regenerated S1 archive members and matching graph fingerprints for the relevant steps. The full command also checks the fixed Tlili measurements, candidate scores, field protocols, control calculations and temporal ordering. The separate workflows below cover training, source-movie processing and the external field replay.

## Paired cell measurements, Figure 6 and comparison of two generators

Use the study environment created above. The observation command requires access to the original movies.

```sh
../study-env/bin/python -B tlili/reproduce.py --out ../tlili-results
../study-env/bin/python -B publication/support_data/update_tlili.py --tables ../tlili-results --out ../S1_Data.zip
../study-env/bin/python -B publication/verify_data.py ../S1_Data.zip
../study-env/bin/python -B observation/reproduce.py --output ../remeasured
../study-env/bin/python -B ensembles/verify.py --out ../ensemble-check.json
```

The Tlili run reconstructs the phase–nuclear comparison from positions and issued forecasts. It checks 39 CSV tables plus the S4 crop summary and keeps the standalone plot name `Fig5.tif`. To render manuscript Figure 6 from the recalculated table, run the following command using the journal environment above.

```sh
../journal-env/bin/python -B publication/draw_tlili.py ../tlili-results/results_calibrated/scores.csv ../Fig6.tif --report ../paired_observations.json
```

On systems without Arial, append `--font "DejaVu Sans"`.

The observation command downloads the two original movies and compares every recovered position, track identifier and phase-texture measurement with the packaged inputs. It also accepts local copies of the two source movies. [Tlili methods](tlili/README.md) · [Source movies and decoder requirements](observation/README.md)

For each historical generator, the release includes 27 sets of forecasts across three recordings, three training seeds and three draws. Each set contains all 64 displacement vectors for each of 9,000 forecast origins. The draws share the same origins within a seed. Origins overlap partially across seeds. The supplement rebuild recalculates the nearest displacement, ensemble mean and fair energy score, checks the issued selection, and compares selection errors on the origins shared by all three seeds. The Gaussian mixture also supplies its analytic conditional mean. These checks use frozen forecasts. [Diffusion candidates](ensembles/README.md) · [Gaussian mixture candidates and outputs](ensembles/mixture/README.md)

The [track-only benchmark](refit/displacements/README.md#track-only-check-from-published-observations) trains a new diffusion model and Gaussian mixture from six completed cell displacements and a ridge starting forecast. It samples windows across the whole field of view, using 18,000 per training film and 3,500 per validation film. We selected one rule for each generator on the two validation films. For evaluation we used the same 9,000 origins per film as in the main comparison for seed 7.

## Train the historical cell predictors and reproduce the S1 generator tables

Use the [nested training guide](refit/displacements/HISTORICAL.md) for Figure 2A and S1. The [cohort and timing specification](refit/displacements/EDGE_INPUTS.md#cohort-and-timing) describes the fixed sample of 8% of first-frame cells in each recording, the split by film and the eligibility of each forecast window. We checked training in two stages. The starting forecast and the 61 features produced in the first stage serve as inputs to both generators in the second.

1. **From coordinates.** The [seed 7 run](refit/displacements/reference/from_tracks_seed7.json) retrained all 16 point predictors from the published MDCK Edge tracks. All 20 sets of generator inputs matched the saved values and identifiers.
2. **From saved inputs.** We retrained both generators and their selection rules for seeds 7, 42 and 123 using the [three input archives hosted with v0.5.0](https://github.com/dmitriy5143/epithelial-motion-forecasting/releases/tag/v0.5.0). The [comparison of issued forecasts](refit/displacements/reference/nested_replay.json) verified every candidate and selected displacement across 54 sets of forecasts. These cover two generators, three recordings, three seeds and three draws.

The training guide also covers the test of time ordering, the validation grid and the reconstruction of the S1 tables. The separate DCIS.COM comparison in Figure 2B starts from archived errors.

## Additional comparisons in S1

```sh
../study-env/bin/python -B controls/reproduce.py --out ../control-results --regenerate-trend
```

These controls compare hourly extrapolation rules on the historical MDCK Edge films and the dual-channel Tlili recording, quantify how predictive spread changes two different scores for a known Gaussian distribution, and test the observed frequency of decreases in the tissue model functional under six assumptions about temporal dependence. The supplement archive indexes the underlying numeric tables and gives the units of each measure. [Control inputs, calculations and interpretation](controls/README.md)

## Refit the spatial and mechanical comparisons

The [Figure 3A refit](refit/mechanics/README.md#refit-the-predictors-in-figure-3a) rebuilds the two scalar-memory forecasts and the spatial forecast. The released input array gives the spatial terms, raw change in velocity and prediction target. Models are fitted with each island held out in turn. The verification checks the individual predictions and the island-averaged error contrasts.

The [nominal Figure 5B reconstruction](refit/mechanics/reconstruct_nominal/README.md) starts from archived substrate and cell displacements, binary masks and fixed numerical geometry. It reconstructs traction and monolayer stress, builds the features and repeats the held-island comparison. The [nine-scenario refit](refit/mechanics/README.md) starts from versioned numerical feature matrices. Both routes consult recorded errors after prediction.

## Independent field analyses and sensitivity tests

```sh
../study-env/bin/python -B study/reproduce.py --verify-only
../study-env/bin/python -B study/modules/forecast/rebuild_ssbd.py ../image-cache ../ssbd-fields --fetch
../study-env/bin/python -B study/reproduce.py ../field-study --ssbd-fields ../ssbd-fields
../study-env/bin/python -B sensitivity/replay_all.py ../sensitivity-results
../study-env/bin/python -B transfer/verify_protocols.py
../study-env/bin/python -B transfer/replay.py all --archives ../field-archives --out ../external-results
```

The SSBD command validates 273 original TIFFs and rebuilds fields for three dates. For the last command, place the eight ZIP assets from the [field-data release](https://github.com/dmitriy5143/epithelial-motion-forecasting/releases/tag/v0.1.0) in the indicated directory. The transfer replay verifies the fields, recalculates both external datasets and checks the combined table. The other study modules describe the inputs underlying their historical comparisons, including deposited measurements and example-level predictions. [Study methods](study/README.md) · [Sensitivity analyses](sensitivity/README.md) · [External velocity fields](transfer/README.md)
