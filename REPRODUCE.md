# Reviewer reproduction guide

From a clean checkout, use Python 3.12. Run the following commands at the repository root in an environment with assertions enabled. Use a new output directory for each run. The two environments preserve the plotting dependencies used for the published TIFFs.

The [figure-by-figure reproducibility table](REPRODUCIBILITY.md) lists inputs, commands and verification targets for the principal findings.

## Manuscript, Table 1 and Figures 1–4

```sh
python3.12 -m venv ../journal-env
../journal-env/bin/python -m pip install -r publication/requirements.lock.txt
../journal-env/bin/python publication/verify_data.py
../journal-env/bin/python publication/verify_forecasts.py
../journal-env/bin/python publication/make_figures.py ../journal-figures
```

These checks validate the supporting data and compare the five frozen field rules on 360 test inputs. Exact TIFF pixels depend on the font files. See the [Russian manuscript, supporting methods and figures](publication/README.md).

## Paired cell measurements, Figure 5 and comparison of two generators

```sh
python3.12 -m venv ../study-env
../study-env/bin/python -m pip install -r study/requirements-imaging.txt
../study-env/bin/python -B tlili/reproduce.py --out ../tlili-results
../study-env/bin/python -B publication/support_data/update_tlili.py --tables ../tlili-results --out ../S1_Data.zip
../study-env/bin/python -B publication/verify_data.py ../S1_Data.zip
../study-env/bin/python -B observation/reproduce.py --output ../remeasured
../study-env/bin/python -B ensembles/verify.py --out ../ensemble-check.json
```

The Tlili run reconstructs the phase–nuclear comparison from positions and issued forecasts, renders Figure 5 and checks 39 CSV tables plus the S4 crop summary. The observation command downloads the two original movies and compares every recovered position, track identifier and phase-texture measurement with the packaged inputs. It also accepts local copies of the two source movies. [Tlili methods](tlili/README.md) · [Source movies and decoder requirements](observation/README.md)

For each historical generator, the release includes all 64 issued displacement vectors at each origin in each of 27 draws. The supplement rebuild recalculates the nearest displacement, mean and fair energy score, checks the issued selection, and compares selection errors on the starts shared by all three training initializations. The Gaussian mixture also provides its analytic conditional mean. Each initialization uses 9,000 windows per movie. Its three draws repeat those windows. The initializations overlap in only part of their windows. The scripts evaluate frozen forecasts and do not refit the original neural networks. [Diffusion candidates](ensembles/README.md) · [Gaussian mixture candidates and outputs](ensembles/mixture/README.md)

The [source-track refit](refit/displacements/) trains a new diffusion model and Gaussian mixture directly from the published coordinate archive. It uses six completed cell displacements and a ridge starting forecast. Each candidate selection rule is chosen on the two validation movies. The three historical evaluation movies remain separate from fitting. The result is a secondary comparison with an independently reproducible feature set and one training initialization.

## Additional comparisons in S1

```sh
../study-env/bin/python -B controls/reproduce.py --out ../control-results --regenerate-trend
```

These controls compare hourly extrapolation rules on the historical MDCK Edge films and the dual-channel Tlili recording, quantify how predictive spread changes two different scores for a known Gaussian distribution, and test the observed frequency of decreases in the tissue model functional under six assumptions about temporal dependence. The supplement archive indexes the underlying numeric tables and gives the units of each measure. [Control inputs, calculations and interpretation](controls/README.md)

## Refit the spatial and mechanical comparisons

The [Figure 2A refit](refit/mechanics/README.md) rebuilds the two scalar-memory forecasts and the spatial forecast. The released input array gives the spatial terms, raw change in velocity and prediction target. Models are fitted with each island held out in turn. The verification checks the individual predictions and the island-averaged error contrasts.

The [nominal Figure 4B reconstruction](refit/mechanics/reconstruct_nominal/README.md) starts from archived substrate and cell displacements, binary masks and fixed numerical geometry. It reconstructs traction and monolayer stress, builds the features and repeats the held-island comparison. The [nine-scenario refit](refit/mechanics/README.md) starts from versioned numerical feature matrices. Both routes consult recorded errors after prediction.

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
