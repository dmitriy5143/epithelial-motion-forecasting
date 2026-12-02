# Reviewer reproduction guide

From a clean checkout, use Python 3.12. Run the following commands at the repository root in an environment with assertions enabled. Use a new output directory for each run. The two environments preserve the plotting dependencies used for the published TIFFs.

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

The Tlili run recalculates the phase–nuclear comparisons from released positions and issued forecasts, renders Figure 5, and checks 39 CSV tables plus the S4 crop summary. The supplement command rebuilds 17 Tlili tables and three tables comparing the diffusion and five-component mixture generators. The archive retains the 35 earlier tables. The verification checks the new bank-, recording- and generator-level estimates against the released forecast inputs. The observation command downloads the two original source movies and compares every position, track identifier and phase-texture measurement with the packaged inputs. An offline run is possible with copies of the original movies. The historical ensemble command scores all 27 original 64-member diffusion draws on three MDCK Edge recordings. For the mixture, the release provides the issued selected displacement, ensemble mean, nearest member and the two terms of the fair energy score per origin. These inputs reproduce the reported mixture scores. The earlier training runs and arbitrary new selections from the mixture would require further inputs. The training of the original neural predictors is outside the evaluation replay. [Tlili methods](tlili/README.md) · [Original movies and decoder requirements](observation/README.md) · [Historical diffusion draws](ensembles/README.md) · [Gaussian mixture readouts](ensembles/mixture/README.md)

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
