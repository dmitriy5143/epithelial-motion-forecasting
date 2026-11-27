# Reproduce the external MDCK field forecasts

This supplement scores previously frozen forecasts of two-dimensional epithelial motion. Both sources passed measurement checks specified before analyzing forecast errors. For Wolf, we measured motion in the central regions of two phase-contrast recordings taken every 10 minutes. For Heinrich, we evaluated the authors’ deposited fields for 68 tissues at 20-minute intervals. The recording lists and field checksums are in `index.json`. Dates, fields, tissue samples and independently prepared cultures represent distinct levels of replication.

The [study protocol](protocol.md) describes selection, comparisons and grouping. The public protocol documents were edited for terminology after the analyses. [Protocol versions](protocol_versions.json) records the original and edited SHA-256 digests. The timing and checksums in the historical records refer to the original wording. These are local records of prespecification. Run `python verify_protocols.py` to validate the public editions and the frozen forecasting inputs.

## Recalculate the released tables

From the repository root, the GitHub CLI command below downloads the eight versioned field archives. The same files are available under Assets on the [v0.1.0 release](https://github.com/dmitriy5143/epithelial-motion-forecasting/releases/tag/v0.1.0).

~~~sh
gh release download v0.1.0 --repo dmitriy5143/epithelial-motion-forecasting --pattern '*-fields-*.zip' --dir field-archives
cd transfer
~~~

Use Python 3.12. The reference installation is recorded in `environment.json`. From inside `transfer/`, run:

~~~sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python replay.py all --archives ../field-archives --out reproduced
~~~

For a single source, replace `all` with `wolf` or `heinrich`. The stored identifier `known` in the archive manifest and file paths refers to the Heinrich study. If you already have the original derived NPZs in the directories named in `index.json`, omit `--archives`. From the directory containing the eight ZIPs, the command `shasum -a 256 -c ../transfer/FIELD_SHA256SUMS` checks all asset digests before use. The replay verifies each input and unpacks the fields without interpolation or loss of precision. It reissues all five point forecasts and all three prespecified random realizations of each ensemble of 64 candidate velocities. Existing output directories are preserved.

When running both cohorts the verification also rebuilds the combined manuscript table. Use `--jobs 1` to reproduce serially.

The files in each reference result directory contain recording-level, seed-level, interval-level, support, group and condition summaries. The replay checks all seven complete tables with exact counts, labels, headers and order, and floating-point tolerances of 1e-12 absolute and 1e-10 relative. It also verifies the manifest of actual input fields, frozen parameters and roster. Source protocols, admission decisions and available independent verification are included with each cohort. Any excluded recording or cohort must be read alongside the scored results.

The result tables keep the variable names used in the analysis. `scalar` is scalar memory, `three_bin` adds the mean residual estimated in the current source speed range, and `shrink` applies one fixed coefficient to the last velocity. The `oracle` columns summarize the candidate nearest to the observed outcome. Each `bank_seeds.csv` reports the three random draws of the 64-member ensemble. The fair energy score assesses the entire ensemble and lower values indicate better agreement with the measurement.

## Optional rebuilding from source data

A clean extraction also supports remeasurement from the public repositories. This route needs network access, more storage, and OpenCV, tifffile and requests in addition to the numerical scoring dependencies. The offline replay above is faster. To rebuild on a POSIX system from the original microscopy and PIV files in a separate, fresh extraction, run:

~~~sh
python -m pip install opencv-python-headless==4.11.0.86 tifffile requests
python wolf/acquire.py
python wolf/prepare.py
python known/rebuild_from_zenodo.py --full-archive
python replay.py all --out reproduced_from_originals
~~~

Keep the supplied recording lists and reference result folders in place. The Heinrich script verifies the prespecified tissue list and checks the original archive's MD5. Wolf verifies the depositor's MD5s before measurement. Changes to a numerical codec or conversion can affect compressed NPZ bytes. The offline field archives and the supplied SHA-256 values specify the exact inputs used in this release.

## Sources and reuse

- Wolf AE, Heinrich MA, Breinyn IB, Zajdel TJ, Cohen DJ. Short-term bioelectric stimulation of collective cell migration in tissues reprograms long-term supracellular dynamics. [Primary article](https://doi.org/10.1093/pnasnexus/pgac002) · [Versioned source data, CC BY 4.0](https://doi.org/10.5281/zenodo.5880000).
- Heinrich MA, Alert R, LaChance JM, Zajdel TJ, Košmrlj A, Cohen DJ. Size-dependent patterns of cell proliferation and migration in freely-expanding epithelia. [Primary article](https://doi.org/10.7554/eLife.58945) · [Versioned source data, CC BY 4.0](https://doi.org/10.5281/zenodo.3858845).

The source fit and residual bank use the MDCK island data of Saraswathibhatla et al. [Study](https://doi.org/10.1038/s41597-020-0540-5) · [Low density](https://doi.org/10.6084/m9.figshare.12158757.v1) · [High density](https://doi.org/10.6084/m9.figshare.12158784.v1) · [Cytochalasin D](https://doi.org/10.6084/m9.figshare.12158970.v2) · [CN03 1–4](https://doi.org/10.6084/m9.figshare.12159441.v1) · [CN03 5–8](https://doi.org/10.6084/m9.figshare.12159024.v1).

The field archives contain derived arrays in physical units and their observation masks. The dataset authors released their original records under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Here we estimated image motion in Wolf, extracted and converted the source vectors for Heinrich, and evaluated the same frozen predictors in both cohorts. Upstream images and full MATLAB files remain available at the source DOIs. The raw-to-field scripts are provided for provenance where the corresponding source passes the measurement checks. The offline replay described above starts with deposited derived fields and requires no remote data access after environment setup. Read [Results and biological replication](RESULTS.md) for the outcome of the four condition comparisons.
