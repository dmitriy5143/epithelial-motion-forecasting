# Refit the historical MDCK Edge displacement forecasts

This workflow reproduces the individual-cell comparison in Figure 2A and the paired generator analysis in S1. It starts with the published particle tracks or, for a shorter run, the intermediate numerical inputs for the generators. The [track-only benchmark](README.md) asks a different question about changing the starting predictor. Figure 2B uses a separate DCIS.COM dataset and [archived endpoint errors](../../study/modules/historical/SOURCES.md).

## What to run

| Question | Starting point | Check |
|---|---|---|
| Can I recompute the reported scores without fitting? | [Issued vectors](../../ensembles/README.md) | [Verify the figures and data](../../REPRODUCE.md) |
| Can I train the generators and choose an advance rule? | [Intermediate inputs for three seeds](https://github.com/dmitriy5143/epithelial-motion-forecasting/releases/tag/v0.5.0) | Run steps 1, 2 and 4 below. |
| Can I construct those inputs myself? | [Original track archive](https://zenodo.org/records/4959169/files/MDCK_Edge_XMLs.zip?download=1) | Run steps 1 and 3. Use these inputs in step 4. |
| Can I recover the two generator rows in S1? | Nine draws per recording and family across all three seeds | Run step 5. |

### 1. Environment

Run the following shell commands at the repository root with Python 3.12. The reference CPU run used macOS on Apple silicon and four PyTorch threads per fit. Start with one seed. Every output directory should be new.

```sh
python3.12 -m venv ../displacement-env
PY=../displacement-env/bin/python
D=refit/displacements
"$PY" -m pip install -r "$D/requirements.txt"
"$PY" -B "$D/check_prefix.py"
```

The prefix test changes and truncates future coordinates in synthetic tracks with a fixed cohort. It checks earlier input features and edges. This tests the code after tracking. It cannot establish that the published tracking algorithm used only past images or that cell identities are correct.

### 2. Shorter route from intermediate arrays

```sh
"$PY" -B "$D/packets.py" --seed 7 --fetch --out ../frozen7
INPUT=../frozen7/inputs
```

For offline use replace `--fetch` with `--zip /path/to/displacement-inputs-seed7.zip`. Each archive is approximately 123 MB and contains 20 NPZ files and a source notice. The loader verifies [SHA-256, file sizes](reference/packets.json) and member names before extraction. It loads numeric arrays and Unicode identifiers with pickle disabled. No model parameters are required.

### 3. Longer route from public tracks

Save [MDCK_Edge_XMLs.zip](https://zenodo.org/records/4959169/files/MDCK_Edge_XMLs.zip?download=1) next to the repository. The loader verifies the archive digest. The [input specification](EDGE_INPUTS.md) documents the actual cohort rule for all ten recordings, frame gaps, numerical transformations, tied neighbours and measurement limitations.

```sh
XML=../MDCK_Edge_XMLs.zip
"$PY" -B "$D/check_edge_inputs.py" "$XML" --all-folds --strict
"$PY" -B "$D/check_issue.py" --archive "$XML"
"$PY" -B "$D/baseline.py" --archive "$XML" --seed 7 --out ../rebuilt7
INPUT=../rebuilt7
```

The initial issue-time test uses fixed random weights. Add `--refit` to that test to repeat the five-film point fit before changing the held labels. The test changes displacements and eligibility independently after fitting. A separate change to the most recent measured motion checks that the forecast responds to its inputs.

The baseline command trains 16 point predictors for one seed. It stores training traces and held numerical predictions for each subset in `subsets/`. Run one subset at a time by default. On a machine with sufficient memory, add `--workers 3` for concurrent fits. Each worker can use several GB of RAM. Use `--resume` after an interrupted subset run with the same code, dependencies, thread count and archive. Resume checks the saved configuration and file hashes before using finished subsets.

If you also extracted the intermediate archive in step 2, compare the ordered IDs and every numeric array before continuing.

```sh
"$PY" -B "$D/packets.py" --seed 7 --reference ../frozen7/inputs \
  --compare ../rebuilt7 --out ../comparison7 --exact
```

The exact check requires identical numerical values. A difference in floating-point operations or nearest-neighbour tie order can affect training. Keep the report and inspect differences by split and column group. Omit `--strict` on graph fingerprints and `--exact` on packet comparisons to report numerical differences without stopping at the first discrepancy.

### 4. Generators, validation choice and issued forecasts

Use the value of `INPUT` set in step 2 or step 3. Repeat with seeds 42 and 123, changing the seed and corresponding directory names throughout.

```sh
"$PY" -B "$D/nested.py" --inputs "$INPUT" --seed 7 --out ../run7
"$PY" -B "$D/compare_nested.py" --run ../run7 --seed 7 --out ../comparison7.json
```

The run saves training traces, validation scores, the selected rule for each generator, nine forecast files and per-draw scores. The comparison verifies ordered origin IDs, membership of each selection in its bank, consistency with the reported validation winner, the starting forecast, all 64 issued vectors, the selected vector and the mixture conditional mean. The default tolerance for the forecast values is zero. A specified `--atol` changes the allowed absolute difference in pixels. Report that value together with the actual deviations. Two candidate scores can be close enough that a very small numerical change switches the selected member. The sampling code preserves the recorded order of float32 addition for this reason.

### 5. Checks across all three initializations

The first command independently repeats the twelve validation fits that determined the fixed mixture configuration. The second rebuilds the three generator tables from the newly issued predictions and the observations. Replace the three `frozen…/inputs` paths with `rebuilt7`, `rebuilt42` and `rebuilt123` if you trained the point predictors yourself.

```sh
"$PY" -B "$D/mixture_grid.py" --inputs ../frozen7/inputs ../frozen42/inputs ../frozen123/inputs \
  --out ../mixture-grid.json
"$PY" -B "$D/check_tables.py" --runs ../run7 ../run42 ../run123 --out ../generator-tables
```

For each recording, average the nine mean squared errors, then take the square root. Average the three recording RMSEs with equal weights. For the fair energy score, average the scores directly. The table check compares 54 bank rows, six recording rows and two summary rows against [S1 Data](../../publication/S1_Data.zip) with absolute tolerance 1e-9 in the respective table units.

| Generator | Starting RMSE (px) | Selected RMSE (px) | Ensemble mean RMSE (px) | Closest after observation (px) | Fair energy score (px) |
|---|---:|---:|---:|---:|---:|
| Diffusion | 20.672 | 20.897 | 20.800 | 5.475 | 12.699 |
| Gaussian mixture | 20.672 | 20.831 | 20.850 | 5.792 | 12.708 |

## Evidence from release verification

| Starting point | Run for this release | Agreement with recorded outputs |
|---|---|---|
| Public track XML | [16 point fits for seed 7](reference/from_tracks_seed7.json) | All 20 input packets matched, including ordered IDs and all 61 feature columns. The largest numerical difference was zero. |
| Archived subset predictions | [Assembly for all three seeds](reference/baseline_audit.json) | All 60 packets matched the originally retained inputs before removing diagnostic labels. The XML-to-point training run above was repeated for seed 7 only. |
| Released intermediate arrays | [Nested training for three seeds and the validation grid](reference/nested_replay.json) | Every candidate and selected displacement matched the recorded output across both families and all 54 banks. All twelve mixture validation scores were recovered. |

The seed-7 checks meet at the 20 matching input packets. The downstream training used the archived numerical arrays so the two checks can be repeated independently. The largest absolute difference from a saved S1 table entry was below 6 × 10⁻¹³ in the table's units. These checks cover the CPU configuration described above.

## Fitting design

1. **Point prediction.** There are five training films (04, 05, 06, 08 and 09), two validation films (02 and 07) and three previously studied diagnostic films (03, 10 and 11). Each subset uses its own training normalizers. A 48-unit GRU reads the last six observed displacements. A network with widths 32 and 24 adds a coarse velocity-field correction. The graph predictor uses three message-passing steps with 72 node and 56 edge channels. Each stage freezes earlier stages and selects its checkpoint on validation. [Training, loss functions and stopping rules](baseline.py)
2. **Inputs to the generators.** The 61 columns include 30 history and prediction components, nine current state descriptors, 14 neighbourhood components and eight summaries of a fixed set of 85 analytical alternatives. These summaries precede the generation of the 64 scored candidates. Each ID encodes film, one-based particle ordinal and origin frame. The response is the two-dimensional displacement six frames later, in native pixels. The three diagnostic input files omit the response.
3. **Nested exclusion.** Each seed uses ten three-film subsets, five four-film subsets and one five-film fit. For the final generators, each of the 97,669 training rows has a starting forecast from the other four films. To create a candidate bank for training the selection rule, exclude one entire outer film. Fit the generators on the remaining four films, with each starting forecast trained on the other three. Apply those generators to the excluded film. Pool the five held banks for selector training. The ordered rows of this pool are checked against the final cross-fitted training inputs.
4. **Validation.** The generators use a fixed sample of 7,000 validation origins. The diffusion comparison uses 16 steps and scale 1.1. The mixture pilot compares one or five components and AdamW decay 0.0001 or 0.01 by validation negative log likelihood in pixel coordinates, weighting films and then seeds equally. The selected mixture has five components and decay 0.01. Shared ridge and neural point rules are tuned over four diffusion sampling configurations. A candidate-risk network is fitted separately for each generator. For each family and seed the lowest validation RMSE selects one of the three advance rules. This asymmetry limits comparisons between architectures.
5. **Evaluation.** Each seed uses 9,000 origins per diagnostic film and three random draws per origin. The draws share the same origins within a seed. Different seeds have overlapping origin sets. The code saves each forecast before opening the diagnostic endpoint for scoring. The nine draws per film represent algorithmic variation. The biological unit of comparison remains the recording.

This workflow repeats the specified study configuration. It does not rerun the exploratory search that preceded this configuration. The same validation recordings serve multiple selection stages. The fixed diagnostic material supports a reproduction check and cannot establish prospective generalization to independent cultures.

**Source and reuse.** Julienne LaChance, Kevin Suh and Daniel Cohen, [Zenodo 4959169](https://doi.org/10.5281/zenodo.4959169), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [rights notice](../../RIGHTS.md) distinguishes software, numerical archives and publication materials.
