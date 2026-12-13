# Inputs to the MDCK Edge point predictor

The sole data input is [MDCK_Edge_XMLs.zip](https://zenodo.org/records/4959169/files/MDCK_Edge_XMLs.zip?download=1)
from [Zenodo record 4959169](https://zenodo.org/records/4959169). Pass the original
ZIP file or its containing directory. The loader checks SHA-256 before
opening recordings 02–11. It never needs a local tracking table, a fitted
model, or a cache from an earlier run.

## Independent check

Run from the directory containing the scripts with NumPy, SciPy and PyTorch installed.

```sh
python check_edge_inputs.py /path/to/MDCK_Edge_XMLs.zip --all-folds --strict
```

Omit `--all-folds` for the five-film fit only. With `--strict`, any numerical
fingerprint mismatch fails. Without it, a numerical mismatch is reported
as `"exact": false`. Nonfinite values, cross-frame or cross-film edges,
unexpected counts and archive mismatches always fail. Floating-point
instructions or neighbor tie ordering can vary by platform. The reference
environment was macOS arm64 with Python 3.12, NumPy 2.0.2, SciPy 1.17.1 and
PyTorch 2.8.0 on CPU.

`edge_inputs_reference.json` contains counts and SHA-256 digests computed
from the original numerical inputs, independently of the XML reconstruction.
For each training set, the digest covers all 24 graph fields for each of
three splits, nine normalization arrays, the position denominator and the
training speed scale. Field names, shapes, dtypes and row-major bytes are
hashed. This check covers the predictor inputs. Training, prediction and
candidate generation require separate checks.

## Cohort and timing

- Particle IDs follow the one-based XML order within each recording.
  Time is in frames, position in pixels. The decimal conversion reproduces
  the intermediate rounding of the coordinate tables used for the study.
- The initial rectangle is centered on the first-frame coordinate medians.
  Its sides span √0.08 of the observed range in each axis. This rectangle
  was empty in **all ten recordings**. The fallback ranked first-frame
  particles by Euclidean distance from those medians, scaling each axis by
  its sample standard deviation. The closest 8% by count, rounded upward,
  formed the fixed cohort. The cohort sizes in order from 02 to 11 were
  580, 502, 522, 509, 529, 547, 514, 600, 570 and 566.
- Each forecast origin requires six consecutive observed displacements.
  The outcome is displacement over the following six consecutive frames.
  Missing future observations affect scoring eligibility only. Within an
  eligible history frame, all visible cohort members supply context, including
  those with an incomplete history. Gaps are never interpolated.
- Train on 04, 05, 06, 08 and 09. Validate on 02 and 07. The diagnostic
  films are 03, 10 and 11. In a refit, excluded training films are held
  separately by identity in the test graph. All scaling constants and
  image extents are estimated on the current training subset.

| Split for the five-film fit | Visible nodes | Eligible outcomes before sampling | Directed edges | Self-edges |
|---|---:|---:|---:|---:|
| Training | 114,841 | 97,669 | 588,768 | 1 |
| Validation | 48,365 | 40,842 | 281,384 | 2 |
| Diagnostic | 70,330 | 59,662 | 405,068 | 2 |

## Context

The input includes position, distance to estimated boundaries, a jump
score based on up to nine recent observed speeds, and coarse flow. The
first flow estimate averages velocities beyond 50 pixels. The second
uses ranks 9–32 beyond that radius with Gaussian weights of width
100 pixels. Short-range edges use the ten nearest ranks within 50 pixels
after discarding the first search hit. Coincident coordinates caused
five self-edges out of 1,275,220 directed edges. These ties are preserved
for agreement with the original fit. At zero distance the radial vector
is zero. Distance kernels and velocity components are descriptive
predictors. The jump score has no independent calibration against manual
tracking, and the kernels do not provide measured forces.
