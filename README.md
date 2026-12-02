# Forecasting collective epithelial motion

Research code and data for comparing forecasts of epithelial motion in time-lapse microscopy, including recordings of Madin–Darby canine kidney (MDCK) epithelial cells. We ask how much information about a future displacement is available when a forecast is issued, and how far a successful forecast supports a physical interpretation of tissue motion.

The study separates an individual cell's displacement over a fixed horizon from the local velocity measured between two images of an epithelial tissue. For a generator issuing multiple candidates, the distance to whichever candidate is closest **after observation** measures coverage. We evaluate point forecasts separately and compare complete ensembles with the fair energy score.

Start with the [Russian manuscript, five figures and supporting data](publication/README.md). The [reproduction guide](REPRODUCE.md) lists the inputs, expected checks and commands for each result.

## Analyses

| Directory | Scientific question |
| --- | --- |
| [Study](study/README.md) | How well can an available predictor select or correct future displacements? Do motion history, spatial structure and independently measured traction improve the prediction or interpretation of local velocity? |
| [Sensitivity analyses](sensitivity/README.md) | How do observation error, recording composition and the uncertainty in mechanical reconstruction affect the conclusions? |
| [Paired measurement of a single MDCK movie](tlili/README.md) | Does the best of nine forecasts change when the same hour of movement is measured by a phase landmark or a nuclear marker? |
| [Image-based remeasurement](observation/README.md) | Can the two sets of tracked positions be rebuilt from the authors’ original movies? |
| [Saved cell-displacement candidates](ensembles/README.md) | Can complete-ensemble and closest-candidate scores be reconstructed from all 64 issued vectors per window? |
| [Kinematic, distributional and temporal controls](controls/README.md) | How does hourly extrapolation rank across recordings, and how sensitive are the ensemble and tissue-model conclusions to the choice of control? |
| [External MDCK tests](transfer/README.md) | Which findings reproduce on previously unscored tissues with frozen predictors, a fixed bank of 64 candidates, and different conditions and sampling intervals? |

The [six analysis figures](study/results/README.md) give additional comparisons by recording date and motion measurement. The [field archives](https://github.com/dmitriy5143/epithelial-motion-forecasting/releases/tag/v0.1.0) supply the derived velocities for the external replay.

## Result of the external test

In two 10-minute recordings from Wolf and colleagues and 68 expanding tissues recorded at 20-minute intervals by Heinrich and colleagues, randomizing candidate directions retained 99.53–100.56% of the retrospective improvement across the four conditions examined. We preserved the lengths of the sampled corrections. Persistence had the lowest point error in both Wolf recordings. Scalar memory had the lowest average point error in the small and large Heinrich tissues. Holding the ensemble centre fixed showed that the contribution of direction to the fair energy score depended on the chosen centre.

Independence is documented at the level of experimental preparations for a subset of the 70 recordings. In the initial-density subgroup for which Heinrich and colleagues report five independent experiments per tissue size, the retention estimates were 101.12% for small tissues and 100.05% for large tissues. Values above 100% mean the randomized bank achieved a slightly lower retrospective error. [Wolf data](https://zenodo.org/records/5880000) · [Heinrich data](https://zenodo.org/records/3858845) · [Heinrich study and experiment descriptions](https://doi.org/10.7554/eLife.58945)

## Attribution and reuse

The component documentation identifies source datasets, units, transformations, access conditions and measurement limitations. Third-party materials retain their respective terms. Publication of the study code in this repository preserves its existing rights notice. [Rights and attribution](RIGHTS.md)
