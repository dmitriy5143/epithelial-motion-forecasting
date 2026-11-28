# Figures and supporting data

The four figures describe forecasts of cell displacement, local velocity and traction-associated errors. The [supplementary methods in Russian](S1_Text.docx) give the forecasting equations, experimental units, rules for selecting a candidate and sensitivity analyses. The [supporting data](S1_Data.zip) include the values in every figure and in Table 1, summaries by recording, the experimental units, a variable dictionary and the source datasets. Open README.txt and files.csv in the archive for aggregation rules and units. Individual cell displacements are expressed in the native coordinates of the source recording. Local velocity errors are in µm/min.

From the repository root, with the [study dependencies](../study/requirements.lock.txt) installed, run:

~~~sh
python publication/verify_data.py
python publication/verify_forecasts.py
python publication/make_figures.py journal-figures
~~~

The first command checks the archive manifest and recomputes the main results from the supplied recording, field or interval tables. The second reimplements the five frozen rules from the two parameter tables in S1 Data and checks their outputs against the reference implementation. The test covers zero velocity, both speed thresholds and clipping of velocity changes. The plotting command reads the original result tables in this checkout and creates a new output directory with four 450 dpi TIFF figures, PNG previews, their English captions and an index of source checksums. The publication figures use Arial. For a preview on a machine with different fonts, pass an installed font name such as `--font "DejaVu Sans"`. Exact image reproduction depends on the font files and graphics-library versions. Pre-rendered [TIFF figures](figures/) are included.

For the first figure, the error of the closest candidate uses the measured endpoint. The selector and continuous correction use information available when issuing the forecast. For Fig 2, percentage changes are paired within islands. For Fig 3B, retention is a ratio of improvements calculated after aggregating errors within each external condition. In Fig 4B a positive value indicates that adding mechanical predictors increased the error. In Fig 4C the perturbation amplitude refers to the standard deviation of the error in a single position coordinate in a frame.

Historical cell-forecast comparisons can be checked from saved predictions and scores. Reproducing the exact original generator training and random draws would also require the corresponding training state. The external velocity-field archive and [replay](../transfer/README.md) support evaluation of the frozen forecasts on 70 recordings. The [study](../study/README.md) and [sensitivity analyses](../sensitivity/README.md) describe the inputs for each comparison.
