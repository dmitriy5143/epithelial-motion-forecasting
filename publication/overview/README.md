# Figure 1. Forecast accuracy and the closest match in hindsight

Run the following command at the repository root in the [figure environment](../README.md#reproduce-the-comparisons) to render just the overview.

```sh
python -B publication/overview/overview.py --root . --out rebuilt --check
```

The program prints the seven statistics, checks the numerical values and creates a single RGB image, `rebuilt/Fig1.tif` (4380 × 4740, 600 dpi, LZW). Use a new output directory for each run. The reference SHA-256 is `62e54b432a3180a21eed4122f15dd495d5ba9a72176461d4efab00fdd9f8cd4b`. The `--check` option requires identical bytes. Exact reproduction was tested on macOS with Arial Regular and Bold and the pinned libraries. On other platforms, fonts or rendering libraries may change the raster. Omit `--check` to inspect a rendering while retaining the numerical checks. The fallback fonts are Liberation Sans and DejaVu Sans. No fonts are distributed.

## What the figure measures

The following CSV files are in `publication/S1_Data.zip`, under `observations/`.

- **A.** The trajectory and candidates are schematic. The ratio of the forecast error to the closest candidate’s error uses equal-weight means of the RMSEs of the three recordings in `edge_movies.csv`.
- **B.** The arrows show the last observed velocity field on one island. The two bars use all 22 islands in `island_velocity.csv`. The script calculates each model’s percentage reduction in component RMSE relative to repeating the last velocity within each island, then averages over islands.
- **C.** The sketches preserve each correction length and show four illustrative candidates. The table uses all 64 candidates per forecast. It reports the mean RMSE of the closest candidate after measurement. Cell results come from `edge_movies.csv` and tissue results from the 22 islands in `historical_ensemble_recordings.csv`.

## Velocity map

The data in `velocity_map.npz` derive from [Aashrith Saraswathibatla (2020), Low density islands, version 1](https://doi.org/10.6084/m9.figshare.12158757.v1) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original study describes [the displacement and mask measurements](https://doi.org/10.1038/s41597-020-0540-5).

For island 1 we retained the 55 displayed positions (`x`, `y`) and their velocity components (`u`, `v`) between images 7 and 8. Positions and the marker `site` use one-based image coordinates in pixels, increasing rightward and downward. Displacements were multiplied by 0.66 µm per pixel and divided by 10 min. The binary `mask` samples image 8 every fourth row and column, starting with the upper left pixel.

To regenerate the extract, unpack the original data and point `--source` to the island 1 directory containing `cell_displacements.mat` and `domain.tif`. The program checks both source file hashes and compares every array against the supplied map.

```sh
python -B publication/overview/extract_map.py --source low_density/island01 --out extracted
```
