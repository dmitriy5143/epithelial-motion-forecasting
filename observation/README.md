# Rebuild two motion measurements from the public movies

This optional step starts with the original phase-contrast movie S1 and fluorescent nuclear movie S2 from a single MDCK recording. It regenerates the observation tables used by the paired forecast analysis. The separate [forecast replay](../tlili/README.md) starts from those tables and the saved model predictions. The cropped, higher-magnification movie S4 supplies a separate sensitivity analysis. This command covers S1 and S2.

## Run

From the repository root, using Python 3.12 with the [pinned packages](requirements.txt) installed, run:

```sh
python -m pip install -r observation/requirements.txt
python observation/reproduce.py
```

The command downloads the two movies, validates their SHA-256 digests, processes each channel in its own Python process and compares the rebuilt tables against `tlili/inputs/`. It prints the row counts after all three comparisons succeed. By default, intermediate files are held in a temporary directory. To retain both movies, rebuilt tables and `verification.json`, pass `--output path/to/new-directory`. With existing copies of both movies, use `--movies path/to/movie-directory`. Both modes validate the movie checksums. The raw-video check was run with the pinned wheels on macOS, Apple silicon. Other decoder builds or CPU implementations can differ at image edges and optical-flow thresholds; exact agreement is checked on every run.

## Inputs and measurements

The deposited AVI files contain 157 frames, acquired every 10 minutes. Both show the same field of view, 261 pixels wide by 824 pixels high. SHA-256 identifies the inputs used here. The deposited file listing also reports the MD5 digest for each file. [Study](https://doi.org/10.1098/rsos.172421) · [Dryad dataset](https://doi.org/10.5061/dryad.sk512) · [Archive file listing](https://zenodo.org/records/4991621)

| File | Bytes | Deposited MD5 | SHA-256 |
|---|---:|---|---|
| `movie1.avi` (S1) | 9,286,408 | `04845dbfea7ece604a6ad729a9641b21` | `9f5564eb9e6b1965acbe34ce2f98c571a8b7102f7cf3d689fea6d505a544222a` |
| `movie2.avi` (S2) | 11,545,884 | `59d0a4e4796819d530b2149c220bf0a7` | `60f831cbc5605f9599809e6ee4fc54b709dc9ba071afae43f166892aaaa63ce3` |

**S1 phase landmarks.** The detector estimates the centers of dark features within the tissue. Successive positions are linked by optical flow and mutual nearest-neighbor matching, including a backward-flow check. A rejected match starts a new track. Separately, moving the observed landmarks by the local texture flow for six frames provides an alternative estimate of the hour-long displacement.

**S2 nuclei.** A difference of Gaussian filters isolates bright regions in the green channel. A local intensity centroid refines each center. A flow-assisted rule and a geometry-only rule assign separate track IDs to these same detections, breaking tracks across missing detections. See the [fixed detector and linker settings](nuclear_protocol.json). The automated IDs describe algorithmic continuity. Agreement across image channels quantifies sensitivity to motion measurement within one movie.

## What the comparison checks

| Rebuilt observation table | Quantity checked for each row |
|---|---|
| `phase_tracks.csv.gz` | Frame, landmark track ID, image coordinates and signed vertical offset from the upper tissue boundary in the same column |
| `phase_texture.csv.gz` | Start frame, landmark track ID, horizontal and vertical displacement over six frames, and whether the advected point stayed within the image margin |
| `nuclear_tracks.csv.gz` | Frame, primary track ID, center coordinates, within-frame detection ID and geometry-only track ID |

The comparison checks the header, row count, row order and every numerical value against the archived table. It allows equivalent decimal spellings (for instance `1.250` and `1.25`), platform newlines and gzip metadata. Each numerical value must match exactly at its archived precision. The [verified counts](verified_counts.json) cover 870,318 phase observations, 138,865 texture displacements and 920,091 fluorescent observations. Biological identity over time requires independent validation beyond this implementation check.
