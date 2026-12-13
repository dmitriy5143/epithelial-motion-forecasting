# Historical cell-displacement ensembles

Each compressed array contains 64 predicted Cartesian endpoint displacements in native pixels per forecast origin and the corresponding public example identifiers. The measured displacements, proposal centres and archived scores are in [the matching recording files](../study/modules/historical/input/). The 27 arrays cover three previously examined MDCK Edge recordings, three training seeds and three draws per seed. Each training seed uses 9,000 windows per recording. Its three draws repeat those windows. The samples from different seeds overlap. The [paired mixture comparison](mixture/README.md) includes all mixture vectors, the analytic conditional mean, the intersection of origins across seeds and two empirical residual controls.

With the [study dependencies](../study/requirements.lock.txt) installed, run from the repository root:

```sh
python ensembles/verify.py --out ensemble-check.json --workers 2
```

The check aligns identifiers, validates the archives, recomputes squared distance to the closest candidate and the fair energy score, and generates three isotropic controls per window with the same proposal centre and correction lengths. It compares all eight example-level quantities against their archived values and reports maximum absolute discrepancies. For training from the original tracks or intermediate arrays, follow the [nested refit](../refit/displacements/HISTORICAL.md).
