"""Verify the release files, rerun four analyses and export the six study figures."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
MODULES = ("historical", "controls", "forecast", "observers")
FIGURES = (
    ("historical/coverage.png", "Forecast candidates on Edge and DCIS"),
    ("historical/physics.png", "Kinematic structure and mechanical reconstruction"),
    ("controls/figure_controls.png", "Forecast mean, residual direction and temporal support"),
    ("forecast/forecast_traction.png", "Forecast errors and spatial associations with prior traction"),
    ("forecast/ssbd265_dates.png", "Frozen forecasts on three SSBD265 dates"),
    ("observers/figure_devany.png", "Two measurements of movement on the same Devany windows"),
)


def verify():
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    for rel, expected in manifest["files"].items():
        path = ROOT / rel
        if path.stat().st_size != expected["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest() != expected["sha256"]:
            raise ValueError(f"Release file differs from its manifest: {rel}")
    print(f"Verified {len(manifest['files'])} bundled files", flush=True)


def export_figures(work):
    from PIL import Image
    dest = work / "figures"
    dest.mkdir()
    with (dest / "index.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "regenerated_from", "description", "width", "height", "dpi"])
        for index, (rel, title) in enumerate(FIGURES, start=1):
            file = f"Fig{index}.tif"
            with Image.open(work / rel) as image:
                raster = image.convert("RGB")
                width, height = raster.size
                if not (789 <= width <= 2250 and height <= 2625):
                    raise ValueError(f"Unexpected native dimensions for {rel}: {raster.size}")
                raster.save(dest / file, compression="tiff_lzw", dpi=(300, 300))
            if (dest / file).stat().st_size > 10_000_000:
                raise ValueError(f"File exceeds figure size limit: {file}")
            writer.writerow([file, rel, title, width, height, 300])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", help="New output directory outside the release folder")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--ssbd-fields", type=Path, help="Directory containing three fields rebuilt from original SSBD images")
    args = parser.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE") not in (None, "", "0"):
        parser.error("run with Python assertions enabled")
    verify()
    if args.verify_only:
        return
    if args.output is None:
        parser.error("supply a new output directory or --verify-only")
    if args.ssbd_fields is None:
        parser.error("supply --ssbd-fields as described in README.md")
    fields = args.ssbd_fields.resolve()
    expected = {f'SSBD265_{day}.npz' for day in ('20220405', '20220406', '20220410')}
    if {p.name for p in fields.glob('*.npz')} != expected:
        parser.error("expected exactly the three reconstructed SSBD265 recordings in --ssbd-fields")
    out = args.output.resolve()
    if out.exists() or out.is_relative_to(ROOT):
        parser.error("choose a new directory outside the release source")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".reproduce-") as tmp:
        scratch = Path(tmp)
        work = scratch / "outputs"
        work.mkdir()
        env = os.environ.copy()
        env.update(SSBD_FIELD_DIR=str(fields), MATPLOTLIBRC=str(ROOT / "matplotlibrc"), MPLBACKEND="Agg", MPLCONFIGDIR=str(scratch / "matplotlib"), PYTHONDONTWRITEBYTECODE="1",
                   PYTHONNOUSERSITE="1", PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", SOURCE_DATE_EPOCH="1795737600")
        for name in MODULES:
            print(f"Rebuilding {name}", flush=True)
            subprocess.run([sys.executable, "-B", str(ROOT / "modules" / name / "run.py"), str(work / name)],
                           env=env, cwd=scratch, check=True)
        export_figures(work)
        work.rename(out)
    print(f"Completed. Results in {out}", flush=True)


if __name__ == "__main__":
    main()
