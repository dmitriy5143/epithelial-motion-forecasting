"""Recalculate the comparisons and render all six TIFFs in manuscript order."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from matplotlib import font_manager
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def digest(path):
    data = path.read_bytes()
    if path.suffix.lower() == ".csv":
        data = data.replace(b"\r\n", b"\n")  # Platform checkout line endings.
    return sha256(data).hexdigest()


def run(script, *args):
    subprocess.run([sys.executable, "-B", str(HERE / script), *map(str, args)],
                   cwd=ROOT, check=True)


def check_image(path, expected, preview):
    """Check both the distributed reference and the independently rendered plate."""
    reference = HERE / "figures" / path.name
    if digest(reference) != expected:
        raise ValueError(f"{path.name} in publication/figures differs from the reference digest")
    with Image.open(reference) as ref, Image.open(path) as im:
        dpi = im.info["dpi"]
        assert im.mode == "RGB" and im.n_frames == 1 and im.info["compression"] == "tiff_lzw"
        assert im.size == ref.size and dpi == ref.info["dpi"]
        assert 300 <= dpi[0] <= 600 and dpi[0] == dpi[1]
        assert 2.63 <= im.width / dpi[0] <= 7.5 and im.height / dpi[0] <= 8.75
        assert path.stat().st_size < 10_000_000
        dimensions = im.size
        im.thumbnail((1440, 1600), Image.Resampling.LANCZOS)
        im.save(preview)
    actual = digest(path)
    return dict(sha256=actual, matches_reference=actual == expected,
                size_px=dimensions, dpi=int(dpi[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new directory for figures, previews and checks")
    parser.add_argument("--exact", action="store_true", help="require six byte-identical TIFFs")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use a Python environment with assertions enabled.")
    out = args.out.resolve()
    reference = json.loads((HERE / "figure_checksums.json").read_text(encoding="utf-8"))
    for name, expected in reference["inputs"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"{name} differs from the reference input")
    out.mkdir(parents=True, exist_ok=False)
    (out / "previews").mkdir()
    run("verify_data.py")
    run("verify_forecasts.py")
    run("overview/overview.py", "--root", ROOT, "--out", out)
    # S1 Data retains its published figure identifiers. Only the manuscript order changes.
    font = "Arial" if "Arial" in font_manager.get_font_names() else "DejaVu Sans"
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        panels = Path(tmp) / "panels"
        run("make_figures.py", panels, "--font", font)
        for i in range(1, 5):
            shutil.move(panels / f"Fig{i}.tif", out / f"Fig{i+1}.tif")
        shutil.copyfile(panels / "source_hashes.json", out / "source_hashes.json")
    run("draw_tlili.py", ROOT / "tlili/reference/tables.zip", out / "Fig6.tif",
        "--font", font, "--report", out / "paired_observations.json")
    receipt = {}
    for i in range(1, 7):
        name = f"Fig{i}.tif"
        receipt[name] = check_image(out / name, reference["figures"][name],
                                    out / "previews" / f"fig{i}.png")
    (out / "checks.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    exact = sum(item["matches_reference"] for item in receipt.values())
    print(f"TIFF hashes matching the reference: {exact}/6")
    if exact != 6:
        print("Check fonts and library versions. See checks.json.")
        if args.exact:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
