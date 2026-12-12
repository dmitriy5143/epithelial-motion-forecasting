"""Extract the panel B velocity map from low-density MDCK island 1 (CC BY 4.0).

Data: Aashrith Saraswathibatla (2020), Low density islands, version 1.
https://doi.org/10.6084/m9.figshare.12158757.v1
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat

DIGESTS = {
    "cell_displacements.mat": "e30ef4f6e97e7fc051b65390376906cc81a4be04132ff83e416a4616f7f4e3aa",
    "domain.tif": "98c46b6624cfe3874a70bd212dfb8e709ee3ee3d0e64c3bb2cda7b4d61ea169f",
}


def extract(source):
    """Use one measured interval, from images 7 to 8, and the mask at image 8."""
    for name, signature in DIGESTS.items():
        with (source / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != signature:
                raise ValueError(f"{name}: expected the original low-density island 1 file")
    data = loadmat(source / "cell_displacements.mat", variable_names=["x", "y", "u", "v"])
    with Image.open(source / "domain.tif") as stack:
        stack.seek(7)
        mask = np.array(stack) > 0
    # Positions are one-based pixel coordinates. Velocity axes follow image axes.
    subset = np.s_[6::15, 9::15]
    x, y = data["x"][subset], data["y"][subset]
    keep = mask[y.astype(int) - 1, x.astype(int) - 1]
    dx = data["u"][:, :, 6][subset][keep]
    dy = data["v"][:, :, 6][subset][keep]
    site = np.array([data["x"][96, 84], data["y"][96, 84]])
    assert mask[site[1] - 1, site[0] - 1]
    assert np.count_nonzero((x[keep] == site[0]) & (y[keep] == site[1])) == 1
    return dict(x=x[keep], y=y[keep], u=dx * (.66 / 10), v=dy * (.66 / 10),
                mask=mask[::4, ::4], site=site)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="directory with the two source files")
    parser.add_argument("--out", type=Path, required=True, help="new directory for the numerical map")
    args = parser.parse_args()
    data = extract(args.source)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "velocity_map.npz").open("xb") as stream:
        np.savez_compressed(stream, **data)
    packaged = Path(__file__).with_name("velocity_map.npz")
    if packaged.exists():
        with np.load(packaged, allow_pickle=False) as supplied:
            for name, values in data.items():
                np.testing.assert_array_equal(values, supplied[name])
        print("All map arrays match the supplied data.")


if __name__ == "__main__":
    main()
