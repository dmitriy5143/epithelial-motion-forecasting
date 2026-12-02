"""Extract the three MDCK Edge recordings used for endpoint scoring from source XML."""
import argparse
import hashlib
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np


SOURCE_SHA256 = "f94eb5442d6c0b28233def32f4d5a94d5d99b492b535114b9207c714b9ac29cf"
FILMS = ("03", "10", "11")


def required_positions(packets, film):
    keys = set()
    for seed in (7, 42, 123):
        with np.load(packets / f"seed{seed}_movie{film}_mc0.npz", allow_pickle=False) as data:
            for origin in data["example_id"]:
                _, cell, frame = origin.split("|")
                keys.update((int(cell), t) for t in range(int(frame) - 6, int(frame) + 7))
    return keys


def prepare(archive, output, packets):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unexpected checksum for MDCK_Edge_XMLs.zip")
    output.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as source:
        for film in FILMS:
            root = ElementTree.fromstring(source.read(f"short_edge_XMLs/{film}_Tracks.xml"))
            if (root.get("spaceUnits"), root.get("timeUnits")) != ("pixel", "frame"):
                raise ValueError("Unexpected XML coordinate units")
            required = required_positions(packets, film)
            rows = [(cell, int(spot.attrib["t"]), float(spot.attrib["x"]), float(spot.attrib["y"]))
                    for cell, particle in enumerate(root.findall("particle"), start=1)
                    for spot in particle if (cell, int(spot.attrib["t"])) in required]
            cell, frame, x, y = np.asarray(rows, dtype=np.float64).T
            keys = np.column_stack((cell, frame))
            if len(np.unique(keys, axis=0)) != len(required) or len(rows) != len(required) or not np.isfinite(rows).all():
                raise ValueError(f"Incomplete, duplicated or nonfinite observations in recording {film}")
            np.savez_compressed(output / f"edge_{film}.npz", cell=cell.astype(np.int32),
                                frame=frame.astype(np.int32), xy=np.column_stack((x, y)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--packets", type=Path, default=Path(__file__).resolve().parents[1]
                        / "study/modules/historical/input")
    args = parser.parse_args()
    prepare(args.archive, args.out, args.packets)
