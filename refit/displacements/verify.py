"""Verify the track-only result tables against this release on an independent run."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def compare_results(expected_path, actual_path, text_keys):
    expected, actual = read(expected_path), read(actual_path)
    if not expected or len(expected) != len(actual):
        raise ValueError(f'Unexpected number of rows in {actual_path.name}.')
    maximum = 0.
    for correct, received in zip(expected, actual):
        if correct.keys() != received.keys():
            raise ValueError(f'Column names differ in {actual_path.name}.')
        for key in correct:
            a, b = correct[key], received[key]
            if key in text_keys or not a:
                if a != b:
                    raise ValueError(f'Unexpected {key} {b!r} in {actual_path.name}.')
            else:
                difference = abs(float(a) - float(b))
                if not math.isfinite(difference) or difference > 1e-4:
                    raise ValueError(f'{actual_path.name}, {correct["movie"]}, {key}: {a} versus {b}.')
                maximum = max(maximum, difference)
    return maximum


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    digest = hashlib.sha256((HERE / 'protocol.json').read_bytes()).hexdigest()
    execution = json.loads((args.output / 'summary.json').read_text())
    if digest != execution['protocol_sha256']:
        raise ValueError('The result was generated under another protocol.')
    names = ('track_only_scores.csv', 'track_only_centers_diagnostic.csv')
    for name in names:
        print(f'{name}: all rows verified, max absolute numeric difference '
              f'{compare_results(HERE / "reference" / name, args.output / name, {"generator", "movie", "validation_rule", "n_origins"}):.3g}')


if __name__ == '__main__':
    main()
