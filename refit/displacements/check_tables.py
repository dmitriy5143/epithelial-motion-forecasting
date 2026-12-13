"""Recompute the three S1 generator tables directly from newly issued vectors."""

import argparse
import csv
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from nested import REPO, SEEDS, TEST
from reproduce import fair_energy


METRICS = ['proposal', 'selected', 'ensemble_mean', 'nearest']
MSE = [k + '_mse_px2' for k in METRICS]
RMSE = [k + '_rmse_px' for k in METRICS]
ENERGY = 'fair_energy_px'
NAMES = {'diffusion': 'diffusion', 'mixture': 'gaussian_mixture'}


def score_banks(runs):
    for seed, folder in zip(SEEDS, runs, strict=True):
        for film in TEST:
            for offset in (0, 100000, 200000):
                name = f'seed{seed}_movie{film}_mc{offset}.npz'
                with (np.load(folder / name, allow_pickle=False) as fit,
                      np.load(REPO / 'study/modules/historical/input' / name, allow_pickle=False) as observation):
                    np.testing.assert_array_equal(fit['example_id'], observation['example_id'])
                    target = observation['target'].astype(float)
                    for key, label in NAMES.items():
                        bank = fit[key].astype(float)
                        chosen = fit[key + '_selected']
                        if bank.shape != (9000, 64, 2) or not np.all(np.any(np.all(bank == chosen[:, None], 2), 1)):
                            raise ValueError(f'Invalid candidate bank or selected vectors in {name}.')
                        row = dict(generator=label, recording=film, training_seed=seed, draw_offset=offset,
                                   origins_per_bank=len(target), ensemble_size=bank.shape[1])
                        for metric, estimate in zip(MSE[:3], (fit['proposal'], chosen, bank.mean(axis=1)), strict=True):
                            row[metric] = np.mean(np.sum((estimate - target) ** 2, axis=1))
                        row[MSE[3]] = np.mean(np.sum((bank - target[:, None]) ** 2, axis=2).min(axis=1))
                        row[ENERGY] = fair_energy(bank, target)
                        yield row


def summarize(rows):
    films, macro = [], []
    for label in NAMES.values():
        for film in TEST:
            group = [r for r in rows if r['generator'] == label and r['recording'] == film]
            record = dict(generator=label, recording=film)
            for x, y in zip(MSE, RMSE, strict=True):
                record[y] = np.sqrt(np.mean([r[x] for r in group]))
            record[ENERGY] = np.mean([r[ENERGY] for r in group])
            films.append(record)
        macro.append(dict(generator=label, **{k: np.mean([r[k] for r in films if r['generator'] == label])
                                              for k in RMSE + [ENERGY]}))
    return films, macro


def table(folder, name, rows, identifiers):
    filename = f'generator_{name}.csv'
    with (folder / filename).open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with ZipFile(REPO / 'publication/S1_Data.zip') as archive:
        with archive.open('generators/' + filename) as source:
            expected = list(csv.DictReader(TextIOWrapper(source, encoding='utf-8-sig')))

    def index(row):
        return tuple(str(row[col]) for col in identifiers)

    if sorted(map(index, rows)) != sorted(map(index, expected)) or set(rows[0]) != set(expected[0]):
        raise ValueError(f'Unexpected rows or columns in {filename}.')
    comparison = {index(r): r for r in expected}
    error = max(abs(float(r[k]) - float(comparison[index(r)][k])) for r in rows for k in r if k not in identifiers)
    if not np.isfinite(error):
        raise ValueError(f'Nonfinite comparison for {filename}.')
    print(f'{filename} ({len(rows)} rows), maximum absolute difference {error:.4g}')
    return error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs=3, type=Path, required=True, metavar=('SEED7', 'SEED42', 'SEED123'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    banks = list(score_banks(args.runs))
    films, macro = summarize(banks)
    differences = [
        table(args.out, 'banks', banks, ['generator', 'recording', 'training_seed', 'draw_offset']),
        table(args.out, 'recordings', films, ['generator', 'recording']),
        table(args.out, 'macro', macro, ['generator']),
    ]
    if max(differences) > 1e-9:
        raise SystemExit('Recomputed values differ from S1 Data. Inspect the three saved tables.')


if __name__ == '__main__':
    main()
