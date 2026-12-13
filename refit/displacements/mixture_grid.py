"""Recompute the Gaussian mixture configuration choice on validation films."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from heads import Scaling, fit_mixture
from nested import SEEDS, TRAIN, VAL, read, write


def grid(inputs):
    scores = []
    for components in (1, 5):
        for decay in (.0001, .01):
            values = {}
            for seed, folder in zip(SEEDS, inputs, strict=True):
                print(f'Components {components}, decay {decay}, seed {seed}', flush=True)
                train = read(folder / 'final/train.npz', TRAIN)
                val = read(folder / 'final/validation.npz', VAL)
                norm = Scaling.fit(train['features'], train['target_px'] - train['proposal_px'])
                _, trace = fit_mixture(train, val, norm, seed=seed, components=components,
                                       weight_decay=decay, epochs=112, historical=True)
                values[str(seed)] = trace['validation_score']
            scores.append(dict(components=components, weight_decay=decay, seeds=values,
                               mean_nll=float(np.mean(list(values.values())))))
    return dict(validation=scores, selected=min(scores, key=lambda x: (x['mean_nll'], x['components'],
                                                                        x['weight_decay'])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, nargs=3, required=True, metavar=('SEED7', 'SEED42', 'SEED123'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or len({p.resolve() for p in args.inputs}) != 3:
        parser.error('Choose an unused output path and three distinct input directories.')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    results = grid(args.inputs)
    write(args.out, results)
    print(json.dumps(results['selected'], indent=2))
    if (results['selected']['components'], results['selected']['weight_decay']) != (5, .01):
        raise SystemExit('Validation selected a different configuration. See the report.')


if __name__ == '__main__':
    main()
