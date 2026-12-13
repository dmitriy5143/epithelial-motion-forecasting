"""Refit the nested MDCK Edge displacement generators and selection rules."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from heads import Scaling, fit_diffusion, fit_mixture, sample_diffusion, sample_mixture
from reproduce import fair_energy
from scorers import (SelectorScaling, fit_point, fit_ridge, fit_risk, nearest, point_neural,
                     point_ridge, rmse, select_risk)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TRAIN = ('04', '05', '06', '08', '09')
VAL = ('02', '07')
TEST = ('03', '10', '11')
SEEDS = (7, 42, 123)
COUNTS = dict(zip(TRAIN, (18976, 18447, 19321, 18880, 22045)))
SAMPLERS = ((1.1, 16), (1.1, 32), (1.25, 16), (1.25, 32))


def write(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def read(path, films, issued=False):
    keys = ['movie', 'example_id', 'features', 'proposal_px']
    if not issued:
        keys.append('target_px')
    with np.load(path, allow_pickle=False) as arrays:
        packet = {k: arrays[k] for k in keys}
    movie, ids = packet['movie'], packet['example_id']
    n = len(ids)
    if set(movie) != set(films) or len(set(ids)) != n or any(v[:2] != m for v, m in zip(ids, movie)):
        raise ValueError(f'Unexpected film or origin IDs in {path.name}.')
    if n != (9000 if issued else 7000 if films == VAL else sum(COUNTS[m] for m in films)):
        raise ValueError(f'Unexpected row count for {path.name}.')
    for key in keys[2:]:
        values = packet[key]
        if values.shape != (n, 61 if key == 'features' else 2) or not np.isfinite(values).all():
            raise ValueError(f'Unexpected values in {key}.')
    return packet


def predictors(packet):
    return {k: v for k, v in packet.items() if k != 'target_px'}


def fit_pair(train, val, seed):
    norm = Scaling.fit(train['features'], train['target_px'] - train['proposal_px'])
    models, traces = {}, {}
    for family, fit in [('diffusion', fit_diffusion), ('mixture', fit_mixture)]:
        models[family], traces[family] = fit(train, val, norm, seed=seed, epochs=112, historical=True)
    return norm, models, traces


def banks(models, norm, query, seed):
    if 'target_px' in query:
        raise ValueError('Outcome supplied at issue time.')
    mixture, mean = sample_mixture(models['mixture'], norm, query, seed=seed, historical=True)
    diffusion = sample_diffusion(models['diffusion'], norm, query, seed=seed)
    return {'diffusion': diffusion, 'mixture': mixture}, mean


def shared_rules(train, val, scaling, validation, seed):
    ridge, points = [], []
    for penalty in (.1, 1., 10., 100.):
        coeff = fit_ridge(train, scaling, penalty)
        point = point_ridge(predictors(val), scaling, coeff)
        score = np.mean([rmse(nearest(b, point), val) for b in validation])
        ridge.append((float(score), penalty, coeff))
    for decay in (.0001, .01):
        net, trace = fit_point(train, val, scaling, validation, seed=seed, weight_decay=decay)
        points.append((trace['validation_score'], decay, net, trace))
    score, penalty, coeff = min(ridge, key=lambda x: x[:2])
    _, decay, net, trace = min(points, key=lambda x: x[:2])
    return coeff, net, dict(ridge_penalty=penalty, ridge_score=score, point_decay=decay,
                            ridge_grid=[v[:2] for v in ridge], point_grid=[v[:2] for v in points],
                            point_trace=trace)


def candidates(query, bank, controls, risk):
    if 'target_px' in query:
        raise ValueError('Outcome supplied to the selection rule.')
    scaling, coeff, net = controls
    return {'ridge': nearest(bank, point_ridge(query, scaling, coeff)),
            'point_mlp': nearest(bank, point_neural(query, scaling, net)),
            'risk_mlp': select_risk(query, scaling, bank, risk)}


def fit_nested(src, out, seed):
    train = read(src / 'final/train.npz', TRAIN)
    val = read(src / 'final/validation.npz', VAL)
    rows, folds, traces = [], [], {}
    for film in TRAIN:
        print(f'Fitting both generators without film {film}', flush=True)
        folder = src / f'exclude{film}'
        inner = read(folder / 'train.npz', [m for m in TRAIN if m != film])
        inner_val = read(folder / 'validation.npz', VAL)
        held = read(folder / 'outer.npz', [film])
        np.testing.assert_array_equal(inner_val['example_id'], val['example_id'])
        np.testing.assert_array_equal(inner['example_id'], train['example_id'][train['movie'] != film])
        norm, models, traces[film] = fit_pair(inner, inner_val, seed)
        bank, _ = banks(models, norm, predictors(held), seed + 741)
        rows.append(held)
        folds.append(bank)
    stack = {k: np.concatenate([held[k] for held in rows]) for k in train}
    order = np.argsort(stack['example_id'], kind='stable')
    for key in train:
        np.testing.assert_array_equal(stack[key][order], train[key], err_msg=key)
    print('Fitting final generators and shared point rules', flush=True)
    norm, models, traces['final'] = fit_pair(train, val, seed)
    write(out / 'generator_traces.json', traces)
    validation, _ = banks(models, norm, predictors(val), seed + 742)
    variants = [validation['diffusion']]
    for scale, steps in SAMPLERS[1:]:
        variants.append(sample_diffusion(models['diffusion'], norm, predictors(val),
                                         seed=seed + 742, scale=scale, steps=steps))
    scaling = SelectorScaling.fit(stack)
    coeff, net, selection = shared_rules(stack, val, scaling, variants, seed)
    controls = scaling, coeff, net
    chosen = {}
    for family, bank in validation.items():
        print(f'Fitting {family} candidate-risk rule', flush=True)
        outer = np.concatenate([fold[family] for fold in folds])
        risk, trace = fit_risk(stack, val, scaling, outer, bank, seed=seed)
        rules = candidates(predictors(val), bank, controls, risk)
        scores = {k: rmse(v, val) for k, v in rules.items()}
        winner = min(scores, key=lambda k: (scores[k], k))
        selection[family] = dict(scores=scores, winner=winner, risk_trace=trace)
        chosen[family] = risk, winner
    write(out / 'validation.json', selection)
    return norm, models, controls, chosen


def evaluate(src, out, seed, fit):
    norm, models, controls, chosen = fit
    results = []
    for film in TEST:
        print(f'Scoring film {film} after validation selection', flush=True)
        query = read(src / f'final/movie{film}.npz', [film], issued=True)
        for offset in (0, 100000, 200000):
            draws, mean = banks(models, norm, query, seed + offset)
            issued = {}
            for family, bank in draws.items():
                risk, choice = chosen[family]
                issued[family] = candidates(query, bank, controls, risk)[choice]
            name = f'seed{seed}_movie{film}_mc{offset}.npz'
            np.savez_compressed(out / name, example_id=query['example_id'], proposal=query['proposal_px'],
                                mixture_mean=mean, **draws, **{k + '_selected': v for k, v in issued.items()})
            # Open the diagnostic endpoint and historical forecasts only after saving predictions.
            with np.load(REPO / 'study/modules/historical/input' / name, allow_pickle=False) as original:
                np.testing.assert_array_equal(query['example_id'], original['example_id'])
                target = original['target'].astype(float)
            truth = dict(target_px=target, movie=query['movie'])
            for family, bank in draws.items():
                row = dict(seed=seed, film=film, offset=offset, family=family, rule=chosen[family][1],
                           proposal=rmse(query['proposal_px'], truth), selected=rmse(issued[family], truth),
                           closest=rmse(nearest(bank, target), truth), energy=fair_energy(bank.astype(float), target))
                results.append(row)
    write(out / 'scores.json', results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    fit = fit_nested(args.inputs, args.out, args.seed)
    evaluate(args.inputs, args.out, args.seed, fit)


if __name__ == '__main__':
    main()
