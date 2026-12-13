"""Fit the numerical generator and selection stages with caller-supplied inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from heads import (CANDIDATES, Scaling, fit_diffusion, fit_mixture, sample_diffusion,
                   sample_mixture)
from scorers import (SelectorScaling, fit_point, fit_ridge, fit_risk, nearest, point_neural,
                     point_ridge, rmse, select_risk)


def load_packet(path, *, target=True, candidates=False):
    with np.load(path, allow_pickle=False) as archive:
        keys = ['features', 'proposal_px', 'movie', 'example_id']
        if target:
            keys.append('target_px')
        if candidates:
            keys.append('candidates')
        data = {key: archive[key] for key in keys}
    films, origins = data['movie'], data['example_id']
    if films.dtype.kind not in 'US' or origins.dtype.kind not in 'US':
        raise ValueError(f'{path.name}: use string movie labels and origin IDs.')
    if films.ndim != 1 or origins.shape != films.shape or len(np.unique(origins)) != len(films) or not len(films):
        raise ValueError(f'{path.name}: malformed or duplicate origin IDs.')
    n = len(films)
    if data['features'].ndim != 2 or data['features'].shape[0] != n or not data['features'].shape[1]:
        raise ValueError(f'{path.name}: expected a nonempty feature matrix with {n} rows.')
    for key in ('proposal_px', 'target_px'):
        if key in data and data[key].shape != (n, 2):
            raise ValueError(f'{path.name}: {key} must have shape (n, 2).')
    if candidates and data['candidates'].shape != (n, CANDIDATES, 2):
        raise ValueError(f'{path.name}: candidates must have shape (n, 64, 2).')
    for key in ('features', 'proposal_px', 'target_px', 'candidates'):
        if key in data:
            data[key] = data[key].astype(np.float32)
            if not np.isfinite(data[key]).all():
                raise ValueError(f'{path.name}: nonfinite {key}.')
    return data


def fit_generator(args, train, val, test):
    residuals = train['target_px'] - train['proposal_px']
    norm = Scaling.fit(train['features'], residuals)
    params = dict(seed=args.seed, epochs=args.epochs, historical=True)
    if args.model == 'diffusion':
        model, trace = fit_diffusion(train, val, norm, **params)
        if test is not None:
            bank = sample_diffusion(model, norm, test, seed=args.draw_seed, steps=args.diffusion_steps,
                                    scale=args.diffusion_scale)
            if not np.isfinite(bank).all():
                raise ValueError('Nonfinite issued diffusion displacements.')
            np.savez_compressed(args.out / 'issued.npz', example_id=test['example_id'], candidates=bank)
    else:
        model, trace = fit_mixture(train, val, norm, **params, weight_decay=args.mixture_weight_decay,
                                   components=args.components)
        if test is not None:
            bank, mean = sample_mixture(model, norm, test, seed=args.draw_seed, historical=True)
            if not np.isfinite(bank).all() or not np.isfinite(mean).all():
                raise ValueError('Nonfinite issued mixture displacements.')
            np.savez_compressed(args.out / 'issued.npz', example_id=test['example_id'], candidates=bank,
                                conditional_mean=mean)
    torch.save(model.state_dict(), args.out / 'state_dict.pt')
    np.savez_compressed(args.out / 'scaling.npz', **vars(norm))
    return trace


def fit_selectors(args, train, val, test):
    norm = SelectorScaling.fit(train)
    validation_banks = [val['candidates']]
    for path in args.validation_bank:
        context = load_packet(path, candidates=True)
        for key in ('movie', 'example_id', 'features', 'proposal_px', 'target_px'):
            np.testing.assert_array_equal(context[key], val[key])
        validation_banks.append(context['candidates'])
    ridge = []
    for penalty in (.1, 1., 10., 100.):
        coefficients = fit_ridge(train, norm, penalty)
        point = point_ridge(val, norm, coefficients)
        score = float(np.mean([rmse(nearest(bank, point), val) for bank in validation_banks]))
        ridge.append((score, penalty, coefficients))
    _, penalty, coefficients = min(ridge, key=lambda fit: fit[:2])
    fits = []
    for wd in (.0001, .01):
        model, trace = fit_point(train, val, norm, validation_banks, seed=args.seed, weight_decay=wd, epochs=args.epochs)
        fits.append((trace['validation_score'], wd, model, trace))
    _, wd, point_model, point_trace = min(fits, key=lambda fit: fit[:2])
    risk, risk_trace = fit_risk(train, val, norm, train['candidates'], val['candidates'],
                               seed=args.seed, epochs=args.epochs)

    def available(packet):
        bank = packet['candidates']
        return {'ridge': nearest(bank, point_ridge(packet, norm, coefficients)),
                'point_mlp': nearest(bank, point_neural(packet, norm, point_model)),
                'risk_mlp': select_risk(packet, norm, bank, risk)}

    scores = {name: rmse(points, val) for name, points in available(val).items()}
    winner = min(scores, key=lambda name: (scores[name], name))
    if test is not None:
        selected = available(test)[winner]
        if not np.isfinite(selected).all():
            raise ValueError('Nonfinite selected displacements.')
        np.savez_compressed(args.out / 'issued.npz', example_id=test['example_id'], selected=selected)
    torch.save(dict(point=point_model.state_dict(), risk=risk.state_dict()), args.out / 'state_dict.pt')
    np.savez_compressed(args.out / 'scaling.npz', ridge_coefficients=coefficients, **vars(norm))
    return dict(validation_rmse_px=scores, selected_family=winner, ridge_penalty=penalty,
                point_weight_decay=wd, point=point_trace, risk=risk_trace)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=('diffusion', 'mixture', 'selectors'))
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--validation', type=Path, required=True)
    p.add_argument('--validation-bank', action='append', type=Path, default=[],
                   help='An extra aligned validation ensemble for selecting the shared point models.')
    p.add_argument('--issued', type=Path, help='Optional packet of test origins without a target field.')
    p.add_argument('--out', type=Path, required=True, help='An unused output directory.')
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--draw-seed', type=int, default=7)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--epochs', type=int)
    p.add_argument('--components', type=int, choices=(1, 5), default=5)
    p.add_argument('--mixture-weight-decay', type=float, choices=(.0001, .01), default=.01)
    p.add_argument('--diffusion-steps', type=int, choices=(16, 32), default=16)
    p.add_argument('--diffusion-scale', type=float, choices=(1.1, 1.25), default=1.1)
    args = p.parse_args()
    selecting = args.model == 'selectors'
    if args.validation_bank and not selecting:
        p.error('--validation-bank is only used for selecting shared point models.')
    args.epochs = (120 if selecting else 112) if args.epochs is None else args.epochs
    if args.threads < 1 or args.epochs < 1:
        p.error('Choose positive CPU threads and epochs.')
    train = load_packet(args.train, candidates=selecting)
    val = load_packet(args.validation, candidates=selecting)
    test = load_packet(args.issued, target=False, candidates=selecting) if args.issued else None
    packets = [train, val] + ([test] if test is not None else [])
    groups = set()
    for packet in packets:
        films = set(packet['movie'])
        if films & groups or packet['features'].shape[1] != train['features'].shape[1]:
            raise ValueError('The split films must be mutually disjoint and the feature order and width must match.')
        groups.update(films)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    run = fit_selectors if selecting else fit_generator
    report = dict(model=args.model, seed=args.seed, train_rows=len(train['movie']), validation_rows=len(val['movie']),
                  fit=run(args, train, val, test))
    (args.out / 'fit.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
