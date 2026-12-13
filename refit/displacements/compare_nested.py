"""Measure replay differences for every issued vector, selection and endpoint score."""

import argparse
import json
from pathlib import Path

import numpy as np

from nested import REPO, SEEDS, TEST, write
from reproduce import fair_energy
from scorers import nearest, rmse


def difference(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Invalid prediction array.')
    return float(np.max(np.abs(a.astype(float) - b)))


def scores(bank, selected, target, truth):
    if not np.all(np.any(np.all(bank == selected[:, None], axis=2), axis=1)):
        raise ValueError('A selected prediction is outside its candidate bank.')
    return dict(selected=rmse(selected, truth), closest=rmse(nearest(bank, target), truth),
                energy=fair_energy(bank.astype(float), target))


def compare(run, seed):
    status = json.loads((run / 'validation.json').read_text())
    observed = json.loads((run / 'scores.json').read_text())
    if len(observed) != 18:
        raise ValueError('Expected 18 separate scores for this seed.')
    rows = []
    for film in TEST:
        for offset in (0, 100000, 200000):
            name = f'seed{seed}_movie{film}_mc{offset}.npz'
            with (np.load(run / name, allow_pickle=False) as fit,
                  np.load(REPO / 'study/modules/historical/input' / name, allow_pickle=False) as archived,
                  np.load(REPO / 'ensembles/input' / name, allow_pickle=False) as diffusion,
                  np.load(REPO / 'ensembles/mixture/vectors' / name, allow_pickle=False) as mixture,
                  np.load(REPO / 'ensembles/mixture' / name, allow_pickle=False) as original):
                np.testing.assert_array_equal(fit['example_id'], archived['example_id'])
                np.testing.assert_array_equal(diffusion['example_id'], archived['example_id'])
                target = archived['target'].astype(float)
                truth = dict(movie=np.full(len(target), film), target_px=target)
                for family, old, selected in [('diffusion', diffusion, archived['validation_selected_selector']),
                                              ('mixture', mixture, original['selected'])]:
                    new_bank, new_selected = fit[family], fit[family + '_selected']
                    old_bank = old['candidates']
                    delta = dict(proposal=difference(fit['proposal'], archived['proposal']),
                                 candidates=difference(new_bank, old_bank),
                                 selection=difference(new_selected, selected))
                    if family == 'mixture':
                        delta['mean'] = difference(fit['mixture_mean'], mixture['conditional_mean'])
                    new_scores = scores(new_bank, new_selected, target, truth)
                    old_scores = scores(old_bank, selected, target, truth)
                    new_scores['proposal'] = rmse(fit['proposal'], truth)
                    old_scores['proposal'] = rmse(archived['proposal'], truth)
                    row, = [v for v in observed if (v['seed'], v['film'], v['offset'], v['family']) ==
                            (seed, film, offset, family)]
                    if row['rule'] != status[family]['winner']:
                        raise ValueError('Reported selection differs from the validation winner.')
                    for k in new_scores:
                        np.testing.assert_allclose(new_scores[k], row[k], atol=1e-10, rtol=0.)
                    rows.append(dict(film=film, offset=offset, family=family, rule=row['rule'],
                                     max_abs_px=delta, scores=new_scores, archived_scores=old_scores))
    summary = {}
    for family in ('diffusion', 'mixture'):
        group = [r for r in rows if r['family'] == family]
        maxima = {k: max(r['max_abs_px'][k] for r in group) for k in group[0]['max_abs_px']}
        metrics = {k: float(np.mean([r['scores'][k] for r in group])) for k in group[0]['scores']}
        score_delta = max(abs(r['scores'][k] - r['archived_scores'][k]) for r in group for k in metrics)
        summary[family] = dict(rule=status[family]['winner'], maximum_vector_differences_px=maxima,
                               maximum_score_difference_px=score_delta, mean_over_films_and_draws=metrics)
    return dict(seed=seed, rows=rows, summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True, choices=SEEDS)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--atol', type=float, default=0.,
                        help='Maximum allowed absolute difference in pixels. Defaults to exact agreement.')
    args = parser.parse_args()
    if args.out.exists() or not np.isfinite(args.atol) or args.atol < 0:
        parser.error('Choose an unused output path and a finite nonnegative tolerance.')
    report = compare(args.run, args.seed)
    write(args.out, report)
    print(json.dumps(report['summary'], indent=2))
    for result in report['summary'].values():
        if max(result['maximum_vector_differences_px'].values()) > args.atol:
            raise SystemExit('Recomputed vectors differ from those issued. See the report.')


if __name__ == '__main__':
    main()
