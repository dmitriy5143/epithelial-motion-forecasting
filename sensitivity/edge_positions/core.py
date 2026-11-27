"""Paired loss sensitivities and reciprocal nearest-neighbor definition."""
import numpy as np
from scipy.spatial import cKDTree

def distances_squared(pred, target):
    return np.square(pred - target).sum(axis=1)


def calculate_bound(groups, start, end, target, method, base, gap):
    n = len(target)
    difference = method - base
    gradient = np.zeros((len(groups), 2))
    np.add.at(gradient, end, difference)
    np.add.at(gradient, start, -difference)
    norms = np.linalg.norm(gradient, axis=1)
    lipschitz = 2 * norms.sum() / n
    radius = abs(gap) / lipschitz
    vector = np.divide(gradient, norms[:, None], out=np.zeros_like(gradient), where=norms[:, None] > 0)
    perturbation = np.sign(gap) * radius * vector
    offset = perturbation[end] - perturbation[start]
    results = []
    for size in (.99, 1., 1.01):
        changed = target + size * offset
        scores = (distances_squared(method, changed).mean(), distances_squared(base, changed).mean())
        results.append(scores[0] - scores[1])
    np.testing.assert_allclose(results, gap * (1 - np.array([.99, 1, 1.01])), atol=3e-10)
    return dict(position_count=len(groups), max_mse_gap_change_per_px=lipschitz,
                tie_radius_px=radius, gap_at_tie_px2=results[1], gap_at_99pct_px2=results[0],
                gap_at_101pct_px2=results[2])


def pair_options(track, time, xy, end_rows):
    # index corresponds to a single time point for one cell in the published tracks
    index_of_pair = np.full(len(track), -1, dtype=int)
    offsets = np.zeros_like(xy)
    support = set(map(int, end_rows))
    pair_count = 0
    for frame in np.unique(time[end_rows]):
        ids = np.flatnonzero(time == frame)
        if len(ids) < 3:
            continue
        distance, neighbor = cKDTree(xy[ids]).query(xy[ids], k=3)
        candidate = neighbor[:, 1]
        unique = (distance[:, 1] > 1e-10) & ((distance[:, 2] - distance[:, 1]) > 1e-10)
        for j in np.flatnonzero(unique & unique[candidate] & (candidate[candidate] == np.arange(len(ids)))):
            a, b = ids[j], ids[candidate[j]]
            if a >= b or (a not in support and b not in support):
                continue
            index_of_pair[[a,b]] = pair_count
            offsets[a] = xy[b] - xy[a]
            offsets[b] = -offsets[a]
            pair_count += 1
    return index_of_pair[end_rows], offsets[end_rows], pair_count


def identity_stress(pair, offset, count, start_rows, target, prediction, base, gap):
    admitted = pair >= 0
    n = len(target)
    d = np.zeros(count)
    np.add.at(d, pair[admitted], (-2 * (prediction - base) * offset).sum(axis=1)[admitted] / n)
    reduction = -np.sign(gap) * d
    candidates = np.flatnonzero(reduction > 0)
    order = candidates[np.argsort(-reduction[candidates], kind='stable')]
    accumulated = reduction[order].cumsum()
    k = np.searchsorted(accumulated, abs(gap), side='left') + 1
    result = dict(eligible_pairs=count, unique_origins=len(np.unique(start_rows)),
                  eligible_unique_origins=len(np.unique(start_rows[admitted])),
                  n_sufficient_adverse_pairs=None, affected_unique_origins=None, last_gap_px2=None,
                  previous_gap_px2=None, gap_random_1pct_px2=gap + .01 * d.sum(),
                  gap_random_5pct_px2=gap + .05 * d.sum())
    if k <= len(order):
        result['n_sufficient_adverse_pairs'] = int(k)
        for length in (k-1,k):
            mask = np.isin(pair,order[:length])
            perturbed = target.copy()
            perturbed[mask] += offset[mask]
            new_gap = (distances_squared(prediction,perturbed) - distances_squared(base,perturbed)).mean()
            expected = gap + d[order[:length]].sum()
            np.testing.assert_allclose(new_gap, expected, rtol=0, atol=3e-10)
            if length == k:
                assert gap * new_gap <= 0
                result['affected_unique_origins'] = len(np.unique(start_rows[mask]))
                result['last_gap_px2'] = new_gap
            else:
                assert gap * new_gap > 0
                result['previous_gap_px2'] = new_gap
    else:
        assert len(accumulated) == 0 or accumulated[-1] < abs(gap)
    return result


