"""Test whether changing a held film's future alters earlier graph inputs.

This synthetic check starts with a fixed tracking cohort. It covers feature
construction, normalization and edges. It does not evaluate upstream tracking,
the fitted predictor or downstream candidate selection. No archive is needed.
"""
import numpy as np

from edge_inputs import _combine, _edges, _film, _normalize, _tensors


def tracks(rng):
    cells, frames = 40, 21
    start = rng.uniform(10., 290., size=(cells, 1, 2))
    steps = rng.uniform(-2., 2., size=(cells, frames, 2))
    xy = start + steps.cumsum(axis=1)
    rows = np.column_stack((np.repeat(np.arange(1, cells + 1), frames),
                            np.tile(np.arange(frames), cells), xy.reshape(-1, 2)))
    # An observation gap also exercises visible cells with incomplete histories.
    return rows[~((rows[:, 0] == 3) & (rows[:, 1] == 5))]


def main():
    rng = np.random.default_rng(42)
    train = [_film(tracks(rng), i) for i in range(3)]
    extent = np.max([part['extent'] for part in train], axis=0)
    data = _combine(train, extent)
    speed_unit = max(float(data.speed.std()), float(np.median(data.speed)), 1e-3)
    _edges(data, speed_unit)
    norm = _normalize(data)

    cutoff = 10

    def prefix(rows):
        held = _combine([_film(rows, 3)], extent)
        _edges(held, speed_unit)
        graph = _tensors(held, norm)
        nodes = graph.frame <= cutoff
        links = nodes[graph.dst.numpy()]
        if not links.any() or not (nodes & ~graph.history_valid.numpy()).any():
            raise AssertionError('The fixture must exercise edges and incomplete histories')
        np.testing.assert_array_equal(links, nodes[graph.src.numpy()])
        edge_fields = {'src', 'dst', 'radial', 'rel_velocity', 'shear', 'closing',
                       'edge_features', 'c_correct', 'force_correct'}
        return {key: np.asarray(value)[links if key in edge_fields else nodes]
                for key, value in vars(graph).items()}

    rows = tracks(rng)
    future = rows[:, 1] > cutoff
    modified = rows.copy()
    modified[future, 2:] += rng.uniform(1., 10., size=(future.sum(), 2))
    original = prefix(rows)
    changed = prefix(modified)
    shortened = prefix(rows[~future])

    # The interventions must change the outcome or its availability.
    valid = original['target_valid']
    if not valid.any() or shortened['target_valid'].any():
        raise AssertionError('Truncation did not remove eligible outcomes')
    np.testing.assert_array_equal(valid, changed['target_valid'])
    if np.array_equal(original['y_px'][valid], changed['y_px'][valid]):
        raise AssertionError('Replacing future positions did not change outcomes')

    inputs = sorted(set(original) - {'target_valid', 'y_px', 'y_norm'})
    for field in inputs:
        for comparison in (changed, shortened):
            np.testing.assert_array_equal(original[field], comparison[field], err_msg=field)
    print(f'PASS. All {len(inputs)} graph input fields through frame {cutoff} '
          'were unchanged after replacing or removing future positions. '
          'Outcomes or their availability changed as expected.')


if __name__ == '__main__':
    main()
