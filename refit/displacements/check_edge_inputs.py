"""Compare rebuilt graphs to fingerprints of the original numerical inputs."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from edge_inputs import TRAIN, GraphTensors, prepare


def fingerprint(payload):
    """Hash named arrays in canonical row-major order, independent of file layout."""
    h = hashlib.sha256()

    def add(key, array):
        x = np.asarray(array)
        if not np.isfinite(x).all():
            raise ValueError(f'Nonfinite values for {key}')
        h.update(json.dumps([key, x.shape, x.dtype.str], separators=(',', ':')).encode())
        h.update(np.ascontiguousarray(x))

    add('denominator', payload['denominator'])
    add('source_edge_speed_scale', payload['source_edge_speed_scale'])
    for name, a in sorted(vars(payload['norm']).items()):
        add(name, a)
    counts = {}
    for split in ('train', 'val', 'test'):
        graph = payload['graphs'][split]
        for field in sorted(GraphTensors.__annotations__):
            add(f'{split}.{field}', getattr(graph, field))
        src, dst = np.asarray(graph.src), np.asarray(graph.dst)
        if (graph.seq_id[src] != graph.seq_id[dst]).any() or (graph.frame[src] != graph.frame[dst]).any():
            raise ValueError('Edge crosses a frame or recording boundary')
        counts[split] = dict(nodes=len(graph.frame), edges=len(src),
                             self_edges=int((src == dst).sum()),
                             eligible=int(graph.target_valid.sum()))
    return dict(sha256=h.hexdigest(), counts=counts)


def check(archive, all_folds=False, strict=False):
    reference = json.loads(Path(__file__).with_name('edge_inputs_reference.json').read_text())
    sizes = [5, 4, 3] if all_folds else [5]
    for size in sizes:
        for movies in itertools.combinations(TRAIN, size):
            label = ','.join(movies)
            expected = reference[label]
            actual = fingerprint(prepare(movies, archive))
            if actual['counts'] != expected['counts']:
                raise ValueError(f'Unexpected graph counts for training films {label}')
            match = actual['sha256'] == expected['sha256']
            print(json.dumps(dict(training=label, exact=match, **actual)))
            if strict and not match:
                raise ValueError(f'Input fingerprint differs for {label}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--all-folds', action='store_true', help='Include all 15 leave-out folds.')
    parser.add_argument('--strict', action='store_true', help='Require bitwise equality on the reference platform.')
    args = parser.parse_args()
    check(args.archive, args.all_folds, args.strict)
