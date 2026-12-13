"""Verify the frozen intermediate inputs or compare a new fit with them."""

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE / 'reference/packets.json').read_text())
URL = 'https://github.com/dmitriy5143/epithelial-motion-forecasting/releases/download/v0.5.0/'
MOVIES = ('04', '05', '06', '08', '09')
FILES = {f'{folder}/{kind}.npz' for folder in ('final', *('exclude' + m for m in MOVIES))
         for kind in ('train', 'validation')}
FILES.update(f'exclude{m}/outer.npz' for m in MOVIES)
FILES.update(f'final/movie{m}.npz' for m in ('03', '10', '11'))


def extract(path, seed, directory):
    meta = SOURCES[str(seed)]
    with path.open('rb') as binary:
        if path.stat().st_size != meta['bytes'] or hashlib.file_digest(binary, 'sha256').hexdigest() != meta['sha256']:
            raise ValueError(f'Unexpected file size or SHA-256 for seed {seed}.')
    with ZipFile(path) as archive:
        if set(archive.namelist()) != FILES | {'NOTICE.txt'} or len(archive.namelist()) != len(FILES) + 1:
            raise ValueError('Unexpected packet inventory.')
        directory.mkdir(parents=True, exist_ok=False)
        for name in sorted(FILES):
            dest = directory / name
            dest.parent.mkdir(exist_ok=True)
            with archive.open(name) as source, dest.open('xb') as target:
                shutil.copyfileobj(source, target)


def compare(reference, rebuilt):
    report = {}
    for name in sorted(FILES):
        with np.load(reference / name, allow_pickle=False) as expected, np.load(rebuilt / name, allow_pickle=False) as got:
            if set(got.files) != set(expected.files):
                raise ValueError(f'Unexpected array names in {name}.')
            for k in ('example_id', 'movie'):
                np.testing.assert_array_equal(got[k], expected[k], err_msg=name)
            delta = {}
            for k in sorted(set(expected.files) - {'example_id', 'movie'}):
                a, b = got[k], expected[k]
                if a.shape != b.shape or not np.isfinite(a).all():
                    raise ValueError(f'Invalid {name} field {k}.')
                delta[k] = float(np.max(np.abs(a.astype(float) - b)))
            report[name] = delta
    return dict(packets=len(report), order_matches=True, max_absolute_differences=report,
                largest_difference=max(x for row in report.values() for x in row.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--fetch', action='store_true')
    source.add_argument('--zip', type=Path)
    source.add_argument('--reference', type=Path, help='Previously extracted directory for comparison only.')
    parser.add_argument('--seed', choices=(7, 42, 123), type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--compare', type=Path, help='Directory produced by baseline.py.')
    parser.add_argument('--exact', action='store_true')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose an unused output directory.')
    if (args.reference or args.exact) and not args.compare:
        parser.error('--reference and --exact require --compare.')
    args.out.mkdir(parents=True)
    ref = args.reference
    if not ref:
        name = SOURCES[str(args.seed)]['file']
        path = args.zip or args.out / name
        if args.fetch:
            with urllib.request.urlopen(URL + name, timeout=180) as stream, path.open('xb') as f:
                shutil.copyfileobj(stream, f)
        ref = args.out / 'inputs'
        extract(path, args.seed, ref)
        print(f'Checked SHA-256 and extracted {len(FILES)} packets to {ref}')
    if args.compare:
        result = compare(ref, args.compare)
        (args.out / 'comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        print(f"Checked ordered origins in {result['packets']} packets. Maximum difference {result['largest_difference']}.")
        if args.exact and result['largest_difference'] != 0:
            raise SystemExit('Numeric arrays differ from the frozen inputs.')


if __name__ == '__main__':
    main()
