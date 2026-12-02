"""Rebuild the Tlili phase and nuclear observation tables from the two public movies."""
import argparse
import csv
import gzip
import hashlib
import json
from itertools import zip_longest
from pathlib import Path
import shutil
import tempfile
import subprocess
import sys
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ARCHIVE = 'https://zenodo.org/api/records/4991621/files'
MOVIES = {
    'movie1.avi': '9f5564eb9e6b1965acbe34ce2f98c571a8b7102f7cf3d689fea6d505a544222a',
    'movie2.avi': '60f831cbc5605f9599809e6ee4fc54b709dc9ba071afae43f166892aaaa63ce3',
}
TABLES = ['phase_tracks.csv.gz', 'phase_texture.csv.gz', 'nuclear_tracks.csv.gz']


def acquire(name, movie_dir, destination):
    path = (movie_dir or destination) / name
    if movie_dir is None:
        with urlopen(f'{ARCHIVE}/{name}/content', timeout=120) as response, path.open('wb') as stream:
            shutil.copyfileobj(response, stream)
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != MOVIES[name]:
        raise ValueError(f'{name}: SHA-256 {actual} differs from the deposited movie')
    return path


def compare(actual, reference):
    """Ignore gzip file metadata, line endings and equivalent float formatting."""
    with gzip.open(actual, 'rt', newline='') as one, gzip.open(reference, 'rt', newline='') as two:
        a, b = csv.reader(one), csv.reader(two)
        columns = next(a)
        if columns != next(b):
            raise ValueError(f'{actual.name}: column names differ')
        count = 0
        for count, (left, right) in enumerate(zip_longest(a, b), 1):
            if left == right:
                continue
            if left is None or right is None or len(left) != len(columns) or len(right) != len(columns):
                raise ValueError(f'{actual.name}: different number of rows or columns at row {count}')
            for column, value, expected in zip(columns, left, right):
                if value != expected and float(value) != float(expected):
                    raise ValueError(f'{actual.name}: row {count}, {column}: rebuilt {value}, reference {expected}')
    return count


def reproduce(destination, movie_dir, reference_dir):
    paths = [acquire(name, movie_dir, destination) for name in MOVIES]
    for program, path in zip(('phase.py', 'nuclear.py'), paths):
        subprocess.run([sys.executable, str(HERE / program), str(path), str(destination)], check=True)
    counts = {name: compare(destination / name, reference_dir / name) for name in TABLES}
    result = {'source_sha256': MOVIES, 'rows_agree_exactly': counts}
    (destination / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--movies', type=Path, help='Use previously downloaded movie1.avi and movie2.avi')
    parser.add_argument('--reference', type=Path, default=HERE.parent / 'tlili' / 'inputs', help='Directory with the three published reference tables')
    parser.add_argument('--output', type=Path, help='New directory for the rebuilt tables and verification report (default: temporary directory)')
    args = parser.parse_args()
    if args.output is None:
        with tempfile.TemporaryDirectory() as temporary:
            reproduce(Path(temporary), args.movies, args.reference)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        reproduce(args.output, args.movies, args.reference)
