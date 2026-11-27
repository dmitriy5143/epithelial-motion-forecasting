"""Verify the input manifest, run all four analyses, and compare their numerical outputs."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
ANALYSES = ('edge_time', 'edge_positions', 'traction', 'dcis_reuse')
DEFAULT_PACKETS = ROOT.parent / 'study/modules/historical/input'

def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def compare_table(reference, actual):
    with reference.open(newline='') as f:
        expected = list(csv.reader(f))
    with actual.open(newline='') as f:
        observed = list(csv.reader(f))
    if len(expected) != len(observed) or expected[0] != observed[0]:
        raise ValueError(f'Unexpected table dimensions or columns in {reference.name}')
    for index, (a, b) in enumerate(zip(expected[1:], observed[1:]), 2):
        if len(a) != len(b):
            raise ValueError(f'Row width differs at {reference.name}:{index}')
        for field, left, right in zip(expected[0], a, b):
            if left == right:
                continue
            try:
                close = math.isclose(float(left), float(right), rel_tol=1e-10, abs_tol=1e-10)
            except ValueError:
                close = False
            if not close:
                raise ValueError(f'Values differ at {reference.name}:{index}, column {field}')

def main(out, packets):
    if not __debug__:
        raise RuntimeError('Run Python with assertions enabled.')
    manifest = json.loads((ROOT/'inputs.sha256.json').read_text())
    for folder, entries in ((ROOT, manifest['supplement']), (packets, manifest['issued_edge_packets'])):
        for name, digest in entries.items():
            path = folder/name
            if not path.is_file() or checksum(path) != digest:
                raise ValueError(f'Missing or changed research input: {path.name}')
    if out.exists():
        raise FileExistsError('Use a new output directory.')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)/'results'
        stage.mkdir()
        row_counts = {}
        for sub in ANALYSES:
            cmd = [sys.executable,'-B',str(ROOT/sub/'replay.py'),str(stage/sub)]
            if sub == 'edge_positions':
                cmd += ['--packets',str(packets)]
            subprocess.run(cmd,cwd=temp,check=True)
            for ref in sorted((ROOT/'reference'/sub).glob('*.csv')):
                compare_table(ref, stage/sub/ref.name)
                with ref.open(newline='') as f:
                    row_counts[f'{sub}/{ref.name}'] = sum(1 for _ in csv.reader(f))-1
        (stage/'verification.json').write_text(json.dumps({'matched_reference_rows':row_counts,'atol':1e-10,'rtol':1e-10},indent=2)+'\n')
        stage.rename(out)
    print(f'Verified {len(row_counts)} output tables; results written to {out}.')

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output',type=Path)
    cli.add_argument('--packets',type=Path,default=DEFAULT_PACKETS)
    args=cli.parse_args()
    main(args.output.resolve(),args.packets.resolve())
