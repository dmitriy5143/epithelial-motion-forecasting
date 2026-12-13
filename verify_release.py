"""Run offline publication checks in new directories using the indicated environments."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent


def sha(path):
    with path.open('rb') as binary:
        return hashlib.file_digest(binary, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--study-python', type=Path, help='Add field, ensemble, Tlili and control checks.')
    parser.add_argument('--fit-python', type=Path, help='Add the time-ordering test for the cell model.')
    parser.add_argument('--tracks', type=Path, help='Original MDCK_Edge_XMLs.zip. Requires --fit-python.')
    parser.add_argument('--exact', action='store_true', help='Require reference TIFFs and graph fingerprints.')
    args = parser.parse_args()
    if args.tracks and not args.fit_python:
        parser.error('--tracks requires --fit-python.')
    if args.out.exists():
        parser.error('Choose an unused output directory.')
    out = args.out.resolve()
    out.mkdir(parents=True)
    env = dict(os.environ, MPLCONFIGDIR=str(out / 'fonts'), OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
    env.pop('PYTHONOPTIMIZE', None)
    logs = {}
    report = out / 'verification.json'

    def check(label, interpreter, script, *options):
        print(f'Checking {label}', flush=True)
        log = out / f'{label}.log'
        start = time.monotonic()
        # Keep a virtual environment's interpreter symlink intact.
        with log.open('w') as stream:
            result = subprocess.run([Path(interpreter).absolute(), '-B', script, *options],
                                    cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        logs[label] = dict(file=log.name, returncode=result.returncode, seconds=round(time.monotonic() - start, 2))
        report.write_text(json.dumps(dict(completed=False, checks=logs), indent=2) + '\n')
        if result.returncode:
            raise SystemExit(f'Check failed. Inspect {log}.')

    pub = sys.executable
    check('figures', pub, 'publication/build_figures.py', out / 'figures', *(['--exact'] if args.exact else []))
    hashes = {f.name: sha(f) for f in (out / 'figures').glob('Fig*.tif')}
    if set(hashes) != {f'Fig{i}.tif' for i in range(1, 7)}:
        raise SystemExit('Expected six manuscript figures.')
    summary = dict(tiffs_matching_reference=sum(v == sha(ROOT / 'publication/figures' / k)
                                                for k, v in hashes.items()))
    if args.study_python:
        study = args.study_python
        check('study', study, 'study/reproduce.py', '--verify-only')
        check('transfer', study, 'transfer/verify_protocols.py')
        check('paired', study, 'tlili/reproduce.py', '--out', out / 'tlili')
        rebuilt = out / 'S1_Data.zip'
        check('archive', study, 'publication/support_data/update_tlili.py', '--tables', out / 'tlili', '--out', rebuilt)
        check('tables', pub, 'publication/verify_data.py', rebuilt)
        reference = ROOT / 'publication/S1_Data.zip'
        with ZipFile(reference) as a, ZipFile(rebuilt) as b:
            summary['s1_members_identical'] = (sorted(a.namelist()) == sorted(b.namelist())
                                               and all(a.read(k) == b.read(k) for k in a.namelist()))
        summary['s1_zip_identical'] = sha(reference) == sha(rebuilt)
        if args.exact and not summary['s1_members_identical']:
            raise SystemExit('At least one S1 file differs from the reference.')
        check('ensembles', study, 'ensembles/verify.py', '--out', out / 'ensemble-check.json', '--workers', '2')
        check('controls', study, 'controls/reproduce.py', '--out', out / 'controls', '--regenerate-trend')
    if args.fit_python:
        check('prefix', args.fit_python, 'refit/displacements/check_prefix.py')
        if args.tracks:
            tracks = args.tracks.resolve()
            check('issue', args.fit_python, 'refit/displacements/check_issue.py', '--archive', tracks)
            check('graphs', args.fit_python, 'refit/displacements/check_edge_inputs.py', tracks,
                  '--all-folds', *(['--strict'] if args.exact else []))
            data = [json.loads(row) for row in (out / 'graphs.log').read_text().splitlines() if row.startswith('{')]
            if len(data) != 16:
                raise SystemExit('Expected 16 sets of graph inputs.')
            summary['graph_fingerprints_matching_reference'] = sum(row['exact'] for row in data)
    report.write_text(json.dumps(dict(completed=True, checks=logs, **summary), indent=2) + '\n')
    print(f'Completed {len(logs)} checks. See {report}.')


if __name__ == '__main__':
    main()
