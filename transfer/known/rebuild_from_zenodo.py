"""Download version 1 source files, then optionally reconstruct and score the registered native fields."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen
from fetch_components import download

ROOT = Path(__file__).resolve().parent

def checked_small_file(manifest, name):
    entry = next(item for item in manifest['files'] if item['key'] == name)
    target = ROOT / name
    if not target.exists():
        with urlopen(entry['links']['self'], timeout=45) as response:
            data = response.read()
        assert len(data) == entry['size'] and 'md5:'+hashlib.md5(data).hexdigest() == entry['checksum']
        target.write_bytes(data)
    assert 'md5:'+hashlib.md5(target.read_bytes()).hexdigest() == entry['checksum']

def run(filename,*args):
    subprocess.run([sys.executable, str(ROOT/filename), *args],check=True,cwd=ROOT)

def main(full,score_results,workers,out):
    os.chdir(ROOT)
    manifest = json.loads((ROOT/'heinrich_metadata.json').read_text())
    assert manifest['id'] == 3858845
    for name in ['t0SummaryStats.mat','ContinuityEqn_FVM.m']:
        checked_small_file(manifest,name)
    if full:download('PIVunsmoothed.mat')
    else:download('PIVunsmoothed.mat',[(0,492570),(233502869,233503146),(1675899405,2171575265)])
    download('Kymographs.mat')
    for name in ['small_Phase.tif','Large_phase.tif']:download(name,[(0,8388608*6)])
    for name in ['small_mask.tif','large_mask.tif']:download(name,[(0,8388608)])
    run('verify_roster.py')
    run('unpack.py')
    run('measure_units.py')
    run('convert_and_score.py','convert')
    if score_results:
        subprocess.run([sys.executable, str(ROOT.parent/'replay.py'), 'heinrich',
                        '--out', str(out), '--jobs', str(workers)], check=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full-archive',action='store_true',help='Download and verify the entire 2.65 GB archive.')
    parser.add_argument('--score',action='store_true',help='Score the reconstructed fields and verify the reference tables.')
    parser.add_argument('--out', type=Path, default=ROOT.parent/'reproduced_heinrich',
                        help='New output directory for --score (default: transfer/reproduced_heinrich).')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    main(args.full_archive,args.score,args.workers,args.out.resolve())
