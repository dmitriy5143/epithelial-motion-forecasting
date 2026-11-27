"""Aggregate five precomputed map alignments per scored frame into conditional recording-level comparisons."""
import argparse
import hashlib
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORLDS = ('zero','a1_d1','a1_d2','a2_d1','a2_d2')
MAPS = ('matched','rot90','rot180','rot270','time_half')
METRICS = ('matched','matched_minus_mean_rot','matched_minus_time_half')


def replay(out):
    s = json.loads((HERE/'inputs/checks.json').read_text())
    src = HERE/'inputs/frame_correlations.csv'
    if hashlib.sha256(src.read_bytes()).hexdigest() != s['frame_table_sha256']:
        raise ValueError('Frame-level input checksum mismatch')
    frame = pd.read_csv(src,float_precision='round_trip')
    assert len(frame)==1990 and set(frame.world)==set(WORLDS) and frame.recording.nunique()==22
    assert not frame.duplicated(['recording','world','frame']).any()
    assert (frame.nodes>=20).all() and (abs(frame[list(MAPS)])<=1).all().all()
    counts=frame.groupby('world').nodes.agg(['size','sum'])
    assert counts['size'].eq(398).all() and counts['sum'].eq(92003).all()
    for _,g in frame.groupby(['recording','frame']):
        assert len(g)==5 and g.nodes.nunique()==1
    table=frame.groupby(['recording','world'])[list(MAPS)].median()
    table['matched_minus_mean_rot']=table.matched-table[['rot90','rot180','rot270']].mean(axis=1)
    table['matched_minus_time_half']=table.matched-table.time_half
    for k in METRICS:
        table[k+'_minus_zero']=table[k]-table.xs('zero',level='world')[k]
    rows=[]
    # Same resampled recording identities in every paired contrast.
    take=np.random.default_rng(261126).integers(0,22,size=(20000,22))
    for world in WORLDS:
        estimates=table.xs(world,level='world').sort_index()
        for k in (*METRICS,*(k+'_minus_zero' for k in METRICS)):
            v=estimates[k].to_numpy()
            lo,hi=np.quantile(v[take].mean(axis=1),[.025,.975])
            rows.append(dict(world=world,metric=k,records=len(v),mean=v.mean(),positive=int(np.sum(v>0)),lower=lo,upper=hi))
    out.mkdir(parents=True,exist_ok=True)
    table.to_csv(out/'records.csv',float_format='%.15g')
    pd.DataFrame(rows).to_csv(out/'summary.csv',index=False,float_format='%.15g')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    replay(parser.parse_args().out)
