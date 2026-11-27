"""Audit issued support, report candidate future overlap, and prove issue-time invariance in a missing-outcome test."""
import csv
import hashlib
import json
from pathlib import Path
import argparse
import tempfile
import numpy as np

import score
from frozen import zvec

def load_rows(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))

def params():
    inputs=Path(__file__).resolve().parent/'inputs'
    sc=json.loads((inputs/'scalar.json').read_text())
    ctr=json.loads((inputs/'controls.json').read_text())
    with np.load(inputs/'donors.npz') as z:pools=[zvec(z[f'bin{i}']) for i in range(3)]
    return sc,ctr,pools

def canary():
    generator=np.random.default_rng(991)
    v=generator.normal(0,.05,(6,15,15,2))
    mask=np.ones((7,15,15),bool)
    kw=dict(issue_mask=mask,times_min=np.arange(7)*10.,x_px=np.arange(15),y_px=np.arange(15),pixel_xy_um=np.array([1.,1.]))
    m={k:'canary' for k in score.COLUMNS}
    got=[]
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)/'field.npz'
        m['path']=path
        original=score.draw_banks
        original_subset=score.subset
        original_pred=score.external_predictions
        current={}
        def roster_probe(eligible,name,frame):
            idx=original_subset(eligible,name,frame)
            current['idx']=idx
            current['node']=eligible[idx]
            return idx
        def prediction_probe(v,a,models,controls):
            forecasts=original_pred(v,a,models,controls)
            current['pred']=forecasts[0][current['idx']]
            return forecasts
        def wrapper(name,frame,bins,direction,shift,pools):
            banks=list(original(name,frame,bins,direction,shift,pools))
            if frame==3:
                digest=hashlib.sha256()
                for x in [current['node'],current['pred'],bins,direction,shift,*[y for b in banks for y in b]]:
                    digest.update(np.ascontiguousarray(x).tobytes())
                got.append(digest.hexdigest())
            return banks
        score.draw_banks=wrapper
        score.subset=roster_probe
        score.external_predictions=prediction_probe
        try:
            np.savez(path,velocity=v,**kw)
            _,_,_,active,_=score.score_record(m,*params())
            v[3:]=np.nan
            np.savez(path,velocity=v,**kw)
            _,_,_,redacted,_=score.score_record(m,*params())
        finally:
            score.draw_banks=original
            score.subset=original_subset
            score.external_predictions=original_pred
    assert active[0]['issued']==redacted[0]['issued']==128
    assert active[0]['observed']==128 and redacted[0]['observed']==0 and len(got)==2 and got[0]==got[1]
    return dict(with_future_finite=128,with_future_missing=0,issued_in_both=128,issued_node_keys_five_forecasts_and_banks_equal=True,
                issue_parameters_and_drawn_vectors_sha256=got[0])

def main(roster,scores,out):
    counts={(r['recording'],int(r['frame'])):r for r in load_rows(scores/'intervals.csv')}
    result=[]
    for r in load_rows(roster):
        name=r['recording']
        with np.load(roster.parent/r['path']) as z:
            vel=z['velocity'];masks=z['issue_mask'].reshape((len(vel)+1,-1));times=z['times_min']
        finite=np.isfinite(vel).all(axis=-1).reshape(len(vel),-1)
        missing=0
        candidates=0
        counts_all=0
        sha=hashlib.sha256()
        for j in range(3,len(vel)+1):
            pref=masks[j]&finite[j-1]&finite[j-2]
            eligible=np.flatnonzero(pref)
            idx=eligible[score.subset(eligible,name,j)]
            record=counts[name,j]
            assert len(eligible)==int(record['eligible']) and len(idx)==int(record['issued'])
            sha.update(np.array([j,len(idx)],dtype='<i8').tobytes())
            sha.update(idx.astype('<i8').tobytes())
            if j<len(vel):
                missing+=int((~finite[j,idx]).sum())
                candidates+=int((pref&~finite[j]).sum())
                counts_all+=len(eligible)
                assert int(finite[j,idx].sum())==int(record['observed'])
        described=r.get('mask_source','unspecified')
        if described=='past_finite':
            assert np.array_equal(masks[1:],finite)
        elif described=='constant_grid':
            assert masks.all()
        result.append(dict(recording=name,measurement=r['measurement'],declared_mask_source=described,
                           mask_all_true=bool(masks.all()),mask_equals_previous_finite_from_frame1=bool(np.array_equal(masks[1:],finite)),
                           mask_equals_next_finite_before_terminal=bool(np.array_equal(masks[:-1],finite)),observations_forward_missing=missing,
                           eligible_active_before_cap=counts_all,eligible_before_cap_missing_later=candidates,
                           elapsed_min=float(times[-1]-times[0]),issued_node_key_sha256=sha.hexdigest()))
    out.write_text(json.dumps(dict(canary=canary(),records=result,
                                 scope='Temporal causality of upstream PIV and mask source requires separate documentary/measurement evidence.'),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('roster',type=Path);p.add_argument('score_dir',type=Path);p.add_argument('receipt',type=Path)
    a=p.parse_args();main(a.roster.resolve(),a.score_dir,a.receipt)
