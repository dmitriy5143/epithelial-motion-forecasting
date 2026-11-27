"""Independent real-coordinate replay from the locked roster and fields; compare primary per-record outputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
MODELS=['persistence','scalar','three_bin','shrink','direct_ridge']
KEYS=['dir_oracle_rmse','null_oracle_rmse','corrected_dir_es','corrected_rand_es','scalar_dir_es','scalar_rand_es']
SEEDS=[194711,194717,194719]

def rows(path):
    with path.open(newline='') as stream:return list(csv.DictReader(stream))

def key(s):
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:4],'little')

def draw(n,rec,j):
    if n<=128:return np.arange(n)
    return np.sort(np.random.default_rng(np.random.SeedSequence([key(rec),j,261126])).choice(n,128,replace=False))

def real_predictions(v,a,model,c):
    speed=np.linalg.norm(v,axis=1)
    acceleration=np.linalg.norm(a,axis=1)
    base=v+model['weight']*(a*np.minimum(1.,model['clip']/np.maximum(acceleration,1e-12))[:,None])
    axis=v.copy();axis[speed<=1e-12]=a[speed<=1e-12]
    mag=np.linalg.norm(axis,axis=1);axis[mag<=1e-12]=[1,0]
    axis/=np.linalg.norm(axis,axis=1)[:,None]
    perp=np.stack([-axis[:,1],axis[:,0]],1)
    basis=np.stack([axis,perp],axis=1)
    bins=np.searchsorted(model['speed_tertiles'],speed,side='right')
    center=np.einsum('ij,ijk->ik',np.array(model['means'])[bins],basis)
    rx,ry=np.einsum('ij,ikj->ik',a,basis).T
    feat=np.stack([speed,rx,ry,speed**2,rx**2,ry**2,speed*rx,speed*ry,rx*ry],1)
    fit=c['ridge'];reg=((feat-fit['mean'])/fit['scale'])@fit['coefficients']+np.array(fit['intercept'])
    ridge=v+np.einsum('ij,ijk->ik',reg,basis)
    return np.stack([v,base,base+center,base+c['shrink']['signed_b']*v,ridge],1),basis,bins,center

def mean_norm(a):
    return np.linalg.norm(a,axis=-1).mean(1)

def record(name,path,model,controls,pools):
    with np.load(path) as z:
        f=z['velocity'].astype(float)
        v=f.reshape(len(f),-1,2)
        mask=z['issue_mask'].reshape(len(f)+1,-1)
    se=np.zeros(5)
    score=np.zeros((3,6))
    n=ni=terminal=0
    ix,iy=np.triu_indices(64,k=1)
    for j in range(3,len(v)+1):
        valid=mask[j]&np.isfinite(v[j-2:j]).all(axis=(0,2))
        ids=np.flatnonzero(valid);ids=ids[draw(len(ids),name,j)]
        if j==len(v):
            terminal=len(ids);continue
        ni+=len(ids)
        if not len(ids):continue
        pred,basis,bins,shift=real_predictions(v[j-1,ids],v[j-1,ids]-v[j-2,ids],model,controls)
        next_v=v[j,ids]; ok=np.isfinite(next_v).all(axis=1)
        if not ok.any():continue
        n+=int(ok.sum())
        se+=((pred[ok]-next_v[ok,None])**2).sum(axis=(0,2))/2
        target=(next_v-pred[:,1])[ok,None];target_center=target-shift[ok,None]
        for i,seed in enumerate(SEEDS):
            k=key(f'{name}/{j}')
            first,second=np.random.SeedSequence([seed,k]).spawn(2)
            donors=np.random.default_rng(first);angle=np.random.default_rng(second)
            local=np.empty((len(ids),64,2))
            for b,arr in enumerate(pools):
                keep=bins==b
                local[keep]=arr[donors.integers(len(arr),size=(int(keep.sum()),64))]
            directions=np.einsum('nki,nij->nkj',local,basis)
            lengths=np.linalg.norm(directions,axis=2)
            theta=angle.uniform(0,2*np.pi,lengths.shape)
            unit=np.stack((np.cos(theta),np.sin(theta)),axis=2)
            angular=(lengths[:,:,None]*unit)[ok]
            zeros=lengths==0
            if zeros.any():
                fallback=np.random.default_rng(np.random.SeedSequence([seed,k,251]))
                alt=fallback.uniform(0,2*np.pi,int(zeros.sum()))
                unit[zeros]=np.column_stack([np.cos(alt),np.sin(alt)])
            centered=(directions-shift[:,None])[ok]
            null=np.linalg.norm(centered,axis=2)[:,:,None]*unit[ok]
            directed=directions[ok]
            # Compute unordered-pair distances using explicit 2D arrays with a bounded block size.
            for start in range(0,len(centered),16):
                sl=slice(start,start+16)
                d,random=directed[sl],angular[sl];d0,n0=centered[sl],null[sl]
                truth,tc=target[sl],target_center[sl]
                spreadD=.5*mean_norm(d0[:,ix]-d0[:,iy]);spreadR=.5*mean_norm(n0[:,ix]-n0[:,iy])
                a=np.linalg.norm(d-truth,axis=2);b=np.linalg.norm(random-truth,axis=2)
                score[i]+=[.5*np.sum(a.min(1)**2),.5*np.sum(b.min(1)**2),
                           sum(a.mean(1)-spreadD),sum(mean_norm(n0-tc)-spreadR),
                           sum(mean_norm(d0-truth)-spreadD),sum(mean_norm(n0-truth)-spreadR)]
    if n:
        score/=n
        score[:,:2]=np.sqrt(score[:,:2])
        return n,ni,terminal,np.sqrt(se/n),score
    return n,ni,terminal,np.full(5,np.nan),np.full((3,6),np.nan)

def load_parameters():
    model=json.loads((HERE/'inputs/scalar.json').read_text())
    ctrl=json.loads((HERE/'inputs/controls.json').read_text())
    with np.load(HERE/'inputs/donors.npz') as z:
        pools=[z[f'bin{i}'].copy() for i in range(3)]
    return model,ctrl,pools

def audit_record(payload):
    path,name,point,support,banks=payload
    n,issued,term,x,ens=record(name,path,*load_parameters())
    assert (int(support['issued']),int(support['issued_terminal']),int(support['scored']))==(issued,term,n)
    gap1=gap2=None
    if n:
        p=np.array([float(point[m]) for m in MODELS]); b=np.array([[float(row[m]) for m in KEYS] for row in banks])
        gap1=float(abs(p-x).max());gap2=float(abs(b-ens).max())
        assert max(gap1,gap2)<1e-10
    return dict(recording=name,n=n,issued=issued,terminal=term,point_max_abs=gap1,bank_max_abs=gap2)

def main(roster,out,receipt,jobs=1):
    from concurrent.futures import ProcessPoolExecutor
    primary={r['recording']:r for r in rows(out/'points.csv') if r['scope']=='primary'}
    supp={r['recording']:r for r in rows(out/'support.csv')}
    banks={(r['recording'],int(r['seed'])):r for r in rows(out/'bank_seeds.csv')}
    payloads=[]
    for row in rows(roster):
        name=row['recording']
        payloads.append((roster.parent/row['path'],name,primary[name],supp[name],[banks[name,s] for s in SEEDS]))
    if jobs==1:
        checks=[audit_record(q) for q in payloads]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            checks=list(pool.map(audit_record,payloads))
    receipt.write_text(json.dumps({'method':'Independent real-vector formulation and explicit distinct pair enumeration','records':checks},indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('roster',type=Path);p.add_argument('output_dir',type=Path);p.add_argument('receipt',type=Path)
    p.add_argument('--jobs',type=int,default=1)
    c=p.parse_args();main(c.roster,c.output_dir,c.receipt,c.jobs)
