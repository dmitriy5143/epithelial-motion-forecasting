"""Recompute source-only point forecasters and prospective, same-node external scores."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.linalg import lstsq
from scipy.spatial.distance import pdist

HERE = Path(__file__).resolve().parent
INPUT = HERE/'inputs'
MODELS = ('persistence','scalar','three_bin','shrink','direct_ridge')
SEEDS = (194711,194717,194719)

def read(path):
    return json.loads(path.read_text())

def zvec(arr):
    return arr[...,0]+1j*arr[...,1]

def axis(v,a):
    u=np.where(abs(v)>1e-12,v,a)
    return np.divide(u,abs(u),where=abs(u)>1e-12,out=np.ones_like(u))

def features(v,a,u):
    q=a*u.conj(); s,x,y=abs(v),q.real,q.imag
    return np.stack([s,x,y,s*s,x*x,y*y,s*x,s*y,x*y],axis=-1)

def clip(v,length):
    return v*np.minimum(1.,length/np.maximum(abs(v),1e-12))

def rng_key(name):
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:4],'little')

def matrix(predictions):
    return np.column_stack([predictions[k] for k in MODELS])

def evaluate_rows(dataset,film,condition,scope,truth,predictions):
    mse=np.mean(abs(predictions-truth[:,None])**2,axis=0)/2
    return dict(dataset=dataset,recording=film,condition=condition,scope=scope,n=len(truth),
                **dict(zip(MODELS,np.sqrt(mse),strict=True)))

def source_forecasts():
    fits=read(INPUT/'source_folds.json')
    with np.load(INPUT/'source.npz') as z:
        df={k:z[k] for k in z.files}
    names,g=np.unique(df['group'],return_inverse=True)
    ids={v:i for i,v in enumerate(names)}
    v,a,truth,innov=(zvec(df[k]) for k in ('v','a','truth','innovation'))
    u=axis(v,a); x=features(v,a,u); train_y=(truth-v)*np.conj(u)
    mag_a,mag_i=abs(a),abs(innov)
    @lru_cache(None)
    def fitted_scalar(excluded,alpha):
        keep=~np.isin(g,excluded)
        cap=np.quantile(mag_a[keep],.999)
        design=clip(a[keep],cap)
        response=clip(innov[keep],np.quantile(mag_i[keep],.999))
        ss=float(np.einsum('i,i->',design.conj(),design).real)
        weight=float(np.einsum('i,i->',design.conj(),response).real/(ss+alpha*ss/(2*keep.sum())))
        return cap,weight
    forecast=np.empty((len(v),len(MODELS)),complex)
    oof=np.full_like(v,np.nan)
    records=[]
    for fold in fits:
        held=ids[fold['held']]; test=g==held; train=~test
        errors=np.full_like(v,np.nan)
        for fit in fold['fits']:
            donor,=fit['predict_groups']; skip=tuple(sorted({held,ids[donor]}))
            permitted={ids[name] for name in fit['train_groups']}|{ids[fit['validation']]}
            assert set(range(len(names)))-set(skip)==permitted and fit['threshold']==0
            cap,w=fitted_scalar(skip,fit['alpha'])
            rows=g==ids[donor]; pred=v[rows]+w*clip(a[rows],cap)
            if donor==fold['held']:
                oof[rows]=pred
            else:
                errors[rows]=truth[rows]-pred
        assert np.isfinite(errors[train]).all() and np.isfinite(oof[test]).all()
        groups=np.flatnonzero(np.arange(len(names))!=held)
        num=sum(np.mean((errors[g==d]*v[g==d].conj()).real) for d in groups)
        den=sum(np.mean(abs(v[g==d])**2) for d in groups)
        shrink=np.clip(num/den,-1.,0.)
        bins=np.digitize(abs(v),np.quantile(abs(v[train]),[1/3,2/3]))
        means=np.array([(errors*u.conj())[train&(bins==b)].mean() for b in range(3)])
        mean=x[train].mean(axis=0); std=x[train].std(axis=0);std[std<1e-12]=1.
        y=train_y[train]; m=y.mean()
        design=(x[train]-mean)/std
        augmented=np.vstack((design,np.sqrt(fold['ridge_alpha']*len(y))*np.eye(x.shape[1])))
        target=np.vstack((np.column_stack([(y-m).real,(y-m).imag]),np.zeros((x.shape[1],2))))
        beta=lstsq(augmented,target,lapack_driver='gelsy')[0]
        ridge=m+zvec(np.einsum('ij,jk->ik',(x[test]-mean)/std,beta))
        forecast[test]=np.column_stack((v[test],oof[test],oof[test]+u[test]*means[bins[test]],
                                        oof[test]+shrink*v[test],v[test]+u[test]*ridge))
        condition=read(INPUT/'islands.json')[fold['held']]['condition']
        records.append(evaluate_rows('Source',fold['held'],condition,'all',truth[test],forecast[test]))
    return df,forecast,records


def external_predictions(v,a,model,control):
    ref=axis(v,a)
    bins=np.digitize(abs(v),model['speed_tertiles'])
    base=v+model['weight']*clip(a,model['clip'])
    shift=zvec(np.array(model['means']))[bins]*ref
    r=control['ridge']
    target=(features(v,a,ref)-r['mean'])/r['scale']
    ridge=zvec(np.einsum('ij,jk->ik',target,r['coefficients'])+r['intercept'])
    predictions=np.column_stack((v,base,base+shift,base+v*control['shrink']['signed_b'],v+ref*ridge))
    return predictions,bins,ref,shift


def fair_dispersion(z):
    # Mean distance over all unordered distinct member pairs, divided by two.
    return np.fromiter((pdist(np.column_stack((a.real,a.imag))).mean()*.5 for a in z),float,len(z))


def score_bank(film,frame,residual,bins,ref,shift,pools):
    key=rng_key(f'{film}/{frame}')
    scores=[]
    for seed in SEEDS:
        draw,angles=[np.random.default_rng(s) for s in np.random.SeedSequence([seed,key]).spawn(2)]
        bank=np.empty((len(ref),64),complex)
        for b,pool in enumerate(pools):
            keep=bins==b
            bank[keep]=pool[draw.integers(len(pool),size=(keep.sum(),64))]*ref[keep,None]
        phasor=np.exp(1j*angles.uniform(0,2*np.pi,bank.shape))
        angular=abs(bank)*phasor; centered=bank-shift[:,None]
        zero=abs(bank)==0
        if zero.any():
            spare=np.random.default_rng(np.random.SeedSequence([seed,key,251]))
            phasor[zero]=np.exp(1j*spare.uniform(0,2*np.pi,zero.sum()))
        null=abs(centered)*phasor
        dc, dn=fair_dispersion(centered),fair_dispersion(null)
        e=abs(bank-residual[:,None])
        n=abs(angular-residual[:,None])
        scores.append(np.sum([
            e.min(axis=1)**2/2, n.min(axis=1)**2/2,
            e.mean(axis=1)-dc,abs(null-(residual-shift)[:,None]).mean(axis=1)-dn,
            abs(centered-residual[:,None]).mean(axis=1)-dc,abs(null-residual[:,None]).mean(axis=1)-dn,
        ],axis=1))
    return np.array(scores)

def external_fields(path,dataset,model,ctrl,pools):
    radius=read(INPUT/'field_search_radius.json')[path.stem]
    with np.load(path) as f:
        vel=zvec(f['velocity'].astype(float)).reshape(len(f['velocity']),-1)
        mask=f['issue_mask'].reshape(len(vel)+1,-1)
        times=f['times_min']; pixels=f['pixel_xy_um']; group=str(f['group'].item())
        annotated='author_issue_mask' in f
        if annotated:
            human=f['author_issue_mask'].reshape(mask.shape); has_human=f['author_frame_available']
    assert np.isfinite(times).all() and np.all(np.diff(times)>0) and np.isclose(*pixels)
    chunks={}; record=path.stem; all_seeds=np.zeros((3,6)); n_bank=0
    for j in range(3,len(vel)):
        last,prev=vel[j-1],vel[j-2]
        ids=np.flatnonzero(mask[j]&np.isfinite(last)&np.isfinite(prev))
        if not len(ids):
            continue
        subset=np.ones(len(ids),bool)
        if len(ids)>128:
            rng=np.random.default_rng(np.random.SeedSequence([rng_key(record),j,261126]))
            chosen=np.sort(rng.choice(ids,128,replace=False)); subset=np.isin(ids,chosen)
        last,prev=last[ids],prev[ids]
        predictions,bins,ref,shift=external_predictions(last,last-prev,model,ctrl)
        delta_recent=last*(times[j]-times[j-1])/pixels[0]
        delta_older=prev*(times[j-1]-times[j-2])/pixels[0]
        far=np.maximum.reduce([abs(delta_recent.real),abs(delta_recent.imag),abs(delta_older.real),abs(delta_older.imag)])<radius-1e-4
        scopes={'all':subset,'stable_three_frames':subset&mask[j-2,ids]&mask[j-1,ids],
                'away_from_ncc_limit':subset&far}
        if annotated:
            scopes.update(annotated_frames=subset&has_human[j],inside_annotation=subset&has_human[j]&human[j,ids])
        if dataset=='SSBD265':
            scopes['uncapped']=np.ones(len(ids),bool)
        # Reveal the current interval only after issuing the predictions and freezing past-only eligibility.
        truth=vel[j,ids]; observed=np.isfinite(truth)
        for s,scope in scopes.items():
            selected=scope&observed
            if selected.any():
                chunks.setdefault(s,[]).append(np.column_stack([truth[selected],predictions[selected]]))
        if dataset=='SSBD265':
            assert observed[subset].all()
            residual=truth[subset]-predictions[subset,1]
            all_seeds+=score_bank(record,j,residual,bins[subset],ref[subset],shift[subset],pools)
            n_bank+=subset.sum()
    rows=[]
    for scope,series in chunks.items():
        data=np.vstack(series)
        rows.append(evaluate_rows(dataset,record,group,scope,data[:,0],data[:,1:]))
    return rows,all_seeds,n_bank


def compare_points(points):
    archived=pd.read_csv(INPUT/'checks/point_archive.csv')
    archived['dataset']=archived.dataset.map({'source':'Source','giga':'Zaritsky','extra':'Devany'})
    ssbd=pd.read_csv(INPUT/'checks/ssbd_archive.csv').assign(dataset='SSBD265')
    ssbd['scope']=ssbd.scope.replace({'primary':'all'})
    ref=pd.concat((archived,ssbd),ignore_index=True).set_index(['dataset','recording','scope']).sort_index()
    current=points.set_index(['dataset','recording','scope']).sort_index()
    assert current.index.equals(ref.index)
    np.testing.assert_array_equal(current.n,ref.n)
    mask=ref.condition.notna()
    np.testing.assert_array_equal(current.loc[mask,'condition'],ref.loc[mask,'condition'])
    difference=abs(current[list(MODELS)]-ref[list(MODELS)]).max().max()
    assert difference<3e-11,difference
    return float(difference)
