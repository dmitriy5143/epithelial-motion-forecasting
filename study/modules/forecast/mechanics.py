"""Registered, rotated and time-shifted prior traction on common measurement nodes."""
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from points import INPUT, MODELS, external_predictions, read, zvec

MAPS = ('matched','rot90','rot180','rot270','time_half')


def centered(array, support):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        baseline=np.nanmedian(np.where(support,array,np.nan),axis=0)
    return array-baseline


def spatial_association(forces,errors,covariates):
    ranks=rankdata(np.column_stack((covariates,forces,errors)),axis=0)
    q,r=np.linalg.qr(np.column_stack((np.ones(len(ranks)),ranks[:,:3])))
    assert np.min(abs(np.diag(r)))>1e-9
    values=ranks[:,3:]
    projection=np.einsum('ni,nj->ij',q,values,optimize=False)
    value_residual=values-np.einsum('ni,ij->nj',q,projection,optimize=False)
    standardized=value_residual/np.linalg.norm(value_residual,axis=0)
    correlation=np.einsum('ni,nj->ij',standardized[:,:5],standardized[:,5:],optimize=False)
    assert np.isfinite(correlation).all()
    return correlation


def source_inputs(df,pred,film,info):
    use=np.flatnonzero(df['group']==film)
    with np.load(INPUT/'traction'/(film.replace('/','_')+'.npz')) as z:
        times=z['times']; position=np.searchsorted(times,df['frame'][use]+info['offset'])
        np.testing.assert_array_equal(times[position],df['frame'][use]+info['offset'])
        shape=(len(np.unique(z['pt_Y'])),len(np.unique(z['pt_X'])))
        y,x=df['grid_y'][use],df['grid_x'][use]
        assert not np.any(y%6) and not np.any(x%6)
        node=np.ravel_multi_index((y//6,x//6),shape)
        roster=z['roster']
        np.testing.assert_array_equal(np.sort(position*roster.shape[1]+node),np.flatnonzero(roster))
        errors=np.full((*roster.shape,len(MODELS)),np.nan)
        errors[position,node]=np.abs(pred[use]-zvec(df['truth'][use])[:,None])
        np.testing.assert_allclose(errors[:,:,:3],z['errors'],rtol=1e-12,atol=1e-13)
        errors[:,:,:3]=z['errors']  # Preserve exact ties in the archived Cartesian hypot operation.
        for name,variant,remove_stationary in [('primary',0,False),('node_median_removed',0,True),('axis_reconstruction',1,False)]:
            force=z['force'][variant]
            error=errors
            history=z['history']
            if remove_stationary:
                force=centered(force,z['tissue'][times-1])
                error=centered(errors,roster[...,None])
                history=centered(history,roster[...,None])
            maps=np.stack([force[:,p] for p in z['permutations']]+[force[z['shift']]],axis=-1)
            nuisance=np.concatenate((history,np.broadcast_to(z['radius'],roster.shape)[...,None]),axis=-1)
            active=z['common']&np.isfinite(maps).all(2)&np.isfinite(error).all(2)&np.isfinite(nuisance).all(2)
            yield name,(times,maps,error,nuisance,active)


def bera_inputs(model,controls):
    with np.load(INPUT/'bera.npz') as z:
        velocity=zvec(z['velocity']).reshape(64,-1)
        force=z['traction']; domain=z['domain']; radius=z['radius'].ravel()
    times=np.arange(3,64)
    active=(domain[times]&domain[times-1]&domain[times-2]).reshape(len(times),-1)
    assert active.all()
    last=velocity[times-1]; accel=last-velocity[times-2]
    pred=external_predictions(last.ravel(),accel.ravel(),model,controls)[0].reshape(*last.shape,len(MODELS))
    errors=np.abs(velocity[times,:,None]-pred)
    for mode in ('primary','node_median_removed'):
        aligned=force[times-1]; error=errors
        history=np.stack((abs(last),abs(accel)),axis=-1)
        if mode=='node_median_removed':
            aligned=aligned-np.median(aligned,axis=0)
            error=error-np.median(error,axis=0)
            history=history-np.median(history,axis=0)
        rotated=[np.rot90(aligned,k,axes=(1,2)).reshape(len(times),-1) for k in range(4)]
        shift=(np.arange(len(times))+len(times)//2)%len(times)
        maps=np.stack(rotated+[aligned[shift].reshape(len(times),-1)],axis=-1)
        nuisance=np.concatenate((history,np.broadcast_to(radius,last.shape)[...,None]),axis=-1)
        yield mode,(times,maps,error,nuisance,active)


def traction_tables(df,pred,model,controls):
    examples=[('Source',film,source_inputs(df,pred,film,info)) for film,info in read(INPUT/'islands.json').items()]
    examples.append(('Bera','Bera',bera_inputs(model,controls)))
    frames=[]; totals=[]
    for dataset,film,variants in examples:
        for variant,(times,forces,errors,nuisance,eligible) in variants:
            overall=np.zeros(len(MODELS));n_all=0
            for i,t in enumerate(times):
                rows=eligible[i]; n=int(rows.sum())
                assert n>=20
                corr=spatial_association(forces[i,rows],errors[i,rows],nuisance[i,rows])
                overall+=(errors[i,rows]**2).sum(axis=0); n_all+=n
                for k,m in enumerate(MODELS):
                    frames.append([dataset,film,variant,m,int(t),n,*corr[:,k]])
            for k,m in enumerate(MODELS):
                # Demeaned errors only quantify association. They are centered using the whole film.
                rmse=float(np.sqrt(overall[k]/(2*n_all))) if variant!='node_median_removed' else np.nan
                totals.append([dataset,film,variant,m,n_all,rmse])
    keys=['dataset','recording','variant','model']
    frames=pd.DataFrame(frames,columns=[*keys,'issue','nodes',*MAPS])
    groups=frames.groupby(keys)[list(MAPS)].median().reset_index()
    films=groups.merge(pd.DataFrame(totals,columns=keys+['nodes_times','rmse']),validate='one_to_one')
    films['matched_minus_rotations']=films.matched-films[['rot90','rot180','rot270']].mean(axis=1)
    films['matched_minus_time_half']=films.matched-films.time_half
    summary=[]
    for (dataset,variant,m),grp in films.groupby(['dataset','variant','model']):
        grp=grp.sort_values('recording'); n=len(grp)
        for metric in (*MAPS,'matched_minus_rotations','matched_minus_time_half'):
            vals=grp[metric].to_numpy()
            interval=(np.nan,np.nan)
            if dataset=='Source':
                boot=np.random.default_rng(261126).choice(vals,(20000,n)).mean(axis=1)
                interval=np.quantile(boot,[.025,.975])
            summary.append([dataset,variant,m,metric,n,int((vals>0).sum()),vals.mean(),*interval])
    summary=pd.DataFrame(summary,columns=['dataset','variant','model','measure','recordings','positive','mean','recording_boot025','recording_boot975'])
    primary=films[(films.variant=='primary')&films.model.isin(MODELS[2:])].copy()
    archived=pd.read_csv(INPUT/'checks/traction_archive.csv')
    archived['dataset']=archived.dataset.map({'source':'Source','bera':'Bera'})
    common=['dataset','recording','model']
    primary=primary.set_index(common).sort_index(); archived=archived.set_index(common).sort_index()
    assert primary.index.equals(archived.index)
    np.testing.assert_array_equal(primary.nodes_times,archived.nodes_times)
    columns=[*MAPS,'matched_minus_rotations','matched_minus_time_half','rmse']
    gap=float(abs(primary[columns]-archived[columns]).max().max())
    assert gap<2e-10,gap
    checks=pd.read_csv(INPUT/'checks/traction_baselines.csv').set_index(keys+['map']).sort_index()
    actual=films[films.model.isin(MODELS[:3])].melt(id_vars=keys,value_vars=list(MAPS),
                         var_name='map',value_name='partial').set_index(keys+['map']).sort_index()
    assert actual.index.equals(checks.index)
    legacy_gap=float(np.abs(actual.partial-checks.partial).max())
    assert legacy_gap<2e-10,legacy_gap
    return frames,films,summary,gap,len(checks),legacy_gap
