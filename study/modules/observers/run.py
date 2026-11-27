"""Rebuild the observer comparison from registered contours, native image patches and issued predictions."""
from collections import Counter
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from measurement import objects, match, image_displacement


HERE = Path(__file__).resolve().parent
MODELS = ['persistence', 'scalar', 'three_bin', 'shrink', 'direct_ridge']


def register_workbook(data, properties):
    if 'cell_id' not in data:
        return None, None
    per_frame = []
    previous_shift = np.array([-1.,-1.])
    max_err = 0.
    for t, (_, _, centers, _) in enumerate(properties):
        valid = data['id_frame'] == t
        ids, xy = data['cell_id'][valid], data['workbook_xy'][valid]
        tree = cKDTree(centers[1:])
        nearest = tree.query(xy + previous_shift)[1]
        moves = centers[1:][nearest] - xy
        rounded = np.rint(moves*1000).astype(int)
        mode = Counter(map(tuple,rounded)).most_common(1)[0][0]
        previous_shift = np.median(moves[np.all(abs(rounded-mode)<=1,axis=1)],axis=0)
        err, idx = tree.query(xy + previous_shift)
        assert err.max()<1e-8 and np.unique(idx).size==len(idx)
        max_err=max(max_err,float(err.max()))
        per_frame.append(dict(zip(ids,centers[1:][idx])))
    return per_frame, max_err


def endpoints(path):
    with np.load(path,allow_pickle=False) as z:
        d={k:z[k] for k in z.files}
    masks=np.unpackbits(d['packed_interiors'],axis=2,count=int(d['shape'][2])).astype(bool)
    assert masks.shape==tuple(d['shape']) and len(masks)==25
    np.testing.assert_array_equal(d['interval_minutes'], 10.)
    raw_ncc=np.stack([image_displacement(a,b) for a,b in zip(d['membrane'],d['search'])])*d['scale']/10.
    ncc_diff=float(abs(raw_ncc-d['ncc']).max())
    assert ncc_diff < 1e-5
    properties=[objects(mask) for mask in masks]
    workbook,reg_error=register_workbook(d,properties)
    rows=[]
    for j in np.unique(d['frame']):
        labels,_,centers,_=properties[j]
        dest,delta,iou,valid=match(properties[j], properties[j+1])
        for i in np.flatnonzero(d['frame']==j):
            x,y=int(d['cx'][i]),int(d['cy'][i])
            measured={}
            if workbook:
                starts=[cid for cid,p in workbook[j].items() if x-48.5<=p[0]<x+48.5 and y-48.5<=p[1]<y+48.5]
                linked=[cid for cid in starts if cid in workbook[j+1]]
                if linked:
                    vectors={cid: workbook[j+1][cid]-workbook[j][cid] for cid in linked}
                    mean=np.mean(list(vectors.values()),axis=0)
                    measured['published_ids']=mean
                    nearest=min(linked,key=lambda cid: (np.square(workbook[j][cid]-[x,y]).sum(),str(cid)))
                    measured['nearest_id']=vectors[nearest]
                    if len(linked)>=2:
                        measured['two_ids']=mean
                    if len(starts)==len(linked):
                        measured['all_ids_remain']=mean
            inside=(valid & (iou>=.5) & (centers[:,0]>=x-48.5) & (centers[:,0]<x+48.5)
                    & (centers[:,1]>=y-48.5) & (centers[:,1]<y+48.5))
            if inside.any():
                measured['relinked_centers']=delta[inside].mean(0)
                if inside.sum()>=2:
                    measured['two_relinked_centers']=measured['relinked_centers']
            patch=labels[y-48:y+49,x-48:x+49]
            ids,weights=np.unique(patch,return_counts=True)
            for name,min_iou,min_cover in [('area50',.50,.50),('area75',.60,.75)]:
                k=valid[ids] & (iou[ids]>=min_iou)
                if weights[k].sum()>=min_cover*patch.size:
                    measured[name]=np.average(delta[ids[k]],weights=weights[k],axis=0)
            for name,vector in measured.items():
                centroid=vector*d['scale']/10.
                for measure,truth in [('texture',d['ncc'][i]),(name,centroid)]:
                    record=dict(recording=path.stem,endpoint_pair=name,observer=measure,frame=j,node=int(d['node'][i]),
                                stable=bool(d['stable'][i]))
                    for m in MODELS:
                        record[m]=np.square(d[m][i]-truth).mean()
                    rows.append(record)
    return pd.DataFrame(rows), dict(recording=path.stem,issued=len(d['node']),clock='10 minutes',ncc_max_error_um_min=ncc_diff,
                                    verified_workbook_positions=len(d.get('cell_id',[])),max_registration_error_px=reg_error)


def summarize(rows):
    results=[]
    for (rec,pair,obs),r in rows.groupby(['recording','endpoint_pair','observer']):
        for scope,q in [('all',r),('stable',r.loc[r.stable])]:
            for weight in ['window','time']:
                if q.empty:continue
                mse=q[MODELS].mean() if weight=='window' else q.groupby('frame')[MODELS].mean().mean()
                scores=np.sqrt(mse)
                results.append(dict(recording=rec,pair=pair,observer=obs,scope=scope,weight=weight,
                                    windows=len(q),frames=q.frame.nunique(),**scores.to_dict(),
                                    three_bin_vs_one_pct=100*(scores.three_bin/scores.shrink-1),
                                    rank='/'.join(scores.sort_values().index)))
    return pd.DataFrame(results)


def figure(table,out):
    d=table[table.pair=='published_ids']
    fig,axes=plt.subplots(1,2,figsize=(7.25,3.5),layout='constrained',sharex=True,sharey=True)
    colors={'texture':'#216575','published_ids':'#ab4c2c'}
    for ax,weight,title in zip(axes,['window','time'],['A   Equal windows','B   Equal intervals']):
        groups=list(d[d.weight==weight].groupby(['recording','scope'],sort=True))
        labels=[]
        for i,((rec,scope),r) in enumerate(groups):
            vals=dict(zip(r.observer,r.three_bin_vs_one_pct))
            ax.plot(list(vals.values()),[i,i],lw=1.3,color='#a5afb2',zorder=0)
            for obs,marker in [('texture','o'),('published_ids','D')]:
                ax.scatter(vals[obs],i,marker=marker,c=colors[obs],s=35)
            day='6 Sep' if '0906' in rec else '30 Sep'
            selection='all' if scope=='all' else 'stable'
            labels.append(f"{day}, {selection} ({r.windows.iloc[0]})")
        ax.set_yticks(range(len(labels)),labels,fontsize=8)
        ax.set_ylim(3.45,-.45)
        ax.set_xlim(-1.55,3.85)
        ax.set_xticks([-1,0,1,2,3])
        ax.axvline(0,color='#53636a',lw=1,ls='--')
        ax.set_title(title,fontsize=10,loc='left',fontweight='bold')
        ax.tick_params(axis='x',labelsize=9)
        ax.spines[['right','top']].set_visible(False)
    from matplotlib.lines import Line2D
    handles=[Line2D([],[],marker=m,color=colors[k],lw=0,label=t) for k,m,t in
             [('texture','o','Membrane texture'),('published_ids','D','Published cell IDs')]]
    fig.legend(handles=handles,loc='outside upper center',ncol=2,frameon=False,fontsize=9)
    fig.supxlabel('Three-bin versus one-coefficient RMSE difference (%)',fontsize=10)
    fig.savefig(out/'figure_devany.png',dpi=300,facecolor='white')
    plt.close(fig)


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    computed=[endpoints(f) for f in sorted((HERE/'inputs').glob('*.npz'))]
    rows=pd.concat([r for r,_ in computed],ignore_index=True)
    table=summarize(rows)
    table.to_csv(out/'devany_comparison.csv',index=False,float_format='%.12g')
    rows.to_csv(out/'devany_window_losses.csv',index=False,float_format='%.12g')
    qa=[q for _,q in computed]
    (out/'devany_measurement_checks.json').write_text(json.dumps(qa,indent=2,allow_nan=False)+'\n')
    primary=table.query("weight=='window' and scope=='all' and pair=='published_ids'").set_index(['recording','observer'])
    for suffix,n,expect in [('0906',46,[1.8153309155,.2177197230]),('0930',83,[-.7358474924,-.8948127716])]:
        g=primary.loc['Devany18'+suffix+'_FOV2']
        assert (g.windows==n).all() and g['rank'].nunique()==1
        np.testing.assert_allclose(g.loc[['texture','published_ids'],'three_bin_vs_one_pct'],expect,atol=1e-7,rtol=0)
    assert len(primary)==4 and sum(a['verified_workbook_positions'] for a in qa)==22033
    assert sum(a['issued'] for a in qa)==293
    deletions=[]
    published=rows[rows.endpoint_pair=='published_ids']
    for (rec,observer),g in published.groupby(['recording','observer']):
        for frame in sorted(g.frame.unique()):
            subset=g[g.frame!=frame]
            scores=np.sqrt(subset[MODELS].mean())
            deletions.append(dict(recording=rec,observer=observer,omitted_frame=frame,
                                  remaining_windows=len(subset),three_bin_vs_one_pct=100*(scores.three_bin/scores.shrink-1),
                                  rank='/'.join(scores.sort_values().index)))
    pd.DataFrame(deletions).to_csv(out/'devany_omit_interval.csv',index=False,float_format='%.12g')
    figure(table,out)

if __name__=='__main__':
    main(Path(sys.argv[1]))
