"""Reproduce pointwise frozen forecasts, SSBD date checks and prior-traction associations."""
import argparse
import os
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from points import INPUT,MODELS,SEEDS,compare_points,external_fields,external_predictions,read,source_forecasts,zvec
from mechanics import traction_tables

LABELS = {'persistence':'Persistence','scalar':'Scalar memory','three_bin':'Three-bin correction','shrink':'Speed shrinkage','direct_ridge':'Direct ridge'}
METRICS = ('dir_oracle_rmse','null_oracle_rmse','corrected_dir_es','corrected_rand_es','scalar_dir_es','scalar_rand_es')


def plot(points,films,destination):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300})
    primary=points[points.scope=='all']
    fig,axes=plt.subplots(2,1,figsize=(7.25,5.4),layout='constrained')
    ax=axes[0]
    for j,ds in enumerate(['Source','Zaritsky','Devany','SSBD265']):
        vals=primary.loc[primary.dataset==ds,'three_bin_vs_shrink_pct'].sort_values().to_numpy()
        offsets=np.random.default_rng(j+17).permutation(np.linspace(-.14,.14,len(vals))) if len(vals)>1 else np.array([0])
        ax.scatter(vals,j+offsets,s=18,alpha=.55,color='#217789',linewidth=0)
        ax.plot(vals.mean(),j,'D',color='#133e61',ms=5)
    ax.axvline(0,color='0.5',lw=.8)
    ax.set(yticks=range(4),yticklabels=['Source islands (22)','Zaritsky (10)','Devany (3)','SSBD265 (3)'],xlabel='Three-bin vs. shrinkage, RMSE difference (%)')
    ax.invert_yaxis();ax.set_title('A   Point forecasts by recording',loc='left',weight='bold')
    ax=axes[1]; select=films[films.variant=='primary']
    for j,m in enumerate(MODELS):
        g=select.loc[(select.dataset=='Source')&(select.model==m),'matched'].sort_values().to_numpy()
        ax.scatter(g,j+np.random.default_rng(j+17).permutation(np.linspace(-.12,.12,len(g))),s=14,alpha=.35,color='#217789',linewidth=0)
        ax.plot(g.mean(),j,'D',ms=5,color='#133e61',label='Source mean' if j==0 else None)
        b=select.loc[(select.dataset=='Bera')&(select.model==m),'matched'].item()
        ax.plot(b,j+.14,'^',ms=6,color='#b55321',label='Bera (1)' if j==0 else None)
    ax.axvline(0,color='0.5',lw=.8)
    ax.set(yticks=range(5),yticklabels=[LABELS[m] for m in MODELS],xlabel='Partial rank correlation with error magnitude')
    ax.invert_yaxis();ax.set_title('B   Prior traction at matched sites',loc='left',weight='bold')
    ax.legend(frameon=False,fontsize=8,ncols=2,loc='upper left',bbox_to_anchor=(0,-.31))
    fig.savefig(destination/'forecast_traction.png'); plt.close(fig)
    fig,(ax,pair)=plt.subplots(2,1,figsize=(7.25,5.4),height_ratios=(1.5,1),layout='constrained')
    ssbd=primary[primary.dataset=='SSBD265'].sort_values('recording')
    for j,(ds,row) in enumerate(ssbd.iterrows()):
        y=np.array([row[m] for m in MODELS])
        date=pd.to_datetime(row.recording.split('_')[1]).strftime('%d %b %Y')
        ax.scatter(np.arange(5)+(j-1)*.17,y,label=date,s=45,
                   color=['#146a7a','#a24b25','#58558b'][j],marker=['o','^','s'][j])
    ax.set(xticks=range(5),xticklabels=[LABELS[m].replace(' ','\n',1) for m in MODELS],ylabel='Component RMSE (µm/min)')
    ax.set_title('A   Frozen forecasts on three SSBD265 recording dates',loc='left',weight='bold')
    ax.legend(frameon=False,ncols=3,fontsize=8,loc='best')
    delta=ssbd.three_bin_vs_shrink_pct.to_numpy()
    days=[pd.to_datetime(name.split('_')[1]).strftime('%d %b') for name in ssbd.recording]
    pair.axvline(0,color='0.5',lw=.8)
    for j,val in enumerate(delta):
        pair.hlines(j,min(0,val),max(0,val),color='#78888a',lw=1.2)
        pair.plot(val,j,color=['#146a7a','#a24b25','#58558b'][j],
                  marker=['o','^','s'][j],ms=6)
        pair.text(val + (-.6 if val<0 else .6),j,f'{val:+.2f}%',ha='right' if val<0 else 'left',
                  va='center',fontsize=8)
    pair.set(yticks=range(3),yticklabels=days,xlim=(-25,6),ylim=(2.45,-.45),
             xlabel='Three-bin vs. shrinkage, RMSE difference (%)')
    pair.set_title('B   Paired comparison within each date',loc='left',weight='bold')
    fig.savefig(destination/'ssbd265_dates.png');plt.close(fig)


def write(frame,path):
    frame.to_csv(path,index=False,float_format='%.16g')


def paired_summary(points):
    pairs=[('three_bin','shrink'),('direct_ridge','three_bin'),('shrink','direct_ridge'),
           ('three_bin','scalar'),('shrink','scalar'),('direct_ridge','scalar'),('scalar','persistence')]
    results=[]
    for (dataset,scope),rows in points.groupby(['dataset','scope']):
        subsets=[('all',rows)]
        if dataset!='SSBD265':
            subsets.extend(list(rows.groupby('condition')))
        if dataset=='Devany':
            subsets.append(('without_prior_date',rows[rows.recording!='Devany180930_FOV2']))
        for subset,data in subsets:
            data=data.sort_values('recording'); n=len(data)
            indices=np.random.default_rng(23181003).integers(n,size=(20000,n)) if n>=5 else None
            for a,b in pairs:
                delta=(data[a]-data[b]).to_numpy()
                pct=100*(data[a]/data[b]-1).to_numpy()
                q_pct=q_abs=(np.nan,np.nan)
                if indices is not None:
                    q_pct=np.quantile(pct[indices].mean(axis=1),[.025,.975])
                    q_abs=np.quantile(delta[indices].mean(axis=1),[.025,.975])
                results.append([dataset,scope,subset,a,b,n,data.n.sum(),sum(delta<0),delta.mean(),*q_abs,
                                pct.mean(),*q_pct,np.median(pct),pct.max(),data.recording.iloc[pct.argmax()]])
    return pd.DataFrame(results,columns=['dataset','scope','subset','method','comparator','recordings','node_intervals',
                'recordings_lower_error','mean_rmse_difference','recording_boot025_rmse','recording_boot975_rmse',
                'mean_paired_percent','recording_boot025_percent','recording_boot975_percent','median_percent',
                'worst_percent','worst_recording'])


def compare_observers(model,controls):
    """Match issue, grid node, camera location, outcome and five issued vectors to point 4."""
    results={}
    for path in sorted((INPUT/'fields/Devany').glob('*.npz')):
        peer=INPUT.parents[1]/'observers'/'inputs'/path.name
        with np.load(peer) as ob, np.load(path) as src:
            j,n=ob['frame'],ob['node']; v=zvec(src['velocity'].astype(float)).reshape(len(src['velocity']),-1)
            last=v[j-1,n]
            predictions=external_predictions(last,last-v[j-2,n],model,controls)[0]
            archived=np.column_stack([zvec(ob[name]) for name in MODELS])
            truth_gap=float(abs(v[j,n]-zvec(ob['ncc'])).max())
            gap=float(abs(predictions-archived).max())
            assert gap<1.e-12 and truth_gap<1.e-12
            assert len(set(zip(j,n,strict=True)))==len(j)
            y,x=np.unravel_index(n,(len(src['y_px']),len(src['x_px'])))
            np.testing.assert_array_equal(src['y_px'][y],ob['cy'])
            np.testing.assert_array_equal(src['x_px'][x],ob['cx'])
            np.testing.assert_allclose(src['times_min'],ob['clock'],rtol=0,atol=1e-12)
            np.testing.assert_allclose(np.diff(src['times_min'])[j],ob['interval_minutes'],rtol=0,atol=1e-12)
            assert src['issue_mask'][j,y,x].all()
            results[path.stem]={'keys':int(len(j)),'models':len(MODELS),'max_prediction_vector_error':gap,
                                 'max_ncc_outcome_vector_error':truth_gap}
    assert sum(r['keys'] for r in results.values())==293
    return results


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    model=read(INPUT/'scalar.json'); controls=read(INPUT/'controls.json')
    with np.load(INPUT/'donors.npz') as z:
        pools=[zvec(z[f'bin{i}']) for i in range(3)]
    df,pred,records=source_forecasts()
    scored_bank=[]
    for dataset in ['Zaritsky','Devany','SSBD265']:
        if dataset == 'SSBD265' and 'SSBD_FIELD_DIR' in os.environ:
            directory = Path(os.environ['SSBD_FIELD_DIR'])
        else:
            directory = INPUT / 'fields' / dataset
        for path in sorted(directory.glob('*.npz')):
            rows,bank,n=external_fields(path,dataset,model,controls,pools);records.extend(rows)
            if dataset=='SSBD265':
                scores=bank/n
                scores[:,:2]=np.sqrt(scores[:,:2])
                for i,seed in enumerate(SEEDS):
                    scored_bank.append(dict(recording=path.stem,seed=seed,n=n,**dict(zip(METRICS,scores[i],strict=True))))
    points=pd.DataFrame(records).sort_values(['dataset','recording','scope'])
    point_gap=compare_points(points)
    points['three_bin_minus_shrink']=points.three_bin-points.shrink
    points['three_bin_vs_shrink_pct']=100*(points.three_bin/points.shrink-1)
    points['shrink_vs_scalar_pct']=100*(points.shrink/points.scalar-1)
    points['ridge_vs_shrink_pct']=100*(points.direct_ridge/points.shrink-1)
    write(points,out/'point_recordings.csv')
    metrics=[*MODELS,'three_bin_minus_shrink','three_bin_vs_shrink_pct','shrink_vs_scalar_pct','ridge_vs_shrink_pct']
    grouped=points.groupby(['dataset','scope'])
    sums=grouped.agg(recordings=('recording','size'),node_intervals=('n','sum')).join(grouped[metrics].mean()).reset_index()
    write(sums,out/'point_macro.csv')
    write(paired_summary(points),out/'point_contrasts.csv')
    bank=pd.DataFrame(scored_bank).set_index(['recording','seed']).sort_index()
    archived=pd.read_csv(INPUT/'checks/bank_archive.csv').set_index(['recording','seed']).sort_index()
    assert bank.index.equals(archived.index)
    np.testing.assert_array_equal(bank.n,archived.n)
    bank_gap=float(abs(bank[list(METRICS)]-archived[list(METRICS)]).max().max())
    assert bank_gap<3e-11,bank_gap
    observer_checks=compare_observers(model,controls)
    frames,films,summary,tract_gap,baseline_rows,baseline_gap=traction_tables(df,pred,model,controls)
    write(frames,out/'traction_frames.csv');write(films,out/'traction_recordings.csv');write(summary,out/'traction_macro.csv')
    plot(points,films,out)
    check={'point_recording_scope_rows':len(points),'point_max_abs_vs_archive':point_gap,
           'ssbd_k64_recording_seed_pairs':len(bank),'ssbd_k64_metrics_checked_per_pair':len(METRICS),'ssbd_k64_max_abs_vs_archive':bank_gap,
           'traction_baseline_maps_and_sensitivities':baseline_rows,'traction_baseline_maps_max_abs':baseline_gap,
           'traction_recording_model_comparisons_at_full_precision':69,'traction_max_abs_vs_archive':tract_gap,
           'devany_observer_alignment':observer_checks,
           'source_recording_count':len(np.unique(df['group'])),'source_out_of_recording_rows':len(pred),
           'primary_traction_node_intervals':films[(films.model=='three_bin')&(films.variant=='primary')].groupby('dataset').nodes_times.sum().to_dict()}
    (out/'verification.json').write_text(json.dumps(check,indent=2,allow_nan=False)+'\n')
    print(json.dumps(check,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_directory',type=Path)
    main(parser.parse_args().output_directory)
