"""Separate the forecast mean from direction and quantify the effect of a disjoint-frame lag."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    inputs=HERE/'inputs'
    scores=pd.read_csv(inputs/'ensemble_scores.csv',float_precision='round_trip')
    assert scores.groupby('recording').seed.nunique().eq(3).all() and len(scores)==66
    by_film=scores.drop(columns=['seed','n_nodes']).groupby('recording').mean()
    assert len(by_film)==22
    by_film.to_csv(out/'factorial_per_recording.csv',float_format='%.12g')
    expected={'corrected_directional':.0730307849248527,'corrected_random':.07324789440797443,
              'scalar_directional':.07598726055574428,'scalar_random':.07555211865632944}
    for name,value in expected.items():
        np.testing.assert_allclose(by_film[name].mean(),value,rtol=0,atol=1e-12)
    contrasts=[]
    boot=np.random.default_rng(23181003).integers(0,22,(20000,22))
    for model,ref in [('corrected_directional','scalar_directional'),('corrected_random','scalar_random'),
                      ('scalar_random','scalar_directional'),('corrected_random','corrected_directional')]:
        diff=100*(by_film[model]/by_film[ref]-1)
        lo,hi=np.quantile(diff.to_numpy()[boot].mean(1),[.025,.975])
        contrasts.append(dict(model=model,reference=ref,n=22,energy=by_film[model].mean(),reference_energy=by_film[ref].mean(),
                              mean_paired_change_pct=diff.mean(),lower_conditional_pct=lo,upper_conditional_pct=hi,
                              lower_score_records=int((diff<0).sum())))
    pd.DataFrame(contrasts).to_csv(out/'factorial_comparisons.csv',index=False,float_format='%.12g')
    moments=pd.read_csv(inputs/'lag_moments.csv',float_precision='round_trip')
    assert len(moments)==66 and not moments.duplicated(['recording','lag']).any()
    estimates=[]
    boot=np.random.default_rng(261126).integers(0,22,(20000,22))
    for lag,d in moments.groupby('lag'):
        d=d.sort_values('recording').copy()
        slope=(d.xy.sum()-d.xy)/(d.x2.sum()-d.x2)
        d['history_rmse']=np.sqrt(d.y2-2*slope*d.xy+slope**2*d.x2)
        d['persistence_rmse']=np.sqrt(d.y2)
        d['change_pct']=100*(d.history_rmse/d.persistence_rmse-1)
        d['heldout_slope']=slope
        estimates.append(d)
    individual=pd.concat(estimates)
    individual.to_csv(out/'lag_by_record.csv',index=False,float_format='%.12g')
    rows=[]
    for lag,d in individual.groupby('lag'):
        p=d.change_pct.to_numpy();lo,hi=np.quantile(p[boot].mean(1),[.025,.975])
        rows.append(dict(lag=lag,n_recordings=len(d),observations=d.scored.sum(),mean_change_pct=p.mean(),
                         lower_conditional_pct=lo,upper_conditional_pct=hi))
    pd.DataFrame(rows).to_csv(out/'lag_contrasts.csv',index=False,float_format='%.12g')
    assert abs(rows[0]['mean_change_pct']+7.61)<.01 and abs(rows[2]['mean_change_pct']+.008)<.001
    fig,(a,b)=plt.subplots(1,2,figsize=(7,3.2),layout='constrained')
    summaries=pd.DataFrame(contrasts)
    colors=['#176e74','#176e74','#9b512e','#9b512e']
    for i,row in summaries.iterrows():
        a.plot([row.lower_conditional_pct,row.upper_conditional_pct],[i,i],color=colors[i])
        a.scatter(row.mean_paired_change_pct,i,c=colors[i],s=27)
    a.set_yticks(range(4),['Mean, directed','Mean, random','Angles, base','Angles, corrected'],fontsize=8)
    a.invert_yaxis();a.axvline(0,color='.4',ls=':',lw=1)
    a.set(xlabel='Energy score change (%)',title='A   Ensemble controls')
    for r in rows:
        b.plot([r['lower_conditional_pct'],r['upper_conditional_pct']],[r['lag']]*2,c='#176e74')
        b.scatter(r['mean_change_pct'],r['lag'],c='#176e74',s=27)
    b.set_yticks([1,2,3],['Lag 1','Lag 2','Lag 3']);b.invert_yaxis()
    b.axvline(0,color='.4',ls=':',lw=1); b.set(xlabel='Velocity RMSE change (%)',title='B   Temporal support')
    for ax in [a,b]:
        ax.spines[['top','right']].set_visible(False);ax.title.set_size(10)
    fig.savefig(out/'figure_controls.png',dpi=300,facecolor='white')
    plt.close(fig)

if __name__=='__main__':
    main(Path(sys.argv[1]))
