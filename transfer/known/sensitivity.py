"""Predeclared middle-density subgroup metadata mapping and capped/uncapped point comparison."""
from pathlib import Path
import pandas as pd,numpy as np
root=Path(__file__).resolve().parent
r=pd.read_csv(root/'roster.csv')
p=pd.read_csv(root/'results/points.csv')
a=pd.read_csv(root/'results/bank_recordings.csv')
cols=['persistence','scalar','three_bin','shrink','direct_ridge','three_bin_vs_shrink_pct','shrink_vs_scalar_pct']
q=p.merge(r[['recording','author_middle_density']],on='recording',validate='many_to_one')
groups=q[(q.scope!='away_from_ncc_limit')].groupby(['scope','condition','analysis_group'])[cols].mean()
groups.groupby(['scope','condition']).mean().to_csv(root/'uncapped_sensitivity.csv')
s=q[(q.scope=='primary') & q.author_middle_density].merge(a,on=['recording','condition','analysis_group','n'],validate='one_to_one')
g=s.groupby(['condition','analysis_group'])
m=g[cols+['dir_oracle_rmse','null_oracle_rmse','corrected_direction_gain_pct','scalar_direction_gain_pct']].mean()
m['n_tissues']=g.size();m['n_queries']=g['n'].sum()
m['oracle_gain_retained_pct']=100*(m['scalar']-m['null_oracle_rmse'])/(m['scalar']-m['dir_oracle_rmse'])
m.to_csv(root/'middle_density_groups.csv')
h=m.groupby('condition');z=h.mean();z['n_tissues']=h['n_tissues'].sum();z['n_queries']=h['n_queries'].sum();z['distinct_F_codes']=h.size()
z['oracle_gain_retained_pct']=100*(z['scalar']-z['null_oracle_rmse'])/(z['scalar']-z['dir_oracle_rmse'])
assert (z.n_tissues==16).all() and (z.distinct_F_codes==5).all()
z.to_csv(root/'middle_density_sizes.csv')
print(m[['three_bin_vs_shrink_pct','oracle_gain_retained_pct','corrected_direction_gain_pct']].round(3).to_string())
print(z.round(4).to_string())
print(p.query("scope=='primary'").groupby('condition').three_bin_vs_shrink_pct.agg([lambda a:(a<0).sum(),'count']).to_string())
