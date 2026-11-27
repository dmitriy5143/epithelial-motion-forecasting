"""Independently check equal-record, equal-experiment summaries and write all focal sign counts."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
from statistics import fmean

POINTS = ['persistence', 'scalar', 'three_bin', 'shrink', 'direct_ridge']
CLOUD = ['dir_oracle_rmse', 'null_oracle_rmse', 'corrected_dir_es', 'corrected_rand_es', 'scalar_dir_es', 'scalar_rand_es']
COMPARISONS = {
    'three_bin_vs_shrink_pct': ('three_bin', 'shrink'),
    'three_bin_vs_scalar_pct': ('three_bin', 'scalar'),
    'shrink_vs_scalar_pct': ('shrink', 'scalar'),
    'ridge_vs_shrink_pct': ('direct_ridge', 'shrink'),
    'three_bin_vs_persistence_pct': ('three_bin', 'persistence'),
    'shrink_vs_persistence_pct': ('shrink', 'persistence'),
    'scalar_vs_persistence_pct': ('scalar', 'persistence'),
    'ridge_vs_persistence_pct': ('direct_ridge', 'persistence'),
}
DIRECTIONAL = {'corrected_direction_gain_pct': ('corrected_dir_es', 'corrected_rand_es'), 'scalar_direction_gain_pct': ('scalar_dir_es', 'scalar_rand_es')}

def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def value(s):
    return float(s) if s not in (None, '') else float('nan')

def change(a, b):
    return 100 * (a / b - 1) if b > 0 else float('nan')

def mean(values):
    good = [x for x in values if math.isfinite(x)]
    return fmean(good) if good else float('nan')

def numeric(r, fields):
    return {k: value(r[k]) for k in fields}

def retain(r):
    den = r['scalar'] - r['dir_oracle_rmse']
    return {'oracle_denominator': den, 'oracle_gain_retained_pct': 100 * (r['scalar'] - r['null_oracle_rmse']) / den if den > 0 else float('nan')}

def equal_observation(a, b):
    assert (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10), (a, b)

def sign(values):
    good = [v for v in values if math.isfinite(v)]
    return dict(positive=sum(v > 0 for v in good), negative=sum(v < 0 for v in good), zero=sum(v == 0 for v in good), unavailable=len(values) - len(good))

def aggregate(rows, key, reported, complete):
    allrows = []
    metrics = POINTS + CLOUD + list(COMPARISONS) + list(DIRECTIONAL) + ['three_bin_minus_shrink']
    groups = {k:list(g) for k,g in itertools.groupby(sorted(rows,key=key), key=key)}
    assert set(groups) == set(reported)
    for k, items in groups.items():
        r = {x:mean(v[x] for v in items) for x in metrics}
        r.update(retain(r))
        r.update(condition=items[0]['condition'], n=sum(v['n'] for v in items),
                 scored_records=sum(v['scored_records'] for v in items), total_records=sum(v['total_records'] for v in items))
        if complete:
            r.update(n_groups=len(items), n_groups_with_scores=sum(v['n'] > 0 for v in items))
        else:
            r['analysis_group'] = k[1]
        for name in r.keys() & reported[k].keys() - {'condition','analysis_group'}:
            equal_observation(r[name], value(reported[k][name]))
        allrows.append(r)
    return allrows

def main(folder, dest):
    pts = [r for r in read(folder/'points.csv') if r['scope'] == 'primary']
    seeds = {}
    for r in read(folder/'bank_seeds.csv'):
        seeds.setdefault(r['recording'], []).append(r)
    actual = {r['recording']:r for r in read(folder/'bank_recordings.csv')}
    assert {r['recording'] for r in pts} == set(seeds) == set(actual)
    records=[]
    for row in pts:
        name=row['recording']
        b=seeds[name]
        assert {q['seed'] for q in b} == {'194711','194717','194719'} and len(b) == 3
        r = numeric(row, POINTS)
        r.update({k:mean(value(q[k]) for q in b) for k in CLOUD})
        r.update({k:change(r[a],r[b]) for k,(a,b) in COMPARISONS.items()})
        r.update({k:-change(r[a],r[b]) for k,(a,b) in DIRECTIONAL.items()})
        r.update(retain(r))
        r.update(recording=name, condition=row['condition'], analysis_group=row['analysis_group'], n=int(row['n']),
                 scored_records=int(int(row['n'])>0), total_records=1, three_bin_minus_shrink=r['three_bin']-r['shrink'])
        for q in (row,actual[name]):
            for k in set(r) & set(q) - {'recording','condition','analysis_group'}:
                equal_observation(r[k], value(q[k]))
        records.append(r)
    gkey=lambda r:(r['condition'],r['analysis_group'])
    ckey=lambda r:r['condition']
    groups=aggregate(records,gkey,{gkey(r):r for r in read(folder/'groups.csv')},False)
    conditions=aggregate(groups,ckey,{ckey(r):r for r in read(folder/'conditions.csv')},True)
    for c in conditions:
        for level, collection in [('groups',groups),('records',records)]:
            subset=[r for r in collection if ckey(r)==ckey(c)]
            c['signs_'+level] = {k:sign([r[k] for r in subset]) for k in list(COMPARISONS)+list(DIRECTIONAL)+['oracle_denominator']}
    def to_json(r):
        return {k:(None if isinstance(v,float) and math.isnan(v) else v) for k,v in r.items()}
    dest.write_text(json.dumps({k:[to_json(row) for row in table] for k,table in [('conditions',conditions),('groups',groups),('records',records)]}, indent=2, allow_nan=False)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('scores',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();main(args.scores,args.output)
