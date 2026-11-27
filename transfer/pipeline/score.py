"""Apply source-only point predictors and candidate banks to time-ordered velocity fields."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from frozen import MODELS, SEEDS, external_predictions, fair_dispersion, rng_key, zvec

HERE = Path(__file__).resolve().parent
BANK = ("dir_oracle_rmse", "null_oracle_rmse", "corrected_dir_es", "corrected_rand_es", "scalar_dir_es", "scalar_rand_es")
COLUMNS = ("recording", "condition", "acquisition_date", "culture_id", "analysis_group", "measurement")
SCOPES = ("primary", "uncapped", "stable_three_frames", "away_from_ncc_limit")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def draw_banks(name, frame, bins, direction, shift, pools):
    key = rng_key(f"{name}/{frame}")
    for seed in SEEDS:
        draw, angles = [np.random.default_rng(s) for s in np.random.SeedSequence([seed, key]).spawn(2)]
        bank = np.empty((len(direction), 64), complex)
        for b, pool in enumerate(pools):
            keep = bins == b
            bank[keep] = pool[draw.integers(len(pool), size=(keep.sum(), 64))] * direction[keep, None]
        phasor = np.exp(1j * angles.uniform(0, 2*np.pi, bank.shape))
        angular = abs(bank) * phasor
        centered = bank - shift[:, None]
        zeros = abs(bank) == 0
        if zeros.any():
            spare = np.random.default_rng(np.random.SeedSequence([seed, key, 251]))
            phasor[zeros] = np.exp(1j * spare.uniform(0, 2*np.pi, zeros.sum()))
        yield bank, angular, centered, abs(centered)*phasor


def bank_losses(realization, residual, shift, observed):
    bank, angular, centered, randomized = (z[observed] for z in realization)
    delta = residual[observed, None]
    moved = (residual[observed] - shift[observed])[:, None]
    distance = abs(bank - delta)
    random_distance = abs(angular - delta)
    dc = fair_dispersion(centered)
    dr = fair_dispersion(randomized)
    return np.sum([
        distance.min(axis=1)**2 / 2, random_distance.min(axis=1)**2 / 2,
        distance.mean(axis=1)-dc, abs(randomized-moved).mean(axis=1)-dr,
        abs(centered-delta).mean(axis=1)-dc, abs(randomized-delta).mean(axis=1)-dr
    ], axis=1)


def subset(eligible, recording, frame):
    if len(eligible) <= 128:
        return np.arange(len(eligible))
    rng = np.random.default_rng(np.random.SeedSequence([rng_key(recording), frame, 261126]))
    return np.sort(rng.choice(len(eligible), 128, replace=False))


def ratio(a, b):
    return 100*(a/b - 1) if b > 0 else np.nan


def bank_extras(values, scalar):
    source_gain = scalar - values["dir_oracle_rmse"]
    return dict(scalar_rmse=scalar, oracle_denominator=source_gain,
                oracle_gain_retained_pct=100*(scalar-values["null_oracle_rmse"])/source_gain if source_gain>0 else np.nan,
                corrected_direction_gain_pct=-ratio(values["corrected_dir_es"],values["corrected_rand_es"]),
                scalar_direction_gain_pct=-ratio(values["scalar_dir_es"],values["scalar_rand_es"]))


def score_record(meta, model, controls, pools):
    key = {k:meta[k] for k in COLUMNS}
    name = meta['recording']
    with np.load(meta['path'], allow_pickle=False) as f:
        field = f['velocity'].astype(np.float64)
        mask = f['issue_mask']
        times, px = f['times_min'], f['pixel_xy_um']
        assert field.ndim==4 and field.shape[-1]==2
        n, ny, nx, _ = field.shape
        assert mask.shape==(n+1,ny,nx) and mask.dtype==bool
        assert len(f['x_px'])==nx and len(f['y_px'])==ny
        assert times.shape==(n+1,) and px.shape==(2,) and np.isfinite(px).all() and np.all(px>0)
        assert n>=4 and np.isfinite(times).all() and np.all(np.diff(times)>0)
        assert not np.isinf(field).any()
        radius=float(f['search_radius_px']) if 'search_radius_px' in f else np.nan
        if str(meta.get('search_radius_px','')).strip():
            declared=float(meta['search_radius_px'])
            assert np.isnan(radius) or np.isclose(radius,declared)
            radius=declared
    v=zvec(field).reshape(n,-1)
    mask=mask.reshape(n+1,-1)
    counts=dict.fromkeys(SCOPES,0)
    sums={s:np.zeros(5) for s in SCOPES}
    banks=np.zeros((3,6))
    audits=[]
    for j in range(3,n+1):
        available=mask[j]&np.isfinite(v[j-1])&np.isfinite(v[j-2])
        ids=np.flatnonzero(available)
        ix=subset(ids,name,j)
        rec=dict(**key,frame=j,terminal=(j==n),eligible=len(ids),issued=len(ix),observed=0,prior_limit=0)
        if len(ids):
            last,prev=v[j-1,ids],v[j-2,ids]
            predictions,bins,orientation,shift=external_predictions(last,last-prev,model,controls)
            chosen=np.zeros(len(ids),bool)
            chosen[ix]=True
            scopes={'primary':chosen,'uncapped':np.ones(len(ids),bool),
                    'stable_three_frames':chosen&mask[j-2,ids]&mask[j-1,ids]}
            if np.isfinite(radius):
                d1=last*(times[j]-times[j-1])
                d2=prev*(times[j-1]-times[j-2])
                amplitude=np.maximum.reduce((abs(d1.real)/px[0],abs(d1.imag)/px[1],abs(d2.real)/px[0],abs(d2.imag)/px[1]))
                scopes['away_from_ncc_limit']=chosen&(amplitude<radius-1e-4)
                rec['prior_limit']=int(len(ix)-scopes['away_from_ncc_limit'].sum())
            # Draw the entire issue-time bank before opening the outcome, even if some labels are absent.
            issued_banks=list(draw_banks(name,j,bins[ix],orientation[ix],shift[ix],pools))
            if j<n:
                truth=v[j,ids]
                observed=np.isfinite(truth)
                rec['observed']=int(observed[ix].sum())
                errors=abs(predictions-truth[:,None])**2 / 2
                for s,keep in scopes.items():
                    use=keep&observed
                    counts[s]+=int(use.sum())
                    sums[s]+=errors[use].sum(0)
                if rec['observed']:
                    residual=truth[ix]-predictions[ix,1]
                    for i,bank in enumerate(issued_banks):
                        banks[i]+=bank_losses(bank,residual,shift[ix],observed[ix])
        audits.append(rec)
    points=[]
    for scope,nq in counts.items():
        rmse=np.sqrt(sums[scope]/nq) if nq else np.full(5,np.nan)
        z=dict(zip(MODELS,rmse,strict=True))
        points.append(dict(**key,scope=scope,n=nq,**z,best=MODELS[int(np.argmin(rmse))] if nq else '',
                           three_bin_minus_shrink=z['three_bin']-z['shrink'],
                           three_bin_vs_shrink_pct=ratio(z['three_bin'],z['shrink']),
                           three_bin_vs_scalar_pct=ratio(z['three_bin'],z['scalar']),
                           shrink_vs_scalar_pct=ratio(z['shrink'],z['scalar']),
                           ridge_vs_shrink_pct=ratio(z['direct_ridge'],z['shrink'])))
    primary=points[0]
    by_seed=[]
    for i,seed in enumerate(SEEDS):
        vals=banks[i]/primary['n'] if primary['n'] else np.full(6,np.nan)
        vals[:2]=np.sqrt(vals[:2])
        z=dict(zip(BANK,vals,strict=True))
        by_seed.append(dict(**key,seed=seed,n=primary['n'],**z,**bank_extras(z,primary['scalar'])))
    avg={x:np.mean([q[x] for q in by_seed]) for x in BANK}
    active=audits[:-1]
    issued=sum(r['issued'] for r in active)
    present=sum(r['observed'] for r in active)
    scored=sum(r['observed']>0 for r in active)
    limits=sum(r['prior_limit'] for r in active)/issued if issued and np.isfinite(radius) else np.nan
    qa=dict(**key,active_intervals=len(active),active_intervals_with_issue=sum(r['issued']>0 for r in active),
            scored_intervals=scored,issued=issued,issued_terminal=audits[-1]['issued'],scored=present,missing=issued-present,
            past_limit_fraction=limits,majority_past_at_limit=bool(np.isfinite(limits) and limits>=.5),
            majority_no_issues=sum(r['issued']==0 for r in active)>len(active)/2,
            min_dt_min=np.diff(times).min(),median_dt_min=np.median(np.diff(times)),max_dt_min=np.diff(times).max())
    return points,by_seed,dict(**key,n=primary['n'],**avg,**bank_extras(avg,primary['scalar'])),audits,qa


def main(roster,out):
    with (HERE/'inputs/scalar.json').open() as f: model=json.load(f)
    with (HERE/'inputs/controls.json').open() as f: controls=json.load(f)
    with np.load(HERE/'inputs/donors.npz') as z: pools=[zvec(z[f'bin{i}']) for i in range(3)]
    meta=pd.read_csv(roster,dtype=str,keep_default_na=False)
    assert set((*COLUMNS,'path')).issubset(meta.columns) and len(meta)>0 and meta['recording'].is_unique
    for c in COLUMNS:
        assert meta[c].str.strip().ne('').all(),f'Missing roster field {c}'
    p,b,m,t,q=[],[],[],[],[]
    field_hashes={}
    for record in meta.to_dict('records'):
        record['path']=(roster.parent/record['path']).resolve()
        field_hashes[record['recording']]=sha(record['path'])
        points,seeds,means,frames,qa=score_record(record,model,controls,pools)
        p.extend(points); b.extend(seeds); m.append(means); t.extend(frames); q.append(qa)
    point=pd.DataFrame(p); bank=pd.DataFrame(m)
    primary=point[point.scope=='primary'].merge(bank,on=[*COLUMNS,'n'],validate='one_to_one')
    metrics=[*MODELS,'three_bin_minus_shrink','three_bin_vs_shrink_pct','three_bin_vs_scalar_pct','shrink_vs_scalar_pct','ridge_vs_shrink_pct',*BANK,'corrected_direction_gain_pct','scalar_direction_gain_pct']
    def aggregate(df, keys, units):
        grp=df.groupby(keys,dropna=False)
        g=grp[metrics].mean()
        g['scored_records']=grp['n'].apply(lambda v:int((v>0).sum())) if units=='records' else grp['scored_records'].sum()
        g['total_records']=grp.size() if units=='records' else grp['total_records'].sum()
        if units=='groups':
            g['n_groups']=grp.size()
            g['n_groups_with_scores']=grp['scored_records'].apply(lambda x:int((x>0).sum()))
        g['n']=grp['n'].sum()
        den=g['scalar']-g['dir_oracle_rmse']
        g['oracle_denominator']=den
        g['oracle_gain_retained_pct']=(100*(g['scalar']-g['null_oracle_rmse'])/den).where(den>0)
        return g.reset_index()
    groups=aggregate(primary,['condition','analysis_group'],'records')
    cond=aggregate(groups,['condition'],'groups')
    outputs={'points':point,'bank_seeds':pd.DataFrame(b),'bank_recordings':bank,'intervals':pd.DataFrame(t),
             'support':pd.DataFrame(q),'groups':groups,'conditions':cond}
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists(): raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/'out';stage.mkdir()
        for filename,df in outputs.items():df.to_csv(stage/(filename+'.csv'),index=False)
        (stage/'inputs.json').write_text(json.dumps({'roster_sha256':sha(roster),'fields_sha256':field_hashes,
                            'source_parameters_sha256':{p.name:sha(p) for p in sorted((HERE/'inputs').iterdir())}},indent=2)+'\n')
        stage.rename(out)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roster',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args();main(args.roster.resolve(),args.out.resolve())
