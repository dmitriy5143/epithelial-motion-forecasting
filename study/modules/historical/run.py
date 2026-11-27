"""Rebuild the displacement, velocity and mechanics comparisons from the packaged numerical inputs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "input"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
OUT = parser.parse_args().output
OUT.mkdir(parents=True, exist_ok=True)


def save(table, name):
    table.to_csv(OUT/f"{name}.csv", index=False, float_format="%.12g")


def gain(reference, method):
    return 100 * (1 - method/reference)


def interval(values, seed):
    v = np.asarray(values, dtype=float)
    indices = np.random.default_rng(seed).integers(len(v), size=(20000, len(v)))
    return np.quantile(v[indices].mean(axis=1), [.025, .975])


def edge_displacements():
    rows = []
    for seed in (7, 42, 123):
        for movie in ("03", "10", "11"):
            ids = None
            for mc in (0, 100000, 200000):
                with np.load(DATA/f"seed{seed}_movie{movie}_mc{mc}.npz") as a:
                    current_ids = a["example_id"]
                    if ids is None:
                        ids = current_ids
                    assert len(set(ids)) == 9000 and np.array_equal(ids, current_ids)
                    obs = a["target"].astype(float)
                    assert np.all(np.isfinite(obs))
                    row = {"recording":movie, "seed":seed, "draw_offset":mc, "windows":len(obs)}
                    for k in ("proposal","validation_selected_selector","ridge_continuous","mean64","oracle64"):
                        row[k] = np.sum((obs-a[k])**2, axis=1).mean()
                    row["random_oracle64"] = np.mean([a[f"random_oracle_mse_{j}"].mean() for j in range(3)])
                    row["directed_energy"] = a["directed_energy"].mean()
                    row["random_energy"] = np.mean([a[f"random_energy_{j}"].mean() for j in range(3)])
                    rows.append(row)
    df = pd.DataFrame(rows)
    save(df, "edge_by_bank_mse_and_energy")
    metrics = ["proposal","validation_selected_selector","ridge_continuous","mean64","oracle64","random_oracle64"]
    film = df.groupby("recording")[metrics + ["directed_energy","random_energy"]].mean()
    film[metrics] = np.sqrt(film[metrics])
    save(film.reset_index(), "edge_by_recording_rmse_and_energy")
    macro = film.mean().rename("macro").rename_axis("method").reset_index()
    save(macro, "edge_macro")
    p = macro.set_index("method").macro
    np.testing.assert_allclose(p[["proposal","oracle64","random_oracle64","directed_energy","random_energy"]],
                               [20.672,5.475,5.573,12.699,12.749],atol=.0006)
    return p


def external_tracks():
    meta = pd.read_csv(DATA/"dcis_recordings.csv")
    with np.load(DATA/"dcis.npz") as a:
        frame = pd.DataFrame({k:a[k] for k in a.files})
    assert not frame.duplicated(["packet","origin_id"]).any()
    keys = ["source_proposal","validation_chosen_continuous","validation_chosen_selector","oracle64_evaluator_only","mean64"]
    scores = keys+["u_es","random_u_es"]
    counts = frame.groupby("packet").size().reindex(meta.packet)
    np.testing.assert_array_equal(counts,meta.n)
    assert len(meta)==234 and meta.groupby("seed").n.sum().eq(8520).all()
    fov = meta.merge(frame.groupby("packet")[scores].mean().reset_index(), on="packet", validate="one_to_one")
    fov = fov.groupby(["repeat","condition","recording"])[scores].mean().reset_index()
    save(fov,"dcis_by_field_mse_and_energy")
    conditions = fov.groupby(["repeat","condition"])[scores].mean()
    held = conditions.groupby("repeat").mean()
    held[keys] = np.sqrt(held[keys])
    held["continuous_gain_pct"] = gain(held.source_proposal, held.validation_chosen_continuous)
    held["snapping_gain_pct"] = gain(held.validation_chosen_continuous,held.validation_chosen_selector)
    save(held.reset_index(),"dcis_by_biological_repeat")
    np.testing.assert_allclose(held.continuous_gain_pct, [24.41208,11.09726], atol=.00002)
    np.testing.assert_allclose(held.snapping_gain_pct,[-2.00590,-1.73277], atol=.00002)
    return held


def field_banks():
    b = pd.read_csv(DATA/"field_banks.csv")
    assert not b.duplicated(["dataset","recording","seed"]).any()
    g = b.groupby(["dataset","recording"])
    assert g.seed.nunique().eq(3).all() and g.n.nunique().eq(1).all()
    keys = ["scalar_rmse","continuous_rmse","dir_oracle_rmse","null_oracle_rmse",
            "corrected_dir_es","original_null_es","corrected_rand_es"]
    movie = g[keys].mean()
    macro = movie.groupby("dataset").mean()
    macro.insert(0,"n_recordings",movie.groupby("dataset").size())
    assert macro.n_recordings.to_dict()=={"Islands":22,"GigaDB":10,"Devany":3,"SSBD265":3}
    for table in (macro,movie):
        denominator = table.scalar_rmse-table.dir_oracle_rmse
        assert (denominator>0).all()
        table["oracle_gain_retained_pct"] = 100*(table.scalar_rmse-table.null_oracle_rmse)/denominator
        table["matched_center_direction_es_gain_pct"] = gain(table.corrected_rand_es, table.corrected_dir_es)
    movie.insert(0,"nodes",g.n.first())
    save(movie.reset_index(),"k64_by_recording")
    save(macro.reset_index(),"k64_by_dataset")


def kinematics():
    with np.load(DATA/"kinematics.npz") as a:
        groups, codes, target = a["recordings"],a["group"],a["target"]
        obs = pd.DataFrame({"recording":groups[codes]})
        assert len(obs)==105890 and np.unique(a["row_index"]).size==len(obs) and len(groups)==22
        names = ("persistence","scalar","spatial")
        for key in names:
            obs[key] = ((target-a[key])**2).mean(axis=1)
    film = np.sqrt(obs.groupby("recording")[list(names)].mean())
    film.insert(0,"nodes",obs.groupby("recording").size())
    save(film.reset_index(),"physics_velocity_by_recording")
    rows = []
    for method, base in [("spatial","persistence"),("scalar","persistence"),("spatial","scalar")]:
        v = gain(film[base], film[method])
        lo,hi = interval(v,11100112)
        rows.append({"method":method, "comparator":base, "mean_paired_gain_pct":v.mean(),
                     "lower_pct":lo,"upper_pct":hi, "n_positive":int((v>0).sum())})
    t = pd.DataFrame(rows)
    save(t,"physics_velocity_contrasts")
    np.testing.assert_allclose(t.iloc[-1][["mean_paired_gain_pct","lower_pct","upper_pct"]].astype(float),
                               [.110093,-.228586,.416445],atol=1e-5)
    return t


def functional():
    obs = pd.read_csv(DATA/"functional_transitions.csv",float_precision="round_trip")
    assert len(obs)==398 and not obs.duplicated(["group","frame"]).any()
    rates=[]
    for group, block in obs.groupby("group"):
        b = block.sort_values("frame")
        before,after = b.common_initial.to_numpy(),b.common_observed.to_numpy()
        np.testing.assert_array_equal(before[1:],after[:-1])
        shifts = range(2,len(b)-1)
        rates.append({"recording":group,"n":len(b),"model_decrease":(b.model_final < b.model_initial).mean(),
                      "observed_decrease":(after<before).mean(),
                      "shifted_decrease":np.mean([(np.roll(after,k)<before).mean() for k in shifts])})
    t = pd.DataFrame(rates)
    save(t,"functional_by_recording")
    diff = t.observed_decrease-t.shifted_decrease
    lo, hi = interval(100*diff,271001)
    macro = pd.DataFrame([{"model_pct":100*t.model_decrease.mean(),"observed_pct":100*t.observed_decrease.mean(),
            "shifted_pct":100*t.shifted_decrease.mean(),"paired_difference_pp":100*diff.mean(),
            "lower_pp":lo,"upper_pp":hi,"transitions":int(t.n.sum()),"recordings":len(t)}])
    np.testing.assert_allclose(macro.iloc[0,:6],[100,52.22278,51.24897,.97381,-2.05118,3.96721],atol=1e-5)
    save(macro,"functional_macro")
    return macro.iloc[0]


def mechanics():
    m = pd.read_csv(DATA/"mechanical_sse.csv")
    g=m.groupby("world")
    assert g.recording.nunique().eq(22).all() and g.n.sum().eq(105890).all()
    assert len(m)==198
    for key in ("base","full"):
        m[key+"_rmse"] = np.sqrt(m[key+"_sse"]/m.n)
    m["paired_gain_pct"] = gain(m.base_rmse,m.full_rmse)
    save(m[["world","recording","n","base_rmse","full_rmse","paired_gain_pct"]],"mechanical_by_recording")
    world=m.groupby("world").paired_gain_pct.agg(["mean","size"]).rename(columns={"mean":"mean_paired_gain_pct","size":"n_recordings"})
    save(world.reset_index(),"mechanical_by_scenario")
    perturb=world.drop("zero").mean_paired_gain_pct
    np.testing.assert_allclose([world.loc["zero","mean_paired_gain_pct"],perturb.min(),perturb.max()],[-.835,-1.009,-.700],atol=.0006)
    return world


def conditional_training():
    data=pd.read_csv(DATA/"training_squared_errors.csv",dtype={"job":str,"held":str})
    assert len(data)==108 and data.n.eq(9000).all()
    assert not data.duplicated(["series","job","held","draw"]).any()
    valid=pd.read_csv(DATA/"training_validation.csv")
    best=valid.sort_values(["validation_loss","candidate"]).groupby(["job","objective"],as_index=False).first()
    assert len(best)==12
    assert set(best.loc[best.objective=="distribution","candidate"])=={"s1.1_t16"}
    assert set(best.loc[best.objective=="continuous","candidate"])=={"point_continuous"}
    methods=["proposal","ridge_continuous","point_continuous","validation_selected_selector"]
    totals=data.groupby(["series","job","held"])[["n"]+methods].sum()
    per_film=np.sqrt(totals[methods].div(totals.n,axis=0))
    per_job=per_film.groupby(["series","job"]).mean()
    effects=pd.DataFrame({k+"_gain_pct":gain(per_job.proposal,per_job[k]) for k in methods[1:]})
    save(per_job.join(effects).reset_index(),"training_and_composition_by_fit")
    long=effects.reset_index().melt(id_vars=["series","job"],var_name="contrast",value_name="gain_pct")
    by=long.groupby(["series","contrast"]).gain_pct
    summary=by.agg(["count","mean","min","max","std"]).rename(columns={"std":"sample_sd","count":"settings"})
    summary["settings_improved"]=by.apply(lambda s:int((s>0).sum()))
    assert summary.settings.eq(6).all()
    np.testing.assert_allclose(summary.loc[("optimization","ridge_continuous_gain_pct"),["mean","min","max"]],
                               [.344499,.117363,.625235],atol=1e-5)
    np.testing.assert_allclose(summary.loc[("optimization","validation_selected_selector_gain_pct"),["mean","min","max"]],
                               [-1.196172,-2.279249,-.546333],atol=1e-5)
    save(summary.reset_index(),"training_and_composition_ranges")


def figures(e, d, v, f, m):
    plt.rcParams.update({"font.size":8,"axes.labelsize":9,"axes.titlesize":10,"axes.titleweight":"bold",
                         "axes.spines.top":False,"axes.spines.right":False,"font.family":"sans-serif"})
    ink, blue, orange, pale = "#24394c","#237c82","#bd643f","#98a8b2"
    fig, (ax,bx)=plt.subplots(1,2,figsize=(7.4,3.6),layout="constrained",width_ratios=[1.15,1])
    labs=["Base forecast","Ensemble mean","Issued selection","Closest · directed","Closest · random angles"]
    vals=e[["proposal","mean64","validation_selected_selector","oracle64","random_oracle64"]]
    y=np.arange(len(labs))
    ax.barh(y,vals,color=[ink,blue,blue,orange,orange],height=.55)
    for y0,x0 in enumerate(vals): ax.text(x0+.3,y0,f"{x0:.2f}",va="center")
    ax.set(yticks=y,yticklabels=labs,xlim=(0,25),xlabel="Hourly endpoint RMSE (native px)")
    ax.invert_yaxis()
    ax.set_title("A   MDCK Edge",loc="left")
    xx=np.arange(2)
    for step,(key,label,col) in enumerate([("source_proposal","Base",ink),("validation_chosen_continuous","Continuous",blue),("validation_chosen_selector","Nearest candidate",orange)]):
        bx.bar(xx+(step-1)*.23,d[key],width=.21,color=col,label=label)
    bx.set(xticks=xx,xticklabels=["Repeat 2","Repeat 3"],ylabel="Endpoint RMSE (native px)",ylim=(0,41))
    bx.set_title("B   Held-out DCIS.COM repeats",loc="left")
    bx.legend(frameon=False,fontsize=8,loc="upper left")
    fig.savefig(OUT/"coverage.png",dpi=300);plt.close(fig)
    fig,(a,b,c)=plt.subplots(1,3,figsize=(7.4,3.6),layout="constrained")
    ix=np.arange(3)
    colors=[ink,blue,orange]
    for i, row in v.iterrows():
        val=row.mean_paired_gain_pct
        a.errorbar(i,val,yerr=[[val-row.lower_pct],[row.upper_pct-val]],fmt="o",color=colors[i],capsize=3)
    a.axhline(0,color=pale,lw=.8)
    a.set(xticks=ix,xticklabels=["Spatial vs.\npersistence","Memory vs.\npersistence","Spatial vs.\nmemory"],ylabel="Recording-mean gain (%)",xlim=(-.5,2.5))
    a.set_title("A   Field forecast",loc="left")
    vals=[f.model_pct,f.observed_pct,f.shifted_pct]
    b.bar(ix,vals,color=[blue,ink,pale],width=.55)
    for i,val in enumerate(vals): b.text(i,val+1,f"{val:.1f}",ha="center")
    b.set(xticks=ix,xticklabels=["Model","Observed","Time-shifted"],ylim=(0,111),ylabel="Transitions with decrease (%)")
    b.set_title("B   Functional",loc="left")
    w=m.mean_paired_gain_pct
    c.scatter([0],w["zero"],color=ink)
    pert=w.drop("zero").sort_values().to_numpy()
    c.scatter(np.linspace(.85,1.15,len(pert)),pert,color=orange,s=22)
    c.axhline(0,color=pale,lw=.8)
    c.set(xticks=[0,1],xticklabels=["Original","Perturbed"],ylabel="Gain with mechanics (%)",xlim=(-.4,1.4),ylim=(-1.12,.10))
    c.set_title("C   Mechanics",loc="left")
    fig.savefig(OUT/"physics.png",dpi=300);plt.close(fig)


if __name__=="__main__":
    edge=edge_displacements()
    dcis=external_tracks()
    field_banks()
    conditional_training()
    velocity=kinematics()
    descent=functional()
    perturbations=mechanics()
    figures(edge,dcis,velocity,descent,perturbations)
