"""Paired scoring. All forecasts are read from finalized phase-only releases."""

import itertools

import numpy as np
import pandas as pd

from layout import DATA, WORK

HERE = WORK / "intermediate"
KEY = ["frame", "track_id"]
BASE = ["zero", "last", "hour", "half_hour"]
LEARNED = ["proposal", "ridge", "point_mlp", "mean64", "selected"]


def err(a, b):
    return np.einsum("ij,ij->i", a - b, a - b)


def vec(d, name, suffixes):
    return d[[name + s for s in suffixes]].to_numpy()


def score(d, names, targets, sample, variant, model_scope):
    stats, contrasts = [], []
    for channel in targets:
        target = vec(d, channel, ("_dx", "_dy"))
        losses = {}
        for name in names:
            e = err(vec(d, name, ("_x", "_y")), target)
            losses[name] = e
            stats.append(
                dict(
                    scope=model_scope,
                    sample=sample,
                    variant=variant,
                    observer=channel,
                    model=name,
                    origins=d[KEY].drop_duplicates().shape[0],
                    evaluations=len(e),
                    rmse=np.sqrt(e.mean()),
                    mae=np.sqrt(e).mean(),
                    mse=e.mean(),
                )
            )
        for a, b in itertools.combinations(names, 2):
            contrasts.append(
                dict(
                    scope=model_scope,
                    sample=sample,
                    variant=variant,
                    observer=channel,
                    model_a=a,
                    model_b=b,
                    mse_difference=(losses[a] - losses[b]).mean(),
                )
            )
    return stats, contrasts


def run(model_dir, output):
    output.mkdir(exist_ok=True, parents=True)
    forecast = pd.read_csv(HERE / "origins.csv.gz")
    models = pd.read_csv(model_dir / "issued.csv.gz")
    assert (models.groupby(KEY).size() == 9).all()
    texture = pd.read_csv(DATA / "phase_texture.csv.gz").rename(
        columns={"dx": "texture_dx", "dy": "texture_dy"}
    )
    assert not texture.duplicated(KEY).any()
    frames, stats, contrasts = [], [], []
    panels = {}
    observations = []
    for kind in ("primary", "geometry"):
        pairs = pd.read_csv(HERE / f"paired_{kind}.csv.gz")
        d = forecast.merge(pairs, how="left", on=KEY, validate="one_to_one")
        d["both"] = d.phase_ok.eq(True) & d.nuclear_ok.eq(True)
        d["base"] = d.origin_distance.le(2.5) & d.frame.le(144)
        d["block"] = ((d.frame // 6 - 1) // 5).astype(int) + 1
        panels[kind] = d
        for f, group in d.groupby("frame"):
            paired = group[group.origin_distance.le(2.5)]
            surv = paired[paired.both]
            frames.append(
                dict(
                    tracker=kind,
                    frame=f,
                    issued=len(group),
                    matched=len(paired),
                    phase_survives=int(paired.phase_ok.eq(True).sum()),
                    nuclear_survives=int(paired.nuclear_ok.eq(True).sum()),
                    both=len(surv),
                )
            )
    primary = panels["primary"]
    for kind, d in panels.items():
        base = d.base & d.both
        other = panels["geometry" if kind == "primary" else "primary"]
        intersection = other.loc[other.base & other.both, KEY]
        ix = pd.MultiIndex.from_frame(d[KEY]).isin(
            pd.MultiIndex.from_frame(intersection)
        )
        variants = dict(primary=base, shared_trackers=base & ix)
        if kind == "primary":
            variants.update(
                radius_1p5=base & d.origin_distance.le(1.5),
                radius_3p5=d.frame.le(144) & d.both,
                path_close=base & d.max_separation.le(3),
                alternate_starts=base & ((d.frame // 6) % 2 == 1),
                include_dim=d.origin_distance.le(2.5) & d.both,
                first_8=base & d.frame.le(48),
                last_8=base & d.frame.ge(102),
            )
            for block in range(1, 6):
                variants[f"block_{block}"] = base & (d.block == block)
                variants[f"drop_{block}"] = base & (d.block != block)
        for subset, mask in variants.items():
            obs = d[mask]
            phase = vec(obs, "phase", ("_dx", "_dy"))
            nu = vec(obs, "nuclear", ("_dx", "_dy"))
            norms = np.sqrt(err(phase, nu))
            observations.append(
                dict(
                    tracker=kind,
                    subset=subset,
                    origins=len(obs),
                    rms=np.sqrt(np.mean(norms**2)),
                    median=np.median(norms),
                    p90=np.quantile(norms, 0.9),
                    mean_phase_dx=phase[:, 0].mean(),
                    mean_phase_dy=phase[:, 1].mean(),
                    mean_nuclear_dx=nu[:, 0].mean(),
                    mean_nuclear_dy=nu[:, 1].mean(),
                )
            )
            compare = obs.merge(models, on=KEY, validate="one_to_many")
            for data, names, scope in [
                (obs, BASE, "all_controls"),
                (compare, BASE + LEARNED, "coverage_sample"),
            ]:
                a, b = score(data, names, ["phase", "nuclear"], subset, kind, scope)
                stats.extend(a)
                contrasts.extend(b)
    matched = primary[primary.base]
    primary_obs = matched[matched.both].copy()
    for label, valid in [("phase", "phase_ok"), ("nuclear", "nuclear_ok")]:
        one = matched[matched[valid].eq(True)]
        for data, names, scope in [
            (one, BASE, "all_controls"),
            (one.merge(models, on=KEY), BASE + LEARNED, "coverage_sample"),
        ]:
            a, b = score(
                data, names, [label], "single_observer_support", "primary", scope
            )
            stats.extend(a)
            contrasts.extend(b)
    tight = primary_obs.merge(texture, on=KEY, validate="one_to_one")
    tight = tight[tight.inside.eq(1)]
    for data, names, scope in [
        (tight, BASE, "all_controls"),
        (tight.merge(models, on=KEY), BASE + LEARNED, "coverage_sample"),
    ]:
        a, b = score(
            data,
            names,
            ["texture", "phase", "nuclear"],
            "texture_shared",
            "primary",
            scope,
        )
        stats.extend(a)
        contrasts.extend(b)
    donor = primary_obs.dropna(subset=["wrong_dx", "wrong_dy"])
    ph = vec(donor, "phase", ("_dx", "_dy"))
    ref = vec(donor, "nuclear", ("_dx", "_dy"))
    wrong = vec(donor, "wrong", ("_dx", "_dy"))
    ctrl = pd.DataFrame(
        dict(frame=donor.frame, paired=err(ph, ref), wrong=err(ph, wrong))
    )
    ctrl.groupby("frame").agg(
        n=("paired", "size"), paired_mse=("paired", "mean"), wrong_mse=("wrong", "mean")
    ).to_csv(output / "decoy_by_frame.csv")
    loss_table = pd.DataFrame(stats)
    loss_table["rank"] = loss_table.groupby(
        ["scope", "sample", "variant", "observer"]
    ).rmse.rank(method="min")
    loss_table.to_csv(output / "scores.csv", index=False)
    pd.DataFrame(contrasts).to_csv(output / "contrasts.csv", index=False)
    pd.DataFrame(observations).to_csv(output / "observer_disagreement.csv", index=False)
    pd.DataFrame(frames).to_csv(output / "support_by_frame.csv", index=False)
    attrition = []
    for feature in ["history_path_px", "front_distance"]:
        q = pd.qcut(matched[feature], 4, labels=False, duplicates="drop")
        for level, g in matched.groupby(q):
            attrition.append(
                dict(
                    feature=feature,
                    quartile=level + 1,
                    matched=len(g),
                    both=int(g.both.sum()),
                    retention=g.both.mean(),
                    lo=g[feature].min(),
                    hi=g[feature].max(),
                )
            )
    pd.DataFrame(attrition).to_csv(output / "attrition.csv", index=False)
    k = primary_obs.merge(models, on=KEY)
    seed_stats = []
    for seed, sub in k.groupby("seed"):
        a, _ = score(
            sub,
            BASE + LEARNED,
            ["phase", "nuclear"],
            "primary",
            str(seed),
            "coverage_sample",
        )
        seed_stats.extend(a)
    pd.DataFrame(seed_stats).to_csv(output / "by_seed.csv", index=False)
