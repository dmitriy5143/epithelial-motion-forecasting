"""Recalculate the main figure panels and Table 1 from the supporting data."""

import argparse
import hashlib
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from support_data.generator_comparison import TABLE_KEYS, calculate as score_generators


def compare(calculated, reported):
    np.testing.assert_allclose(calculated, reported, rtol=1e-9, atol=3e-8)


def read_tables(archive):
    with ZipFile(archive) as bundle:
        members = bundle.namelist()
        if len(set(members)) != len(members):
            raise ValueError("Duplicate archive members")
        digests = dict(line.split("  ", 1)[::-1] for line in
                       bundle.read("SHA256SUMS.txt").decode().splitlines())
        if set(digests) != set(members) - {"SHA256SUMS.txt"}:
            raise ValueError("Incomplete checksum manifest")
        for member, expected in digests.items():
            if hashlib.sha256(bundle.read(member)).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {member}")
        units = pd.read_csv(bundle.open("columns.csv")).set_index("column", verify_integrity=True).unit
        expected_units = {
            "movie pixels": ["rmse", "mae", "rms", "nuclear_energy", "phase_energy",
                             "nuclear_nearest_rmse", "phase_nearest_rmse"],
            "movie pixels squared": ["mse", "mean_mse", "paired_mse", "wrong_mse",
                                    "nuclear_min_sq", "phase_min_sq"],
        }
        for unit, names in expected_units.items():
            if not units.loc[names].eq(unit).all():
                raise ValueError(f"Incorrect Tlili endpoint units for {unit}")
        guide = bundle.read("tlili/Guide.txt").decode()
        for scale, value in [("width", 3.831), ("registered", 3.817)]:
            measurement = re.search(rf"{scale} \(([0-9.]+) µm/px\)", guide)
            if measurement is None or float(measurement[1]) != value:
                raise ValueError(f"Incorrect Tlili {scale} scale calibration")
        index = pd.read_csv(bundle.open("files.csv"))
        frames = {}
        for row in index.itertuples():
            frame = pd.read_csv(bundle.open(row.file),
                                dtype={"film": str, "recording": str})
            key = Path(row.file).stem
            if key in frames:
                raise ValueError(f"Duplicate analytical table name: {key}")
            if row.file.startswith(("controls/", "generators/")):
                missing = set(frame.columns) - set(units.index)
                if missing:
                    raise ValueError(f"Missing column definitions for {row.file}: {sorted(missing)}")
            if len(frame) != row.rows:
                raise ValueError(f"Incorrect row count for {row.file}")
            frames[key] = frame
        return frames


def check_cell_forecasts(tables):
    edge = tables["Fig1A"].set_index("method")
    compare(tables["edge_movies"][edge.index].mean(), edge.endpoint_rmse_px)
    energy = tables["edge_energy_scores"].set_index("method")
    compare(tables["edge_movies"][energy.index].mean(), energy.fair_energy_px)
    dcis = tables["Fig1B"].set_index("repeat")
    columns = ["source_proposal", "validation_chosen_continuous", "validation_chosen_selector"]
    field_mse = tables["dcis_fields"].groupby(["repeat", "condition"])[columns].mean()
    compare(np.sqrt(field_mse.groupby("repeat").mean()), dcis.loc[sorted(dcis.index), columns])


def check_supplementary_controls(tables):
    edge = tables["edge_endpoint"].pivot(index="recording", columns="method", values="endpoint_rmse_px")
    films = edge.loc[["03", "10", "11"]]
    compare(films.mean(), edge.loc["equal_movie_mean"])
    compare(films.proposal, tables["edge_movies"].set_index("recording").loc[films.index, "proposal"])
    if not films[["hour", "half_hour", "last", "zero"]].gt(films.proposal, axis=0).all().all():
        raise ValueError("The four kinematic control comparisons on MDCK Edge changed.")
    tlili = tables["tlili_endpoint"].rename(columns={"method": "model", "endpoint_rmse_px": "rmse"})
    same_panel(tlili, tables["Fig5A"], ["observer", "model"], ["origins", "rmse"])
    gaussian = tables["gaussian_spread"].set_index("candidate_sd", verify_integrity=True).sort_index()
    compare(gaussian.index, [1.0, 1.25])
    compare(gaussian.ensemble_size, 64)
    compare(gaussian.population_energy, np.sqrt(np.pi / 2 * (1 + gaussian.index ** 2))
            - np.sqrt(np.pi) / 2 * gaussian.index)
    compare(gaussian.nearest_mse.round(4), [0.1313, 0.1154])
    trend = tables["functional_trend"].set_index(
        ["time_correlation", "shared_covariance_weight"], verify_integrity=True).sort_index()
    expected_index = pd.MultiIndex.from_product([[0., .8], [0., .5, .9]], names=trend.index.names)
    pd.testing.assert_index_equal(trend.index, expected_index)
    compare(trend.reference_draws, 9999)
    compare(trend.observed_decrease_frequency * 100, tables["Fig2B"].iloc[0].observed_pct)
    compare([trend.conditional_p.min(), trend.conditional_p.max()], [0.3419, 0.6344])


def interval(values, seed):
    values = np.asarray(values)
    indices = np.random.default_rng(seed).integers(len(values), size=(20000, len(values)))
    return np.quantile(values[indices].mean(axis=1), [.025, .975])


def check_generators(tables):
    # Compare every released row with the public example-level inputs. Duplicates,
    # missing strata and reordered labels fail independently of the numerical tolerances.
    expected = score_generators()
    for name, reference in expected.items():
        keys = TABLE_KEYS[name]
        observed = tables[name].set_index(keys, verify_integrity=True).sort_index()
        reference = reference.set_index(keys, verify_integrity=True).sort_index()
        pd.testing.assert_index_equal(observed.index, reference.index)
        pd.testing.assert_index_equal(observed.columns, reference.columns)
        np.testing.assert_allclose(observed, reference, rtol=1e-12, atol=1e-12)

    diffusion = tables["generator_recordings"].query("generator == 'diffusion'").set_index("recording")
    original = tables["edge_movies"].set_index("recording").loc[diffusion.index]
    for statistic, column in [("proposal_rmse_px", "proposal"),
                               ("selected_rmse_px", "validation_selected_selector"),
                               ("nearest_rmse_px", "oracle64"),
                               ("ensemble_mean_rmse_px", "mean64"),
                               ("fair_energy_px", "directed_energy")]:
        compare(diffusion[statistic], original[column])


def check_spatial_models(tables):
    islands = tables["island_velocity"]
    for table in ["Fig2A", "smoothing_comparisons"]:
        for row in tables[table].itertuples():
            gains = 100 * (1 - islands[row.method] / islands[row.comparator])
            compare([gains.mean(), *interval(gains, 11100112), (gains > 0).sum()],
                    [row.mean_paired_gain_pct, row.lower_pct, row.upper_pct, row.n_positive])
    transitions = tables["functional_transitions"]
    fractions = []
    for _, tissue in transitions.groupby("group"):
        tissue = tissue.sort_values("frame")
        initial = tissue.common_initial.to_numpy()
        observed = tissue.common_observed.to_numpy()
        shifted = [np.mean(np.roll(observed, lag) < initial)
                   for lag in range(2, len(tissue) - 1)]
        fractions.append([(tissue.model_final < tissue.model_initial).mean(),
                          (observed < initial).mean(), np.mean(shifted)])
    percentages = 100 * np.array(fractions)
    difference = percentages[:, 1] - percentages[:, 2]
    row = tables["Fig2B"].iloc[0]
    compare([*percentages.mean(axis=0), difference.mean(), *interval(difference, 271001),
             len(transitions), len(fractions)],
            [row.model_pct, row.observed_pct, row.shifted_pct, row.paired_difference_pp,
             row.lower_pp, row.upper_pp, row.transitions, row.recordings])


def check_archived_directions(tables):
    runs = tables["historical_ensemble_runs"]
    if runs.duplicated(["dataset", "recording", "seed"]).any():
        raise ValueError("Duplicate dataset, recording and seed in archived control")
    by_record = runs.groupby(["dataset", "recording"])
    if not by_record.seed.nunique().eq(3).all() or not by_record.n.nunique().eq(1).all():
        raise ValueError("Each recording must have three seeds on the same observation count")
    errors = ["scalar_rmse", "dir_oracle_rmse", "null_oracle_rmse"]
    records = by_record[errors].mean()
    archives = records.groupby("dataset").mean()
    reported_records = tables["historical_ensemble_recordings"].set_index(["dataset", "recording"])
    reported_archives = tables["historical_direction_control"].set_index("dataset")
    for frame, reported in ((records, reported_records), (archives, reported_archives)):
        if not frame.index.sort_values().equals(reported.index.sort_values()):
            raise ValueError("Archived rotation-control groups do not match")
        denominator = frame.scalar_rmse - frame.dir_oracle_rmse
        if not (denominator > 0).all():
            raise ValueError("Undefined fraction of the gain retained")
        retained = 100 * (frame.scalar_rmse - frame.null_oracle_rmse) / denominator
        compare(frame, reported.loc[frame.index, errors])
        compare(retained, reported.loc[frame.index, "oracle_gain_retained_pct"])
    compare(by_record.n.first(), reported_records.loc[records.index, "n"])
    counts = records.groupby("dataset").size()
    compare(counts, reported_archives.loc[counts.index, "n_recordings"])
    expected = {"Devany": (3, 96.79), "GigaDB": (10, 95.75), "Islands": (22, 95.48),
                "SSBD265": (3, 99.66)}
    if set(expected) != set(archives.index):
        raise ValueError("Unexpected archival datasets")
    for dataset, (record_count, retained_rounded) in expected.items():
        compare(counts[dataset], record_count)
        compare(round(reported_archives.loc[dataset, "oracle_gain_retained_pct"], 2), retained_rounded)


MODELS = ["persistence", "scalar", "three_bin", "shrink", "direct_ridge"]


def check_external_forecasts(tables):
    summary = tables["Fig3"].set_index(["study", "condition"])
    records = tables["external_recordings"]
    columns = MODELS + ["dir_oracle_rmse", "null_oracle_rmse", "corrected_dir_es",
                        "corrected_rand_es", "scalar_dir_es", "scalar_rand_es",
                        "corrected_direction_gain_pct", "scalar_direction_gain_pct"]
    blocks = records.groupby(["study", "condition", "analysis_group"])[columns].mean()
    means = blocks.groupby(["study", "condition"]).mean()
    means["oracle_gain_retained_pct"] = (
        100 * (means.scalar - means.null_oracle_rmse) / (means.scalar - means.dir_oracle_rmse))
    compare(means, summary.loc[means.index, means.columns])
    effects = []
    for centre in ("scalar", "corrected"):
        direction = records[f"{centre}_dir_es"]
        random = records[f"{centre}_rand_es"]
        gain = 100 * (1 - direction / random)
        compare(gain, records[f"{centre}_direction_gain_pct"])
        effects.append(gain.rename(centre))
    heinrich = records.study == "Heinrich"
    local = records.loc[heinrich]
    retention = 100 * (local.scalar - local.null_oracle_rmse) / (local.scalar - local.dir_oracle_rmse)
    compare(retention, local.oracle_gain_retained_pct)
    compare(np.round([retention.min(), retention.max()], 2), [92.59, 102.70])
    tissue_effects = pd.concat([records[["condition", "analysis_group"]], *effects], axis=1)
    by_block = tissue_effects[heinrich].groupby(["condition", "analysis_group"]).mean()
    for size, expected in {"small": (1, 6, 5), "large": (0, 6, 6)}.items():
        group = by_block.loc[size]
        positive_scalar = group.scalar > 0
        positive_corrected = group.corrected > 0
        switches = (group.scalar * group.corrected < 0).sum()
        compare([len(group), positive_scalar.sum(), positive_corrected.sum(), switches],
                [6, *expected])
    intervals = tables["external_intervals"]
    counts = intervals[~intervals.terminal].groupby("study")["observed"].sum()
    compare(counts, summary.groupby("study").n.sum().loc[counts.index])


def check_traction(tables):
    registered = tables["traction_recordings"].copy()
    registered["dataset"] = registered.dataset.str.capitalize()
    mean = registered.groupby(["dataset", "model"]).matched.mean()
    compare(mean, tables["Fig4A"].set_index(["dataset", "model"]).loc[mean.index, "mean"])
    aligned_gain = registered.matched - registered[["rot90", "rot180", "rot270"]].mean(axis=1)
    by_recording_group = aligned_gain.groupby([registered.dataset, registered.model]).mean()
    compare(by_recording_group.loc[[("Source", "three_bin"), ("Bera", "three_bin"),
                                    ("Bera", "direct_ridge")]].round(5), [0.02318, -0.00681, 0.01619])
    mechanical = tables["mechanical_recordings"].copy()
    mechanical["increase"] = 100 * (mechanical.full_rmse / mechanical.base_rmse - 1)
    increase = mechanical.groupby("world").increase.mean()
    compare(increase, tables["Fig4B"].set_index("world").loc[increase.index, "rmse_increase_pct"])
    tissue_medians = tables["traction_frames"].groupby(["world", "recording"]).matched.median()
    means = tissue_medians.groupby("world").mean()
    displayed = tables["Fig4C"].set_index("world")
    compare(means.loc[displayed.index], displayed["mean"])


TLILI_CONTROLS = ['hour', 'half_hour', 'zero', 'last']
TLILI_MODELS = TLILI_CONTROLS + ['ridge', 'point_mlp', 'selected', 'mean64', 'proposal']
TLILI_KEYS = ['scope', 'observer', 'model']
TLILI_VALUES = ['origins', 'evaluations', 'mse', 'rmse', 'mae']


def same_panel(calculated, reported, keys, values, *, atol=3e-8):
    calculated = calculated.set_index(keys, verify_integrity=True).sort_index()
    reported = reported.set_index(keys, verify_integrity=True).sort_index()
    if not calculated.index.equals(reported.index):
        raise ValueError(f'Unexpected panel entries for {keys}')
    np.testing.assert_allclose(calculated[values], reported[values], rtol=1e-9, atol=atol)


def pool_tlili(losses, keys):
    """Pool per-group losses before taking the square root, retaining repeated forecast draws."""
    totals = losses.assign(mse_sum=losses.mse * losses.evaluations,
                           mae_sum=losses.mae * losses.evaluations)
    sums = totals.groupby(keys)[['origins', 'evaluations', 'mse_sum', 'mae_sum']].sum()
    sums['mse'] = sums.mse_sum / sums.evaluations
    sums['rmse'] = np.sqrt(sums.mse)
    sums['mae'] = sums.mae_sum / sums.evaluations
    return sums.reset_index()


def check_tlili(tables):
    flow = tables['tlili_flow']
    grid = pd.MultiIndex.from_product([['all_controls', 'coverage_sample'], range(6,151,6)])
    observed = flow.set_index(['cohort','frame'], verify_integrity=True).sort_index()
    if not observed.index.equals(grid):
        raise ValueError('Missing or duplicated Tlili issue times.')
    if not ((flow.both <= flow.phase_survives) & (flow.both <= flow.nuclear_survives)
            & (flow.phase_survives <= flow.matched) & (flow.nuclear_survives <= flow.matched)
            & (flow.matched <= flow.issued)).all():
        raise ValueError('Impossible paired-channel attrition.')
    totals = flow[flow.frame <= 144].groupby('cohort')[['issued','matched','both']].sum()
    compare(totals.loc[['all_controls','coverage_sample']], [[85762,67993,48592],[1536,1229,868]])
    frames = tables['tlili_by_frame'].rename(columns={'sample':'frame'}).copy()
    frames.set_index(['frame', *TLILI_KEYS], verify_integrity=True)
    expected = {(scope, observer, method, frame) for scope, methods in
                [('all_controls',TLILI_CONTROLS),('coverage_sample',TLILI_MODELS)]
                for observer in ('phase','nuclear') for method in methods for frame in range(6,145,6)}
    if set(frames[[*TLILI_KEYS,'frame']].itertuples(index=False,name=None)) != expected:
        raise ValueError('The primary per-time model panel is incomplete.')
    sizes = observed.both.reindex(pd.MultiIndex.from_frame(frames[['scope','frame']]))
    compare(frames.origins, sizes)
    compare(frames.evaluations, frames.origins * np.where(frames.scope=='coverage_sample',9,1))
    compare(frames.rmse**2, frames.mse)
    if (frames.mae < 0).any() or (frames.mae > frames.rmse + 1e-10).any():
        raise ValueError('Inconsistent per-time endpoint distances.')

    points = tables['tlili_point']
    primary = points[(points['sample']=='primary') & (points.variant=='primary')]
    all_scores = pool_tlili(frames, TLILI_KEYS)
    all_scores['rank'] = all_scores.groupby(['scope','observer']).rmse.rank(method='min')
    values = TLILI_VALUES + ['rank']
    same_panel(all_scores, primary, TLILI_KEYS, values)
    full_panel = all_scores[all_scores.scope=='coverage_sample']
    panel_a = tables['Fig5A']
    panel_b = tables['Fig5B']
    if not ((panel_a['sample']=='primary') & (panel_a.variant=='primary')).all() or not (panel_b.variant=='primary').all():
        raise ValueError('Figure 5 uses the primary paired observations.')
    same_panel(full_panel, panel_a, TLILI_KEYS, values)
    last = full_panel[full_panel.model=='last'].set_index('observer')
    compare(last.loc[['phase','nuclear'],'rank'], [5,3])
    compare(all_scores[all_scores.model=='hour']['rank'],1)
    frames['sample'] = 'block_' + (((frames.frame//6-1)//5)+1).astype(str)
    block_keys = ['sample', *TLILI_KEYS]
    blocks = pool_tlili(frames, block_keys)
    blocks['rank'] = blocks.groupby(['sample','scope','observer']).rmse.rank(method='min')
    same_panel(blocks, points[(points.variant=='primary') & points['sample'].str.startswith('block_')], block_keys, values)
    plotted = blocks[(blocks.scope=='coverage_sample') & blocks.model.isin(['hour','half_hour','point_mlp'])]
    same_panel(plotted, panel_b, block_keys, values)
    compare(blocks[blocks.model=='hour']['rank'],1)
    compare(frames.groupby('sample').frame.nunique(),[5,5,5,5,4])
    equal_time = frames.groupby(TLILI_KEYS).agg(mean_mse=('mse','mean'),times=('frame','nunique')).reset_index()
    equal_time['rmse'] = np.sqrt(equal_time.mean_mse)
    same_panel(equal_time,tables['tlili_equal_time'],TLILI_KEYS,['mean_mse','rmse','times'])
    seeds = tables['tlili_by_seed']
    if set(seeds.variant) != {7,42,123}:
        raise ValueError('Unexpected training seeds.')
    for _, subset in seeds.groupby('variant'):
        same_panel(subset.assign(evaluations=subset.evaluations*3),full_panel,TLILI_KEYS,['origins','evaluations'])
    pooled_seeds = pool_tlili(seeds, TLILI_KEYS)
    same_panel(pooled_seeds, full_panel, TLILI_KEYS, ['evaluations','mse','rmse','mae'])

    agreement = tables['tlili_agreement'].query("tracker=='primary' and subset=='primary'").iloc[0]
    compare(agreement.origins,totals.loc['all_controls','both'])
    compare(np.round([agreement.rms,agreement['median'],agreement.p90],3),[1.070,.816,1.626])
    nearby = tables['tlili_nearby_control'].set_index('frame', verify_integrity=True).sort_index()
    compare(nearby.index, range(6,145,6))
    decoy_rmse = np.sqrt(np.average(nearby[['paired_mse','wrong_mse']], weights=nearby.n,axis=0))
    compare(np.round(decoy_rmse,3),[1.063,2.311])
    scale = tables['tlili_scale']
    if set(scale.input_scale) != {'native','width','registered'}:
        raise ValueError('Incomplete input-scale comparison.')
    same_panel(scale[scale.input_scale=='registered'],full_panel,TLILI_KEYS,values)
    controls = full_panel[full_panel.model.isin(TLILI_CONTROLS)]
    for _, group in scale.groupby('input_scale'):
        # All observers report endpoint distances in the same movie pixels.
        same_panel(group[group.model.isin(TLILI_CONTROLS)],controls,TLILI_KEYS,TLILI_VALUES)
    camera = tables['tlili_camera']
    if set(camera.variant) != {0,90,180,270}:
        raise ValueError('Incomplete orientation comparison.')
    # The zero-degree forecast was issued afresh. Model components differed from the
    # original width-scale forecasts by up to 1.4e-6 pixels after coordinate conversion.
    camera_zero = camera[(camera.variant==0) & (camera['sample']=='all')]
    nominal = scale[scale.input_scale=='width']
    same_panel(camera_zero, nominal, TLILI_KEYS, ['origins','evaluations'])
    same_panel(camera_zero, nominal, TLILI_KEYS, ['mse','rmse','mae'], atol=1e-6)
    for _, group in camera[camera['sample']=='all'].groupby('variant'):
        same_panel(group[group.model.isin(TLILI_CONTROLS)],controls,TLILI_KEYS,TLILI_VALUES)
    bank = tables['tlili_bank'].set_index('distribution',verify_integrity=True)
    angles = tables['tlili_angles'].set_index('degrees',verify_integrity=True).sort_index()
    compare(angles.index,range(0,360,30))
    for observer in ['phase','nuclear']:
        compare(bank[observer+'_nearest_rmse']**2,bank[observer+'_min_sq'])
        compare(bank.loc['directed',observer+'_energy'],angles.loc[0,observer])
        if (bank.loc['random_angles',observer+'_nearest_rmse'] >= bank.loc['directed',observer+'_nearest_rmse']
                or bank.loc['random_angles',observer+'_energy'] <= bank.loc['directed',observer+'_energy']):
            raise ValueError('The reported nearest-member and energy-score ordering changed.')
    front_flow = tables['tlili_front_flow'].set_index('depth_band',verify_integrity=True)
    compare(front_flow[['issued','matched','both']].sum(),totals.loc['all_controls'])
    front = tables['tlili_front']
    for label, bands in [('0-25',['[0.0, 25.0)']),('25-50',['[25.0, 50.0)']),('0-50',['[0.0, 25.0)','[25.0, 50.0)'])]:
        rows = front[front['sample']==label]
        expected_size = front_flow.loc[bands,'both'].sum()
        compare(rows.origins, expected_size)
        compare(rows.evaluations,9 * expected_size)
    proximal = front_flow.loc[['[0.0, 25.0)','[25.0, 50.0)']].sum()
    compare([proximal.issued,proximal.both],[3562,946])
    same_panel(pool_tlili(front[front['sample']!='0-50'],TLILI_KEYS),front[front['sample']=='0-50'],TLILI_KEYS,TLILI_VALUES)
    zoom = tables['tlili_zoom']
    zoom_flow = tables['tlili_zoom_flow']
    expected_zoom = pd.MultiIndex.from_product([['excess','green'],[66,72,78,84,90]])
    if not zoom_flow.set_index(['variant','frame'],verify_integrity=True).sort_index().index.equals(expected_zoom):
        raise ValueError('Unexpected zoom support.')
    counts = zoom_flow.groupby('variant')[['in_zoom','all_complete']].sum()
    compare(counts.loc[['green','excess']],[[1512,569],[1512,568]])
    for variant,rows in zoom.groupby('zoom_variant'):
        compare(rows.loc[rows.support=='all','origins'], counts.loc[variant,'all_complete'])
    common = zoom[zoom.support=='common']
    compare(common.origins,430)
    compare(zoom.groupby(['zoom_variant','support','observer']).rmse.rank(method='min'), zoom['rank'])
    compare(common[common.model=='hour']['rank'],1)
    a = common[common.observer!='zoom']
    same_panel(a[a.zoom_variant=='green'],a[a.zoom_variant=='excess'],['observer','model'],['origins','rmse','rank'])


def check_table(tables):
    points = tables["point_recordings"]
    for row in tables["Table1"].to_dict("records"):
        group = points[points.dataset == row["dataset"]]
        if row["recording"] != "all":
            group = group[group.recording == row["recording"]]
        compare(group[MODELS].mean(), [row[model] for model in MODELS])
        compare(len(group), row["n_recordings"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path,
                        default=Path(__file__).with_name("S1_Data.zip"))
    tables = read_tables(parser.parse_args().archive)
    check_cell_forecasts(tables)
    check_spatial_models(tables)
    check_archived_directions(tables)
    check_external_forecasts(tables)
    check_traction(tables)
    check_table(tables)
    check_tlili(tables)
    check_generators(tables)
    check_supplementary_controls(tables)
    print(f"Verified checksums and {len(tables)} indexed tables. Recalculated S1 Data figure sets 1–5 (manuscript Figs 2–6), Table 1, "
          "archived direction controls, Heinrich block-level signs, paired Tlili sensitivities, "
          "the two-generator comparison and the supplementary motion and statistical controls.")
