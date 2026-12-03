"""Reconstruct Figure 4B's nominal input from archived displacement measurements."""

import argparse
import csv
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from data import load_manifest, load_recording
from features import assemble_feature_matrices, build_island_features
from solver import reconstruct_frame

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import refit


MAP_KEYS = ('tx', 'ty', 'Sxx', 'Syy', 'Sxy')
MATRIX_KEYS = ('kinematic', 'mechanical', 'innovation')


def recording_key(recording):
    return f"{recording['condition']}/{recording['island']}"


def reconstruct_island(arguments):
    source, recording, out, save_maps = arguments
    name = recording_key(recording)
    case = load_recording(source, recording)
    bead = case['bead']
    frames = recording['frames']
    x, y = bead['x'], bead['y']
    if bead['u'].shape != x.shape + (frames,) or bead['v'].shape != bead['u'].shape:
        raise ValueError(f'Unexpected displacement grid or frame count for {name}.')
    if len(case['meshes']) != frames or any('interpolation' not in mesh for mesh in case['meshes']):
        raise ValueError(f'Incomplete finite-element geometry for {name}.')
    maps = {key: np.empty(bead['u'].shape, dtype=np.float64) for key in MAP_KEYS}
    maps.update(x=x, y=y)
    with threadpool_limits(limits=1):
        for frame, mesh in enumerate(case['meshes']):
            actual_points = np.column_stack((x.T[mesh['domain'].T], y.T[mesh['domain'].T])) * 0.66e-6
            np.testing.assert_allclose(actual_points, mesh['points_m'], rtol=0, atol=1e-18,
                                       err_msg=f'Native x,y mesh ordering for {name}, frame {frame}')
            values = reconstruct_frame(bead['u'][..., frame], bead['v'][..., frame],
                                       x, y, mesh['domain'], mesh['triangles'],
                                       interpolation=mesh['interpolation'])
            for key, value in zip(MAP_KEYS, values, strict=True):
                if value.shape != x.shape or not np.isfinite(value).all():
                    raise ValueError(f'Invalid {key} map for {name}, frame {frame}.')
                maps[key][..., frame] = value
        features = build_island_features(recording['condition'], recording['island'],
                                         case['cell'], case['domain'], maps)
    if save_maps:
        maps_dir = out / 'maps'
        maps_dir.mkdir(exist_ok=True)
        np.savez_compressed(maps_dir / (name.replace('/', '-') + '.npz'), **maps)
    print(f'{name}: reconstructed {frames} frames.', flush=True)
    return name, features


def compare_numeric_output(actual, comparison_dir, group_ordinals):
    with np.load(comparison_dir / 'zero.npz', allow_pickle=False) as expected:
        groups = np.load(comparison_dir / 'groups.npy', allow_pickle=False)
        use = np.isin(groups, group_ordinals)
        np.testing.assert_array_equal(actual['groups'], groups[use])
        report = {}
        for key in MATRIX_KEYS:
            original = expected[key][use]
            replay = actual[key]
            if replay.shape != original.shape:
                raise ValueError(f'Feature rows or column order changed for {key}.')
            difference = np.abs(replay.astype(float) - original.astype(float))
            report[key] = dict(exact=bool(np.array_equal(replay, original)),
                               max_abs_difference=float(difference.max()),
                               max_scaled_difference=float(np.max(difference / np.maximum(1, np.abs(original)))),
                               unequal_values=int(np.count_nonzero(difference)))
        return report


def write_rows(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def compare_forecasts(out, output_features, groups, fit_jobs, names):
    rows = list(refit.refit('zero', output_features, groups, names, fit_jobs))
    write_rows(out / 'refit_by_recording.csv', rows)
    expected = {}
    with refit.REFERENCE.open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['world'] == 'zero':
                expected[row['recording']] = row
    discrepancies = []
    for row in rows:
        reference = expected[row['recording']]
        if int(reference['n']) != row['n']:
            raise ValueError(f"Different evaluation support for {row['recording']}.")
        n = row['n']
        for key in ('base_sse', 'full_sse'):
            discrepancies.append(abs(np.sqrt(row[key] / n) - np.sqrt(float(reference[key]) / n)))
    primary = float(np.mean([100 * (np.sqrt(row['full_sse'] / row['base_sse']) - 1) for row in rows]))
    expected_primary = float(np.mean([100 * (np.sqrt(float(row['full_sse']) / float(row['base_sse'])) - 1)
                                     for row in expected.values()]))
    max_rmse_difference = float(max(discrepancies))
    return {'islands': len(rows), 'scalar_fits': 4 * len(rows), 'max_absolute_rmse_difference': max_rmse_difference,
            'absolute_rmse_tolerance': refit.ATOL_RMSE, 'mean_paired_rmse_increase_pct': primary,
            'reference_mean_paired_rmse_increase_pct': expected_primary,
            'pass': max_rmse_difference <= refit.ATOL_RMSE}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True, help='Extracted numerical displacement archive.')
    parser.add_argument('--out', type=Path, required=True, help='New or empty destination directory.')
    parser.add_argument('--recording', action='append', help='Repeat for a pilot with selected condition/island IDs.')
    parser.add_argument('--jobs', type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument('--fit-jobs', type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument('--compare-features', type=Path, help='Optional extracted feature archive from v0.4.2.')
    parser.add_argument('--save-maps', action='store_true', help='Save the five reconstructed maps for each island.')
    args = parser.parse_args()
    if min(args.jobs, args.fit_jobs) < 1:
        parser.error('Process counts must be positive.')
    args.out.mkdir(exist_ok=True, parents=True)
    if any(args.out.iterdir()):
        parser.error('--out must be new or empty.')
    metadata = load_manifest(args.inputs)
    recordings = metadata['recordings']
    known = {recording_key(recording) for recording in recordings}
    choosing = set(args.recording or known)
    if not choosing <= known:
        parser.error(f'Unexpected recording IDs: {sorted(choosing - known)}.')
    selected = [recording for recording in recordings if recording_key(recording) in choosing]
    original = json.loads(refit.MANIFEST.read_text())
    names = original['recordings']
    if set(names) != known or len(recordings) != len(names):
        raise ValueError('The source recording identities do not match Figure 4B.')
    tasks = [(args.inputs, recording, args.out, args.save_maps) for recording in selected]
    if args.jobs == 1:
        components = dict(map(reconstruct_island, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            components = dict(pool.map(reconstruct_island, tasks))
    actual = assemble_feature_matrices(components, names)
    features_file = args.out / 'reconstructed_nominal.npz'
    np.savez_compressed(features_file, **{key: actual[key] for key in MATRIX_KEYS})
    np.save(args.out / 'groups.npy', actual['groups'], allow_pickle=False)
    result = {'recordings': [recording_key(recording) for recording in selected],
              'frames': sum(recording['frames'] for recording in selected),
              'feature_rows': len(actual['groups']), 'feature_sha256': digest(features_file),
              'input_manifest_sha256': digest(args.inputs / 'manifest.json')}
    if args.compare_features:
        result['historical_feature_comparison'] = compare_numeric_output(
            actual, args.compare_features, [recording['ordinal'] for recording in selected])
    if choosing == known:
        if result['frames'] != 570 or result['feature_rows'] != 105890:
            raise ValueError('Full replay did not recover the declared frame and row counts.')
        if digest(args.out / 'groups.npy') != original['sha256']['groups.npy']:
            raise ValueError('The complete reconstruction changed the row split assignments.')
        result['figure_4b'] = compare_forecasts(args.out, features_file, actual['groups'], args.fit_jobs, names)
    (args.out / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
    if 'figure_4b' in result and not result['figure_4b']['pass']:
        raise SystemExit('The reconstructed forecasts exceed the archived RMSE tolerance. See verification.json.')


if __name__ == '__main__':
    main()
