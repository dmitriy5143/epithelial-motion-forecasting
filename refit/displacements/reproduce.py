"""Reproduce the track-only benchmark from the published coordinate archive."""

import argparse
import csv
import hashlib
import json
import urllib.request
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import torch
from scipy.spatial.distance import pdist

from heads import (CANDIDATES, Scaling, fit_diffusion, fit_mixture, keyed_random,
                   sample_diffusion, sample_mixture)


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SOURCE = 'https://zenodo.org/records/4959169/files/MDCK_Edge_XMLs.zip?download=1'


def download_archive(destination, expected_sha):
    """Fetch the published coordinate archive, verifying the file before use."""
    if not destination.exists():
        temporary = destination.with_suffix('.partial')
        try:
            with urllib.request.urlopen(SOURCE, timeout=60) as response, temporary.open('xb') as file:
                while block := response.read(2**20):
                    file.write(block)
            verify_archive(temporary, expected_sha)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def verify_archive(path, expected_sha):
    with path.open('rb') as file:
        if hashlib.file_digest(file, 'sha256').hexdigest() != expected_sha:
            raise ValueError(f'Unexpected SHA-256 for the coordinate archive {path.name}.')


def read_film(archive, film, horizon):
    features, targets, example_ids = [], [], []
    with archive.open(f'short_edge_XMLs/{film}_Tracks.xml') as xml:
        events = ElementTree.iterparse(xml, events=('start', 'end'))
        _, root = next(events)
        if (root.get('spaceUnits'), root.get('timeUnits')) != ('pixel', 'frame'):
            raise ValueError('The source XML does not declare pixel and frame units.')
        track = 0
        width = 2 * horizon + 1
        for event, node in events:
            if event != 'end' or node.tag != 'particle':
                continue
            track += 1
            rows = sorted((int(d.attrib['t']), float(d.attrib['x']), float(d.attrib['y']))
                          for d in node.findall('detection'))
            root.remove(node)
            if len(rows) < width:
                continue
            array = np.asarray(rows, dtype=np.float64)
            steps = np.diff(array[:, 0])
            if not np.isfinite(array).all() or (steps < 1).any():
                raise ValueError(f'Duplicate frame or invalid position in recording {film} track {track}.')
            good = (array[width - 1:, 0] - array[:1 - width, 0]) == width - 1
            if not good.any():
                continue
            offsets = np.flatnonzero(good)
            xy = array[offsets[:, None] + np.arange(width), 1:]
            increments = np.diff(xy[:, :horizon + 1], axis=1).reshape(len(xy), 2 * horizon)
            future = xy[:, -1] - xy[:, horizon]
            frame = array[offsets + horizon, 0].astype(int)
            features.append(increments.astype(np.float32))
            targets.append(future.astype(np.float32))
            example_ids.extend(f'{film}|{track}|{t}' for t in frame)
    if not example_ids:
        raise ValueError(f'No eligible paths in recording {film}.')
    return {'features': np.concatenate(features), 'target_px': np.concatenate(targets),
            'movie': np.full(len(example_ids), film), 'example_id': np.array(example_ids)}


def movie_sample(packet, film, seed, cap):
    rng = keyed_random('source_track_rows', seed, film)
    n = len(packet['movie'])
    indices = np.arange(n) if n <= cap else np.sort(rng.choice(n, cap, replace=False))
    return {key: value[indices] for key, value in packet.items()}


def published_test_rows(packet, film, seed, count, published):
    path = published / f'seed{seed}_movie{film}_mc0.npz'
    with np.load(path, allow_pickle=False) as archive:
        origins, measured = archive['example_id'], archive['target']
    if len(origins) != count or len(set(origins)) != count:
        raise ValueError(f'Unexpected source origin roster in {film}.')
    lookup = {origin: i for i, origin in enumerate(packet['example_id'])}
    indices = np.array([lookup[origin] for origin in origins])
    chosen = {key: value[indices] for key, value in packet.items()}
    np.testing.assert_allclose(chosen['target_px'], measured, rtol=0, atol=1e-3)
    return chosen


def concatenate(packets):
    return {key: np.concatenate([packet[key] for packet in packets]) for key in packets[0]}


def ridge(x, y, penalty):
    center = x.mean(axis=0, dtype=np.float64)
    spread = np.maximum(x.std(axis=0, dtype=np.float64), 1e-6)
    outcome_mean = y.mean(axis=0, dtype=np.float64)
    design = (x - center) / spread
    gram = np.einsum('ni,nj->ij', design, design, optimize=False)
    gram.flat[::gram.shape[0] + 1] += penalty
    right = np.einsum('ni,nk->ik', design, y - outcome_mean, optimize=False)
    coefficients = np.linalg.solve(gram, right)
    if not np.isfinite(coefficients).all():
        raise ValueError('Nonfinite ridge coefficients.')

    def predict(values):
        fitted = np.einsum('ni,ik->nk', (values - center) / spread, coefficients, optimize=False)
        result = (fitted + outcome_mean).astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite ridge forecasts.')
        return result

    return predict


def equal_mov_rmse(predictions, target, movies):
    scores = np.sum((predictions.astype(float) - target.astype(float)) ** 2, axis=1)
    return float(np.mean([np.sqrt(scores[movies == f].mean()) for f in np.unique(movies)]))


def nearest(bank, point):
    distances = np.sum((bank - point[:, None, :]) ** 2, axis=2)
    return bank[np.arange(len(bank)), distances.argmin(axis=1)]


def selector_points(bank, packet, residual_point):
    proposal = packet['proposal_px']
    return {'nearest_start': proposal, 'nearest_mean': bank.mean(axis=1),
            'nearest_residual_ridge': proposal + residual_point(packet['features'])}


def fair_energy(bank, truth):
    distances = np.linalg.norm(bank - truth[:, None], axis=2).mean(axis=1)
    spread = np.array([pdist(row).sum() for row in bank]) / (CANDIDATES * (CANDIDATES - 1))
    return float((distances - spread).mean())


def matched_rotation(bank, start, ids, seed):
    lengths = np.linalg.norm(bank - start[:, None], axis=2)
    angles = np.stack([keyed_random('source_track_angular_control', seed, i).uniform(0, 2 * np.pi, CANDIDATES)
                       for i in ids])
    return start[:, None] + lengths[:, :, None] * np.stack((np.cos(angles), np.sin(angles)), axis=2)


def metrics(family, film, packet, bank, selected, choice, seed):
    start, target = packet['proposal_px'], packet['target_px']
    movie, ids = packet['movie'], packet['example_id']
    shuffled = matched_rotation(bank.astype(float), start, ids, seed)
    return dict(generator=family, movie=film, n_origins=len(target), validation_rule=choice,
                proposal_rmse=equal_mov_rmse(start, target, movie),
                selected_rmse=equal_mov_rmse(selected, target, movie),
                oracle_rmse=equal_mov_rmse(nearest(bank, target), target, movie),
                oracle_random_rmse=equal_mov_rmse(nearest(shuffled, target), target, movie),
                fair_energy=fair_energy(bank.astype(float), target),
                fair_energy_random=fair_energy(shuffled, target))


def fit_proposals(train, validation, test):
    train['proposal_px'] = np.empty_like(train['target_px'])
    for film in np.unique(train['movie']):
        held = train['movie'] == film
        base = ridge(train['features'][~held], train['target_px'][~held], 10.)
        train['proposal_px'][held] = base(train['features'][held])
    final = ridge(train['features'], train['target_px'], 10.)
    validation['proposal_px'] = final(validation['features'])
    test['proposal_px'] = final(test['features'])


def center_diagnostic(family, film, bank, point, packet, seed):
    movie, truth, ids = packet['movie'], packet['target_px'], packet['example_id']
    historical = REPO / f'study/modules/historical/input/seed{seed}_movie{film}_mc0.npz'
    with np.load(historical, allow_pickle=False) as data:
        np.testing.assert_array_equal(data['example_id'], ids)
        np.testing.assert_allclose(data['target'], truth, rtol=0, atol=1e-3)
        history = {key: equal_mov_rmse(data[key], truth, movie)
                   for key in ('proposal', 'validation_selected_selector')}
    return dict(generator=family, movie=film,
                sample_mean_rmse=equal_mov_rmse(bank.mean(axis=1, dtype=float), truth, movie),
                analytic_mixture_mean_rmse=equal_mov_rmse(point, truth, movie) if point is not None else '',
                historical_proposal_rmse=history['proposal'],
                historical_selected_rmse=history['validation_selected_selector'])


def fit_and_score(train, val, test, protocol, out):
    residuals = train['target_px'] - train['proposal_px']
    norm = Scaling.fit(train['features'], residuals)
    corrected = ridge(train['features'], residuals, 10.)
    seed = protocol['seed']
    records, diagnostic, report = [], [], {}
    for family in ('diffusion', 'mixture'):
        settings = protocol[family]
        if family == 'diffusion':
            model, curve = fit_diffusion(train, val, norm, seed=seed, epochs=settings['epochs'])

            def sample(packet, key):
                return sample_diffusion(model, norm, packet, seed=key,
                                        steps=settings['steps'], scale=settings['noise_scale']), None
        else:
            model, curve = fit_mixture(train, val, norm, seed=seed, epochs=settings['epochs'],
                                       components=settings['components'], weight_decay=settings['weight_decay'])

            def sample(packet, key):
                return sample_mixture(model, norm, packet, seed=key)
        val_bank, _ = sample(val, seed + 742)
        if not np.isfinite(val_bank).all():
            raise ValueError(f'Nonfinite validation forecasts for {family}.')
        val_scores = {key: equal_mov_rmse(nearest(val_bank, point), val['target_px'], val['movie'])
                      for key, point in selector_points(val_bank, val, corrected).items()}
        choice = min(val_scores, key=val_scores.get)
        (out / f'{family}_validation.json').write_text(json.dumps(
            {'fit': curve, 'rule_errors_px': val_scores, 'selected_rule': choice}, indent=2) + '\n')
        print(f'{family}: validation rule {choice} with RMSE {val_scores[choice]:.5f} px.', flush=True)
        report[family] = {'selected_rule': choice, 'validation_scores_px': val_scores, 'fit': curve}
        # Forecasts and candidate selections are computed from the target-free interface.
        for film in protocol['test_movies']:
            mask = test['movie'] == film
            local = {key: value[mask] for key, value in test.items() if key != 'target_px'}
            bank, analytic_mean = sample(local, seed)
            if not np.isfinite(bank).all() or (analytic_mean is not None and not np.isfinite(analytic_mean).all()):
                raise ValueError(f'Nonfinite forecast for {family}, recording {film}.')
            selected = nearest(bank, selector_points(bank, local, corrected)[choice])
            local['target_px'] = test['target_px'][mask]
            row = metrics(family, film, local, bank, selected, choice, seed)
            print(json.dumps(row), flush=True)
            records.append(row)
            diagnostic.append(center_diagnostic(family, film, bank, analytic_mean, local, seed))
    return records, diagnostic, report


def write_rows(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--archive', type=Path)
    source.add_argument('--fetch', action='store_true', help='Fetch the official archive into the output directory.')
    parser.add_argument('--out', type=Path, required=True, help='New output directory.')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('Choose at least one CPU thread.')
    protocol_file = HERE / 'protocol.json'
    protocol = json.loads(protocol_file.read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    archive_path = args.archive or (args.out / 'MDCK_Edge_XMLs.zip')
    if args.fetch:
        download_archive(archive_path, protocol['source_sha256'])
    verify_archive(archive_path, protocol['source_sha256'])
    seed = protocol['seed']
    splits = {}
    input_path = REPO / 'study/modules/historical/input'
    with ZipFile(archive_path) as archive:
        for split in ('train', 'validation', 'test'):
            packets = []
            for film in protocol[f'{split}_movies']:
                packet = read_film(archive, film, protocol['horizon_frames'])
                if split == 'test':
                    packet = published_test_rows(packet, film, seed, protocol['historical_test_origins_per_movie'],
                                                 input_path)
                else:
                    cap = protocol[f'{split_kind(split)}_origin_cap_per_movie']
                    packet = movie_sample(packet, film, seed, cap)
                packets.append(packet)
                print(f'{split} {film}: {len(packet["movie"])} origins.', flush=True)
            splits[split] = concatenate(packets)
    train, val, test = [splits[key] for key in ('train', 'validation', 'test')]
    fit_proposals(train, val, test)
    rows, diagnostic, report = fit_and_score(train, val, test, protocol, args.out)
    measures = ('proposal_rmse', 'selected_rmse', 'oracle_rmse', 'oracle_random_rmse', 'fair_energy',
                'fair_energy_random')
    for family in ('diffusion', 'mixture'):
        parts = [row for row in rows if row['generator'] == family and row['movie'] != 'macro']
        summary = {k: float(np.mean([p[k] for p in parts])) for k in measures}
        rows.append(dict(generator=family, movie='macro', n_origins=sum(p['n_origins'] for p in parts),
                         validation_rule=report[family]['selected_rule'], **summary))
        centers = [row for row in diagnostic if row['generator'] == family]
        averages = {}
        for key in ('sample_mean_rmse', 'analytic_mixture_mean_rmse', 'historical_proposal_rmse',
                    'historical_selected_rmse'):
            values = [p[key] for p in centers if p[key] != '']
            averages[key] = float(np.mean(values)) if values else ''
        diagnostic.append(dict(generator=family, movie='macro', **averages))
    write_rows(args.out / 'track_only_scores.csv', rows)
    write_rows(args.out / 'track_only_centers_diagnostic.csv', diagnostic)
    manifest = dict(protocol_sha256=hashlib.sha256(protocol_file.read_bytes()).hexdigest(),
                    origin_counts={key: len(packet['movie']) for key, packet in splits.items()},
                    torch=torch.__version__, numpy=np.__version__, fits=report)
    (args.out / 'summary.json').write_text(json.dumps(manifest, indent=2) + '\n')


def split_kind(split):
    return 'training' if split == 'train' else split


if __name__ == '__main__':
    main()
