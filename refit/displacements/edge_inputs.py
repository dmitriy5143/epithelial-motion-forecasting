"""Build the MDCK Edge point-predictor inputs from the published TrackMate XML.

The archive is the only external input. One-based particle IDs and frame numbers
are retained for joining to the published evaluation rows. Positions are pixels.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import torch
from scipy.spatial import cKDTree

TRAIN = ('04', '05', '06', '08', '09')
VAL = ('02', '07')
DIAGNOSTIC = ('03', '10', '11')
UNIVERSE = tuple(f'{i:02}' for i in range(2, 12))
ARCHIVE_SHA256 = 'f94eb5442d6c0b28233def32f4d5a94d5d99b492b535114b9207c714b9ac29cf'
RADIUS = 50.0
STEPS = 6


@dataclass
class GraphTensors:
    seq_id: np.ndarray
    frame: np.ndarray
    track_id: np.ndarray
    current_pos_px: torch.Tensor
    current_velocity: torch.Tensor
    speed_norm: torch.Tensor
    own_direction: torch.Tensor
    quality: torch.Tensor
    history: torch.Tensor
    history_valid: torch.Tensor
    flow: torch.Tensor
    y_px: torch.Tensor
    y_norm: torch.Tensor
    target_valid: torch.Tensor
    src: torch.Tensor
    dst: torch.Tensor
    edge_features: torch.Tensor
    radial: torch.Tensor
    rel_velocity: torch.Tensor
    shear: torch.Tensor
    closing: torch.Tensor
    degree: torch.Tensor
    c_correct: torch.Tensor
    force_correct: torch.Tensor


def _coordinate(value):
    '''Match the original decimal CSV conversion on these positive coordinates.

    Parse to the shortest round-trip decimal, then convert the first 17
    decimal digits to a float before dividing by the power of ten. The
    intermediate float rounding is relevant for a few single-precision
    displacements. Apply one rule to all retained positions.
    '''
    whole, _, digits = str(float(value)).partition('.')
    if not whole.isdigit() or not digits.isdigit():
        raise ValueError('Expected unsigned decimal pixel coordinates in this archive')
    digits = digits[:17-len(whole)]
    return float(int(whole + digits)) / 10**len(digits)


def _tracks(archive, film):
    with archive.open(f'short_edge_XMLs/{film}_Tracks.xml') as stream:
        parser = ElementTree.iterparse(stream, events=('start', 'end'))
        _, root = next(parser)
        if (root.get('spaceUnits'), root.get('timeUnits')) != ('pixel', 'frame'):
            raise ValueError(f'Unexpected units for recording {film}')
        paths = []
        for event, node in parser:
            if event == 'end' and node.tag == 'particle':
                rows = [(int(d.get('t')), float(d.get('x')), float(d.get('y')))
                        for d in node.findall('detection')]
                paths.append(sorted(rows))
                root.remove(node)

    # Central 8% area, fixed on the very first frame. All selected tracks
    # remain in the cohort even after moving outside this rectangle.
    first = min(path[0][0] for path in paths if path)
    initial = {i: path[0][1:] for i, path in enumerate(paths, 1)
               if path and path[0][0] == first}
    xy = np.array(list(initial.values()))
    half_span = math.sqrt(.08) * np.maximum(np.ptp(xy, axis=0), 1.) / 2
    keep = (np.abs(xy - np.median(xy, axis=0)) <= half_span).all(axis=1)
    ids = np.array(list(initial))[keep]
    if not len(ids):
        # If the central rectangle falls in an unoccupied part of the field,
        # retain the central 8% of first-frame particles by scaled distance.
        centered = xy - np.median(xy, axis=0)
        score = ((centered / np.maximum(xy.std(axis=0, ddof=1), 1.))**2).sum(axis=1)
        ids = np.sort(np.array(list(initial))[np.argsort(score)[:max(50, math.ceil(len(xy) * .08))]])
    rows = np.array([(i, t, _coordinate(x), _coordinate(y))
                     for i in ids for t, x, y in paths[i - 1]])
    if not np.isfinite(rows).all():
        raise ValueError(f'Invalid detections in {film}')
    return rows


def _nodes(rows, seq):
    """Include every visible cell on frames with at least one usable history."""
    track, frame = rows[:, :2].astype(np.int64).T
    pos = rows[:, 2:]
    if ((np.diff(frame) <= 0) & (np.diff(track) == 0)).any():
        raise ValueError('Duplicate or unordered detections')
    # History and outcome require separate runs of six consecutive increments.
    # Gaps cancel individual increments. No interpolation is used.
    paired = (np.diff(track) == 0) & (np.diff(frame) == 1)
    velocity = np.zeros_like(pos)
    velocity[1:][paired] = np.diff(pos, axis=0)[paired]
    windows = (frame[STEPS:] - frame[:-STEPS] == STEPS) & (track[STEPS:] == track[:-STEPS])
    known = np.r_[np.zeros(STEPS, bool), windows]
    valid = known & np.r_[windows, np.zeros(STEPS, bool)]
    target = np.zeros_like(pos)
    idx = np.flatnonzero(valid)
    target[idx] = pos[idx + STEPS] - pos[idx]

    speed = np.linalg.norm(velocity, axis=1)
    history = np.zeros((len(pos), STEPS, 3), dtype=np.float32)
    lags = np.flatnonzero(known)[:, None] + np.arange(1 - STEPS, 1)
    history[known] = np.column_stack((velocity, speed))[lags]

    # Downweight sudden jumps relative to the median speed of up to nine
    # observations, including the current one. This is a trajectory feature.
    prior = np.arange(len(pos))[:, None] + np.arange(-8, 1)
    usable = (prior >= 0) & (track[prior] == track[:, None]) & np.r_[False, paired][prior]
    enough = usable.sum(axis=1) >= 3
    median = np.nanmedian(np.where(usable[enough], speed[prior[enough]], np.nan), axis=1)
    ratio = np.ones(len(pos))
    ratio[enough] = speed[enough] / np.maximum(median, 1e-6)
    quality = np.exp(-.5 * (np.clip(ratio - 1, 0, 6) / 2) ** 2)

    visible = np.isin(frame, frame[known])
    order = np.lexsort((track, frame))
    take = order[visible[order]]
    return dict(seq_id=np.full(len(take), seq), frame=frame[take], track_id=track[take],
                pos=pos[take], velocity=velocity[take], quality=quality[take].astype(np.float32),
                history=history[take], history_valid=known[take], target_valid=valid[take],
                y_px=target[take].astype(np.float32), extent=pos.max(axis=0) + 1)


def _neighborhood(pos, vel):
    """Framewise coarse flow (float64 coordinates), local edges (float32)."""
    n = len(pos)
    if n < 2:
        raise ValueError('Too few visible cells for the recorded frame')
    # Mean outside the local radius, with the focal cell excluded.
    tree = cKDTree(pos)
    nearby = tree.query_ball_point(pos, RADIUS)
    length = np.array([len(row) for row in nearby])
    values = np.column_stack((vel, np.linalg.norm(vel, axis=1)))
    local_sum = np.add.reduceat(values[np.concatenate(nearby)], np.cumsum(length) - length, axis=0)
    outer = (values.sum(axis=0) - local_sum) / np.maximum(n - length, 1)[:, None]
    outer[length == n] = (values.sum(axis=0) - values[length == n]) / (n - 1)
    mean = outer[:, :2]

    # Neighbors of ranks 9 to 32 outside the radius form a second flow estimate.
    d, j = tree.query(pos, k=min(33, n))
    d = d[:, 9:]
    neighbors = vel[j[:, 9:]]
    active = d > RADIUS
    weight = active * np.exp(-.5 * (d / (2 * RADIUS))**2)
    total = np.maximum(weight.sum(axis=1, keepdims=True), 1e-8)
    far = (weight[..., None] * neighbors).sum(axis=1) / total
    var = (weight[..., None] * (neighbors - far[:, None, :])**2).sum(axis=1) / total
    count = active.sum(axis=1)
    far[count == 0] = mean[count == 0]
    flow = np.column_stack((mean, mean - vel, outer[:, 2], far, far - vel,
                            np.sqrt(var.sum(axis=1)), count))
    points = pos.astype(np.float32)
    d, j = cKDTree(points).query(points, k=min(11, n))
    dst, rank = np.where(d[:, 1:] <= RADIUS)
    src = j[dst, rank + 1]
    # For exact agreement, discard the first hit by rank. With coincident
    # coordinates a tied hit can be the cell itself. Report these ties in QA.
    return flow.astype(np.float32), src, dst


def _film(rows, seq):
    data = _nodes(rows, seq)
    cuts = 1 + np.flatnonzero(np.diff(data['frame']))
    frame_parts = np.split(np.arange(len(data['frame'])), cuts)
    flow, sources, destinations = [], [], []
    for ids in frame_parts:
        context, sender, receiver = _neighborhood(data['pos'][ids], data['velocity'][ids])
        flow.append(context)
        sources.append(ids[sender])
        destinations.append(ids[receiver])
    data.update(context=np.concatenate(flow), src=np.concatenate(sources), dst=np.concatenate(destinations))
    return data


@lru_cache(maxsize=1)
def _load(archive_path, modified_ns):
    """Cache per-film computations in memory across different training folds."""
    with archive_path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != ARCHIVE_SHA256:
            raise ValueError('Expected MDCK_Edge_XMLs.zip from Zenodo record 4959169')
        with ZipFile(stream) as archive:
            return {m: _film(_tracks(archive, m), i) for i, m in enumerate(UNIVERSE)}


def _combine(parts, extent):
    """Join recordings, keeping cross-recording edges impossible by construction."""
    offsets = np.cumsum([0] + [len(p['pos']) for p in parts[:-1]])
    raw = SimpleNamespace()
    for field in parts[0]:
        if field in ('src', 'dst'):
            values = [part[field] + offset for part, offset in zip(parts, offsets)]
        else:
            values = [part[field] for part in parts]
        setattr(raw, field, np.concatenate(values))
    boundary = np.clip(np.column_stack((raw.pos[:, 0], extent[0] - raw.pos[:, 0],
                                        raw.pos[:, 1], extent[1] - raw.pos[:, 1]))
                       / extent.repeat(2), 0., 1.)
    centered = (raw.pos - extent / 2.) / extent
    raw.flow = np.asfortranarray(np.column_stack((centered, boundary, boundary.min(axis=1),
                                                   raw.context)), dtype=np.float32)
    # Match the column-oriented reductions of the original coordinate tables.
    raw.pos = np.asfortranarray(raw.pos, dtype=np.float32)
    raw.velocity = np.asfortranarray(raw.velocity, dtype=np.float32)
    raw.y_px = np.asfortranarray(raw.y_px)
    raw.history = raw.history.transpose(2, 0, 1).copy().transpose(1, 2, 0)
    raw.speed = np.linalg.norm(raw.velocity, axis=1)
    return raw


def _edges(data, speed_unit):
    i, j = data.src, data.dst
    diff = data.pos[i] - data.pos[j]
    radius = np.linalg.norm(diff, axis=1)
    data.radial = diff / np.maximum(radius[:, None], 1e-6)
    normal = data.radial[:, ::-1] * np.array([-1, 1], dtype=np.float32)
    data.relative = data.velocity[i] - data.velocity[j]
    along = (data.relative * data.radial).sum(axis=1)
    across = (data.relative * normal).sum(axis=1)
    data.shear = normal * across[:, None]
    data.closing = np.maximum(-along, 0.)
    data.degree = np.bincount(j, minlength=len(data.frame)).astype(np.float32)
    log_degree = np.log1p(data.degree) / math.log1p(10)
    norm = np.maximum(data.speed[i] * data.speed[j], 1e-6)
    cos = (data.velocity[i] * data.velocity[j]).sum(axis=1) / norm
    data.edge = np.column_stack((
        radius / RADIUS, log_degree[i], log_degree[j], data.quality[i], data.quality[j],
        data.speed[i] / speed_unit, data.speed[j] / speed_unit, along / speed_unit,
        np.abs(across) / speed_unit, cos.clip(-1, 1), data.history_valid[i], data.history_valid[j]))
    distance = radius.astype(np.float64)
    kernel = np.exp(-.5 * (distance / RADIUS)**2)
    data.prior = np.column_stack((kernel, distance / RADIUS**2 * kernel)).astype(np.float32)


def _normalize(train):
    history = train.history[train.history_valid]
    target = np.asfortranarray(train.y_px[train.target_valid])

    def isotropic(v):
        return max(np.sqrt(.5 * (v[..., 0].var() + v[..., 1].var())), 1e-4)

    h_scale = np.maximum(history.std(axis=(0, 1)), 1e-4)
    h_scale[:2] = isotropic(history)
    return SimpleNamespace(
        hist_mean=history.mean(axis=(0, 1)), hist_std=h_scale,
        target_mean=target.mean(axis=0), target_std=np.full(2, isotropic(target), np.float32),
        flow_mean=train.flow.mean(axis=0), flow_std=np.maximum(train.flow.std(axis=0), 1e-4),
        edge_mean=train.edge.mean(axis=0), edge_std=np.maximum(train.edge.std(axis=0), 1e-4),
        prior_std=np.maximum(train.prior.std(axis=0), 1e-4))


def _tensors(data, norm):
    scale = norm.hist_std[0]
    velocity = data.velocity / scale
    speed = np.linalg.norm(velocity, axis=1)[:, None]
    y = (data.y_px - norm.target_mean) / norm.target_std
    y[~data.target_valid] = 0.
    prior = (data.prior / norm.prior_std).clip(-12, 12)
    values = dict(
        current_pos_px=data.pos, current_velocity=velocity, speed_norm=speed,
        own_direction=velocity / np.maximum(speed, 1e-6), quality=data.quality[:, None],
        history=((data.history - norm.hist_mean) / norm.hist_std).clip(-15, 15),
        history_valid=data.history_valid, target_valid=data.target_valid, y_px=data.y_px,
        y_norm=y, flow=((data.flow - norm.flow_mean) / norm.flow_std).clip(-15, 15),
        src=data.src, dst=data.dst, degree=data.degree[:, None], radial=data.radial,
        rel_velocity=data.relative / scale, shear=data.shear / scale,
        closing=data.closing[:, None] / scale,
        edge_features=((data.edge - norm.edge_mean) / norm.edge_std).clip(-12, 12),
        c_correct=prior[:, :1].copy(), force_correct=prior[:, 1:].copy())
    return GraphTensors(seq_id=data.seq_id, frame=data.frame, track_id=data.track_id,
                        **{k: torch.from_numpy(v) for k, v in values.items()})


def prepare(movies, data_dir):
    """Fit scalings on the selected training movies and return all three splits.

    data_dir is MDCK_Edge_XMLs.zip or its containing folder. Training movies
    omitted for a fold are held out in the test graph with their own identities.
    """
    movies = tuple(sorted(movies))
    if len(set(movies)) != len(movies) or len(movies) < 3 or not set(movies).issubset(TRAIN):
        raise ValueError(f'Expected a subset of at least three distinct films from {TRAIN}')
    path = Path(data_dir).resolve()
    if path.is_dir():
        path = path / 'MDCK_Edge_XMLs.zip'
    records = _load(path, path.stat().st_mtime_ns)
    mapping = {m: 'train' if m in movies else 'val' if m in VAL else 'test' for m in UNIVERSE}
    extent = np.max([records[m]['extent'] for m in movies], axis=0)
    graphs = {}
    for split in ('train', 'val', 'test'):
        data = _combine([records[m] for m in UNIVERSE if mapping[m] == split], extent)
        if split == 'train':
            speed_unit = max(float(data.speed.std()), float(np.median(data.speed)), 1e-3)
            denominator = np.maximum(data.pos.max(axis=0, keepdims=True), 1.)
        _edges(data, speed_unit)
        if split == 'train':
            norm = _normalize(data)
        graphs[split] = _tensors(data, norm)
    return dict(graphs=graphs, norm=norm, denominator=denominator,
                train_movies=list(movies), movie_splits=mapping,
                geometry=dict(width=extent[0], height=extent[1], radius=RADIUS),
                source_edge_speed_scale=speed_unit)
