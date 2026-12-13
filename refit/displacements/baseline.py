"""Rebuild the six-interval MDCK Edge point forecast and its cross-fitted inputs.

The GRU and coarse-flow encoder are frozen before fitting the graph stage.
Only the issue-time graph enters prediction. Held outcomes support
training and validation. The diagnostic inputs contain no future labels.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
import itertools
import math
import json
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

TRAIN = ('04', '05', '06', '08', '09')
VALIDATION = ('02', '07')
DIAGNOSTIC = ('03', '10', '11')
FILMS = tuple(f'{i:02}' for i in range(2, 12))


class Temporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(3, 48, batch_first=True)
        self.norm = nn.LayerNorm(48)
        self.head = nn.Sequential(nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 2))

    def forward(self, history):
        _, hidden = self.gru(history)
        state = self.norm(hidden[-1])
        return self.head(state), state


class CoarseFlow(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 24),
                                     nn.LayerNorm(24), nn.SiLU())
        self.head = nn.Linear(24, 2)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.zeros_(self.head.bias)

    def forward(self, flow):
        state = self.encoder(flow)
        return self.head(state), state


@dataclass
class Encoded:
    self_pred: torch.Tensor
    self_state: torch.Tensor
    flow_pred: torch.Tensor
    flow_state: torch.Tensor


@torch.no_grad()
def encode_all(temporal, flow, graph):
    pred, state = temporal(graph.history)
    valid = graph.history_valid[:, None]
    return Encoded(torch.where(valid, pred, torch.zeros_like(pred)),
                   torch.where(valid, state, torch.zeros_like(state)),
                   *flow(graph.flow))


def aggregate(x, dst, n):
    return x.new_zeros((n, x.shape[1])).index_add_(0, dst, x)


class GraphProposal(nn.Module):
    """Three message-passing rounds with six vector bases per directed edge."""

    def __init__(self, edge_width):
        super().__init__()
        self.node_proj = nn.Sequential(nn.Linear(79, 72), nn.SiLU(), nn.LayerNorm(72))
        self.edge_mlps = nn.ModuleList(
            nn.Sequential(nn.Linear(155 + edge_width, 72), nn.SiLU(), nn.Linear(72, 56), nn.SiLU())
            for _ in range(3))
        self.edge_gate = nn.ModuleList(nn.Linear(56, 1) for _ in range(3))
        self.edge_coeff = nn.ModuleList(nn.Linear(56, 6) for _ in range(3))
        # Two unused sets of layers in the original initialization affect
        # subsequent random draws. Keep those draws, discard the layers.
        unused_edges = [nn.Sequential(nn.Linear(64, 56), nn.SiLU(), nn.Linear(56, 1))
                        for _ in range(3)]
        self.node_updates = nn.ModuleList(
            nn.Sequential(nn.Linear(133, 72), nn.SiLU(), nn.Linear(72, 72)) for _ in range(3))
        self.node_norms = nn.ModuleList(nn.LayerNorm(72) for _ in range(3))
        self.node_head = nn.Sequential(nn.Linear(77, 72), nn.SiLU(), nn.Linear(72, 6))
        unused_nodes = nn.Sequential(nn.Linear(78, 36), nn.SiLU(), nn.Linear(36, 1))
        for gate in self.edge_gate:
            nn.init.normal_(gate.weight, std=1e-3)
            nn.init.constant_(gate.bias, -.25)
        for coeff in self.edge_coeff:
            nn.init.normal_(coeff.weight, std=1e-3)
            nn.init.zeros_(coeff.bias)
        for edge in unused_edges:
            nn.init.normal_(edge[-1].weight, std=1e-3)
        last = self.node_head[-1]
        nn.init.normal_(last.weight, std=1e-3)
        nn.init.zeros_(last.bias)
        with torch.no_grad():
            last.bias[0] = .25
            last.bias[1] = math.log(2.)
        nn.init.normal_(unused_nodes[-1].weight, std=1e-3)

    def forward(self, g, enc):
        n = len(g.history)
        src, dst = g.src, g.dst
        stats = [g.quality, g.speed_norm, torch.log1p(g.degree) / math.log(10.)]
        node = self.node_proj(torch.cat([enc.self_state, enc.flow_state,
                                        enc.self_pred, enc.flow_pred, *stats], dim=1))
        radial = g.radial
        tangent = torch.stack([-radial[:, 1], radial[:, 0]], dim=1)
        front = torch.sum(radial * g.own_direction[dst], dim=1, keepdim=True)
        side = torch.sqrt(torch.clamp(1. - front.square(), min=0.))
        reliability = torch.sqrt(torch.clamp(g.quality[src] * g.quality[dst], min=0.))
        bases = torch.stack([radial, tangent, g.rel_velocity, g.shear,
                             g.current_velocity[src], g.current_velocity[dst]], dim=1)
        near, far = torch.sigmoid(1.25 * g.c_correct), torch.sigmoid(-1.25 * g.c_correct)
        gates = []
        for i in range(3):
            edges = torch.cat([node[src], node[dst], g.edge_features, radial,
                               g.rel_velocity, g.shear, g.closing, front, side,
                               g.speed_norm[src], g.speed_norm[dst]], dim=1)
            hidden = self.edge_mlps[i](edges)
            gate = torch.sigmoid(self.edge_gate[i](hidden))
            gates.append(gate)
            coeff = .75 * torch.tanh(self.edge_coeff[i](hidden))
            coeff = coeff.clone()
            coeff[:, 0:1] = coeff[:, 0:1] * (.65 + .70 * near)
            coeff[:, 1:2] = coeff[:, 1:2] * (.65 + .70 * far)
            coeff[:, 2:3] = coeff[:, 2:3] * (.70 + .60 * torch.abs(front))
            message = torch.sum(coeff[:, :, None] * bases, dim=1)
            weight = reliability * gate
            weighted_message, weighted_hidden = weight * message, weight * hidden
            normalizer = aggregate(weight, dst, n).clamp_min(1e-4)
            field = aggregate(weighted_message, dst, n) / normalizer
            summary = aggregate(weighted_hidden, dst, n) / normalizer
            update = self.node_updates[i](torch.cat([node, summary, field, *stats], dim=1))
            node = self.node_norms[i](node + .65 * update)

        out = self.node_head(torch.cat([node, field, *stats], dim=1))
        node_gate = torch.sigmoid(out[:, :1])
        flow_gate = 1.5 * torch.sigmoid(out[:, 1:2])
        mobility = .20 + 1.55 * torch.sigmoid(out[:, 2:4])
        scale = .55 + 1.20 * torch.sigmoid(out[:, 4:5])
        bias = .10 * torch.tanh(out[:, 5:6])
        own = g.own_direction
        parallel = torch.sum(field * own, dim=1, keepdim=True) * own
        field = scale * (mobility[:, :1] * parallel + mobility[:, 1:2] * (field - parallel))
        field = field + bias * own
        norm = torch.linalg.vector_norm(field, dim=1, keepdim=True)
        shrink = torch.where(norm > 1e-5, torch.tanh(norm) / norm.clamp_min(1e-6),
                             torch.ones_like(norm))
        delta = 1.35 * node_gate * field * shrink
        pred = enc.self_pred + flow_gate * enc.flow_pred + delta
        return pred, delta, flow_gate, torch.cat(gates, dim=0)


def mse(pred, target):
    return torch.mean(torch.sum((pred - target) ** 2, dim=1))


def update(model, optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 5.)
    optimizer.step()


def train_stage(stage, train, val, seed, enc=None, budget=2):
    """Return the validation-selected model and a full loss trace."""
    offset, cap, patience = {'temporal': (0, 16, 12), 'flow': (1000, 10, 14),
                             'proposal': (50000, 24, 22)}[stage]
    if budget not in (1, 2):
        raise ValueError('Training budget must be 1 or 2.')
    cap *= budget
    torch.manual_seed(seed + offset)
    mask = train.target_valid
    if stage == 'temporal':
        model = Temporal()
        inputs = (train.history[mask], train.y_norm[mask])
    elif stage == 'flow':
        model = CoarseFlow(train.flow.shape[1])
        inputs = (train.flow[mask], train.y_norm[mask], enc['train'][mask])
    else:
        model = GraphProposal(train.edge_features.shape[1])
    if stage != 'proposal':
        loader = DataLoader(TensorDataset(*inputs), batch_size=4096, shuffle=True,
                            generator=torch.Generator().manual_seed(seed + offset))
    lr, wd = (.0015, .0001) if stage == 'temporal' else (.0012, .0002)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best_val, best_epoch, curve = math.inf, 0, []
    for epoch in range(1, cap * budget + 1):
        model.train()
        if stage == 'proposal':
            pred, delta, flow_gate, edge_gate = model(train, enc['train'])
            loss = (mse(pred[mask], train.y_norm[mask])
                    + .0015 * torch.mean(torch.sum(delta[mask].square(), dim=1))
                    + .0005 * torch.mean((flow_gate[mask] - 1.).square())
                    + 1e-6 * edge_gate.mean())
            update(model, optimizer, loss)
            mean_loss = loss.detach().item()
            del pred, delta, flow_gate, edge_gate, loss
        else:
            total = 0.
            for x, y, *base in loader:
                pred = model(x)[0]
                loss = (mse(base[0] + pred, y) + 5e-4 * torch.mean(torch.sum(pred.square(), dim=1))
                        if base else mse(pred, y))
                update(model, optimizer, loss)
                total += loss.detach().item() * len(y)
            mean_loss = total / len(loader.dataset)

        model.eval()
        with torch.no_grad():
            if stage == 'temporal':
                pred = model(val.history)[0]
            elif stage == 'flow':
                pred = enc['val'] + model(val.flow)[0]
            else:
                pred = model(val, enc['val'])[0]
            score = mse(pred[val.target_valid], val.y_norm[val.target_valid]).item()
        if not math.isfinite(score) or not math.isfinite(mean_loss):
            raise ValueError(f'Nonfinite loss in {stage} at epoch {epoch}.')
        curve.append(dict(epoch=epoch, train=mean_loss, validation=score))
        if score < best_val - 1e-6:
            best, best_val, best_epoch = copy.deepcopy(model.state_dict()), score, epoch
        elif epoch - best_epoch >= patience:
            break
        if epoch == cap:
            previous = np.mean([row['validation'] for row in curve[-8:-4]])
            latest = np.mean([row['validation'] for row in curve[-4:]])
            improving = (previous - latest) / max(abs(previous), 1e-12) > .005
            if budget == 1 or not (best_epoch >= cap - 2 or improving):
                break
    model.load_state_dict(best)
    return model.eval(), dict(best_epoch=best_epoch, best_mse=best_val, curve=curve)


def fit(graphs, seed, budget=2):
    train, val = graphs['train'], graphs['val']
    traces = {}
    temporal, traces['temporal'] = train_stage('temporal', train, val, seed, budget=budget)
    with torch.no_grad():
        raw = {s: temporal(graphs[s].history)[0] for s in ('train', 'val')}
    flow, traces['flow'] = train_stage('flow', train, val, seed, raw, budget)
    enc = {s: encode_all(temporal, flow, g) for s, g in graphs.items()}
    proposal, traces['proposal'] = train_stage('proposal', train, val, seed, enc, budget)
    return (temporal, flow, proposal), enc, traces


@torch.no_grad()
def predictions(model, graph, enc, norm):
    """Return temporal, temporal-plus-flow and graph predictions in pixels."""
    def pixels(x):
        return x.numpy() * norm.target_std + norm.target_mean

    return pixels(enc.self_pred), pixels(enc.self_pred + enc.flow_pred), pixels(model(graph, enc)[0])


def frame_permutation(g, seed):
    """Shuffle the two radial weights jointly, within the current film and frame."""
    src, dst = g.src.numpy(), g.dst.numpy()
    film, frame, track = map(np.asarray, (g.seq_id, g.frame, g.track_id))
    if not (np.array_equal(film[src], film[dst]) and np.array_equal(frame[src], frame[dst])):
        raise ValueError('All edges must be within one film and frame.')
    perm = np.arange(len(src))
    order = np.lexsort((track[dst], track[src], frame[dst], film[dst]))
    keys = np.c_[film[dst[order]], frame[dst[order]]]
    cuts = np.r_[0, 1 + np.flatnonzero(np.any(keys[1:] != keys[:-1], axis=1)), len(order)]
    for start, stop in zip(cuts[:-1], cuts[1:]):
        if stop - start > 1:
            movie, time = map(int, keys[start])
            rng = np.random.default_rng([seed, movie, time, 20261015])
            indices = order[start:stop]
            perm[indices] = indices[rng.permutation(len(indices))]
    return perm


def neighbour_fields(g, seed, velocity_scale):
    n = len(g.history)
    src, dst = g.src.numpy(), g.dst.numpy()
    quality = g.quality.numpy()
    reliability = np.sqrt(np.clip(quality[src] * quality[dst], 0., None))

    def mean(values, weights):
        num, den = np.zeros((n, 2), np.float32), np.zeros((n, 1), np.float32)
        np.add.at(num, dst, values * weights)
        np.add.at(den, dst, weights)
        return num / np.maximum(den, 1e-6)

    radial, c, f = g.radial, g.c_correct, g.force_correct
    perm = frame_permutation(g, seed)
    direct = [radial, g.rel_velocity, g.shear, g.closing * radial,
              c * radial, f * radial, c.abs() * radial]
    field_features = [mean(x.numpy(), reliability) for x in direct]
    # The analytical alternatives were evaluated in float32 with square
    # roots computed in the tensor library. Keep the two paths distinct.
    weights = torch.sqrt(torch.clamp(g.quality[g.src] * g.quality[g.dst], min=0.)).numpy()
    force = mean((f * radial).numpy(), weights)
    fixed = [force, -force, mean((f[perm] * radial).numpy(), weights),
             mean((c * radial).numpy(), weights), mean((c[perm] * radial).numpy(), weights),
             mean((g.closing * radial).numpy(), weights) * velocity_scale * 6.]
    speeds = [mean(x.numpy(), weights) * velocity_scale * 6. for x in (g.rel_velocity, g.shear)]
    return field_features, fixed, speeds


def cloud_features(preds, fixed, speeds, median, seed):
    """Eight summaries of 85 analytic alternatives, before generator fitting."""
    from scipy.stats import qmc

    own, flow, prop = preds
    values = [own, flow, flow - own, prop, .5 * (prop + flow), np.zeros_like(flow)]

    def unit(v):
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)

    for i, vector in enumerate(fixed):
        direction = unit(vector)
        for anchor in (flow, prop):
            for fraction in (.25, .50, .85):
                values.append(anchor + direction * (fraction * median))
                if i == 0:
                    values.append(anchor - direction * (fraction * median))
    for speed in speeds:
        for anchor in (flow, prop):
            values.extend(anchor + beta * speed for beta in (.35, .70, 1.))
    rng = np.random.default_rng(seed)
    directions = unit(rng.normal(size=(12, 2)))
    lengths = rng.uniform(.15, .75, size=(12, 1)) * median
    values.extend(prop + v for v in (directions * lengths).astype(np.float32))
    sobol = qmc.Sobol(d=2, scramble=True, seed=seed + 99001).random_base2(4)[:12]
    angles, radii = 2. * np.pi * sobol[:, 0], .8 * median * np.sqrt(sobol[:, 1])
    offsets = np.stack([np.cos(angles), np.sin(angles)], axis=1) * radii[:, None]
    values.extend(prop + v for v in offsets.astype(np.float32))
    values.append(unit(prop) * median)
    cloud = np.clip(np.stack(values, axis=0), -5. * median, 5. * median).transpose(1, 0, 2)
    radius = np.linalg.norm(cloud - prop[:, None, :], axis=-1)
    size = np.linalg.norm(cloud, axis=-1)
    return np.stack([radius.mean(axis=1), radius.std(axis=1),
                     *np.quantile(radius, [.25, .5, .75], axis=1),
                     radius.max(axis=1), size.mean(axis=1), size.std(axis=1)], axis=1)


def issue_features(g, preds, norm, denominator, median, seed):
    """61 columns from observable nodes. Future displacements and masks are unused."""
    own, flow, prop = preds
    history = g.history.numpy().reshape(len(own), -1)
    lengths = [np.linalg.norm(x, axis=1, keepdims=True) for x in preds]
    xy = g.current_pos_px.numpy() / denominator
    boundary = np.minimum.reduce([xy[:, 0], xy[:, 1], 1 - xy[:, 0], 1 - xy[:, 1]])
    degree = g.degree.numpy()
    fields, fixed, speeds = neighbour_fields(g, seed, float(norm.hist_std[0]))
    cloud = cloud_features(preds, fixed, speeds, median, seed)
    features = np.concatenate([history, g.history_valid.numpy()[:, None],
                               own, flow, prop, prop - flow, *lengths,
                               g.quality.numpy(), degree, np.log1p(degree),
                               g.speed_norm.numpy(), g.current_velocity.numpy(),
                               xy, boundary[:, None], *fields, cloud], axis=1).astype(np.float32)
    if features.shape != (len(own), 61) or not np.isfinite(features).all():
        raise ValueError('Invalid conditioning features.')
    return np.clip(features, -1e6, 1e6)


def packet(payload, proposal, encoded, split, seed):
    """Align predictions and targets only after the forecast is issued."""
    graphs = payload['graphs']
    train = graphs['train']
    targets = train.y_px.numpy()[train.target_valid.numpy()]
    median = max(float(np.median(np.linalg.norm(targets, axis=1))), 1.)
    g = graphs[split]
    preds = predictions(proposal, g, encoded[split], payload['norm'])
    offset = {'train': 201, 'val': 301, 'test': 401}[split]
    features = issue_features(g, preds, payload['norm'], payload['denominator'], median, seed + offset)
    idx = np.flatnonzero(g.target_valid.numpy())
    films = np.asarray(FILMS)[np.asarray(g.seq_id)[idx]]
    ids = np.asarray([f'{m}|{int(t)}|{int(f)}' for m, t, f in
                      zip(films, np.asarray(g.track_id)[idx], np.asarray(g.frame)[idx])])
    if len(np.unique(ids)) != len(idx):
        raise ValueError('Duplicate forecast origin.')
    return dict(features=features[idx], proposal_px=preds[2][idx], movie=films, example_id=ids,
                target_px=g.y_px.numpy()[idx])


def pick(data, index):
    return {k: v[index] for k, v in data.items()}


def sample(data, count, seed):
    n = len(data['movie'])
    if n < count:
        raise ValueError(f'Expected at least {count} forecast origins, got {n}.')
    indices = np.random.default_rng(seed).choice(n, count, replace=False)
    return pick(data, np.sort(indices))


def film_packet(data, film):
    indices = np.flatnonzero(data['movie'] == film)
    if not len(indices):
        raise ValueError(f'No eligible origins for film {film}.')
    return pick(data, indices)


def join_training(inputs, allowed, outer):
    """Assemble generator training forecasts excluding both relevant films."""
    parts = []
    for film in allowed:
        source = tuple(m for m in allowed if m != film)
        if outer in source or film in source or len(source) not in (3, 4):
            raise ValueError('Invalid nested forecast split.')
        parts.append(film_packet(inputs[source]['test'], film))
    rows = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
    if len(np.unique(rows['example_id'])) != len(rows['movie']):
        raise ValueError('Duplicate cross-fitted origin.')
    return pick(rows, np.argsort(rows['example_id'], kind='stable'))


def assemble(inputs, output, seed):
    """Emit the six sets of packets for generator and selector fitting."""
    for outer in (None, *TRAIN):
        allowed = tuple(m for m in TRAIN if m != outer)
        forward = inputs[allowed]
        root = Path(output) / ('exclude' + outer if outer else 'final')
        root.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(root / 'train.npz', **join_training(inputs, allowed, outer))
        np.savez_compressed(root / 'validation.npz', **sample(forward['val'], 7000, seed + 302))
        if outer:
            np.savez_compressed(root / 'outer.npz', **film_packet(forward['test'], outer))
        else:
            for film in DIAGNOSTIC:
                data = sample(film_packet(forward['test'], film), 9000, seed + 303)
                data.pop('target_px', None)
                np.savez_compressed(root / f'movie{film}.npz', **data)


def fit_subset(data_dir, movies, seed):
    """One subset-local preprocessing and fit. Return only held rows."""
    from edge_inputs import prepare

    movies = tuple(sorted(movies))
    if len(movies) not in (3, 4, 5) or len(set(movies)) != len(movies) or set(movies) - set(TRAIN):
        raise ValueError('Choose three, four or five distinct training films.')
    payload = prepare(movies, data_dir)
    graphs = payload['graphs']
    expected = {'train': set(movies), 'val': set(VALIDATION),
                'test': set(FILMS) - set(movies) - set(VALIDATION)}
    for split, films in expected.items():
        labels = np.asarray(FILMS)[np.asarray(graphs[split].seq_id)]
        if set(labels) != films:
            raise ValueError(f'Unexpected film membership for {split}.')
    models, enc, traces = fit(graphs, seed)
    held = packet(payload, models[2], enc, 'test', seed)
    if len(movies) < 5:
        held = pick(held, np.isin(held['movie'], TRAIN))
    else:
        held.pop('target_px', None)
    data = {'test': held}
    if len(movies) >= 4:
        data['val'] = packet(payload, models[2], enc, 'val', seed)
    return data, traces


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run_subset(task):
    """Write a resumable numerical checkpoint with no model parameters."""
    archive, work, movies, config = task
    label = '_'.join(movies)
    root = work / label
    root.mkdir(exist_ok=True)
    receipt = root / 'fit.json'
    if receipt.exists():
        record = json.loads(receipt.read_text())
        if (record['config'] != config or tuple(record['training_films']) != movies
                or any(digest(root / name) != checksum for name, checksum in record['files'].items())):
            raise ValueError(f'Stale or modified subset checkpoint {label}. Choose an unused output path.')
    else:
        print(f"Fitting seed {config['seed']}, training films {label}", flush=True)
        data, traces = fit_subset(archive, movies, config['seed'])
        files = {}
        for split, rows in data.items():
            path = root / f'{split}.npz'
            np.savez_compressed(path, **rows)
            files[path.name] = digest(path)
        record = dict(config=config, training_films=list(movies), stages=traces, files=files)
        temporary = receipt.with_suffix('.tmp')
        temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
        temporary.replace(receipt)
    return movies, root


def setup_worker(threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


def build_seed(data_dir, output, seed=7, *, workers=1, threads=4, resume=False):
    """Fit 16 independent point predictors and assemble the nested packets."""
    import edge_inputs
    import scipy

    archive = Path(data_dir)
    if archive.is_dir():
        archive = archive / 'MDCK_Edge_XMLs.zip'
    if digest(archive) != edge_inputs.ARCHIVE_SHA256:
        raise ValueError('Unexpected archive digest.')
    if min(workers, threads) < 1:
        raise ValueError('Both thread and worker counts must be positive.')
    output = Path(output)
    work = output / 'subsets'
    if output.exists() and not (resume and work.is_dir()):
        raise FileExistsError('Choose an unused directory or resume a previous subset run.')
    if any((output / name).exists() for name in ('final', *('exclude' + m for m in TRAIN))):
        raise FileExistsError('Assembled packets already exist. Choose an unused directory.')
    work.mkdir(parents=True, exist_ok=True)
    config = dict(seed=seed, threads=threads, numpy=np.__version__, torch=str(torch.__version__),
                  scipy=scipy.__version__, archive=edge_inputs.ARCHIVE_SHA256,
                  baseline=digest(__file__), inputs=digest(edge_inputs.__file__))
    tasks = [(archive, work, movies, config) for size in (5, 4, 3)
             for movies in itertools.combinations(TRAIN, size)]
    if workers == 1:
        torch.set_num_threads(threads)
        completed = [run_subset(task) for task in tasks]
    else:
        context = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(max_workers=workers, mp_context=context,
                                 initializer=setup_worker, initargs=(threads,)) as pool:
            completed = list(pool.map(run_subset, tasks))
    inputs = {}
    for movies, root in completed:
        inputs[movies] = {}
        for split in (('test', 'val') if len(movies) >= 4 else ('test',)):
            with np.load(root / f'{split}.npz', allow_pickle=False) as data:
                inputs[movies][split] = {key: data[key] for key in data.files}
    assemble(inputs, output, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True, help='MDCK_Edge_XMLs.zip')
    parser.add_argument('--out', type=Path, required=True, help='Unused output directory for one seed.')
    parser.add_argument('--seed', type=int, choices=(7, 42, 123), default=7)
    parser.add_argument('--threads', type=int, default=4, help='CPU threads per worker.')
    parser.add_argument('--workers', type=int, default=1, help='Concurrent training subsets.')
    parser.add_argument('--resume', action='store_true', help='Reuse verified, complete subset fits.')
    args = parser.parse_args()
    torch.set_num_interop_threads(1)
    build_seed(args.archive, args.out, args.seed, workers=args.workers, threads=args.threads,
               resume=args.resume)


if __name__ == '__main__':
    main()
