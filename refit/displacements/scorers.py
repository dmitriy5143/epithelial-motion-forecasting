"""Fit point and within-ensemble risk selectors on supplied cross-fitted inputs."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from heads import CANDIDATES, permits_extension, restore_best


def weights(movie):
    weight = np.zeros(len(movie), dtype=float)
    for label in np.unique(movie):
        present = movie == label
        weight[present] = 1. / present.sum()
    return weight / weight.sum() * len(movie)


@dataclass(frozen=True)
class SelectorScaling:
    center: np.ndarray
    spread: np.ndarray
    residual_mean: np.ndarray
    residual_scale: float

    @classmethod
    def fit(cls, train):
        feature = train['features'].astype(float)
        residual = (train['target_px'] - train['proposal_px']).astype(float)
        relative = weights(train['movie'])
        relative /= relative.sum()
        center = np.sum(feature * relative[:, None], axis=0)
        spread = np.maximum(np.sqrt(np.sum((feature - center) ** 2 * relative[:, None], axis=0)), 1e-5)
        residual_mean = np.sum(residual * relative[:, None], axis=0)
        residual_scale = np.sqrt(np.sum(np.sum((residual - residual_mean) ** 2, axis=1) * relative) / 2)
        if not np.isfinite(residual_scale) or residual_scale <= 1e-6:
            raise ValueError('The training residuals have invalid or zero scale.')
        return cls(center, spread, residual_mean, float(residual_scale))

    def normalize(self, packet):
        return np.clip((packet['features'].astype(float) - self.center) / self.spread, -8, 8).astype(np.float32)


class SmallMLP(nn.Module):
    def __init__(self, feature_dim, outputs):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(feature_dim, 32), nn.SiLU(), nn.Linear(32, outputs))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features):
        return self.net(features)


def rmse(issued, packet):
    error = np.sum((issued.astype(float) - packet['target_px'].astype(float)) ** 2, axis=1)
    return float(np.mean([np.sqrt(error[packet['movie'] == m].mean()) for m in np.unique(packet['movie'])]))


def nearest(bank, point):
    score = np.sum((bank.astype(float) - point.astype(float)[:, None]) ** 2, axis=2)
    result = bank[np.arange(len(bank)), score.argmin(axis=1)]
    return result


def fit_ridge(train, norm, penalty):
    design = np.column_stack((np.ones(len(train['movie'])), norm.normalize(train)))
    response = (train['target_px'] - train['proposal_px'] - norm.residual_mean) / norm.residual_scale
    weight = weights(train['movie'])
    covariance = np.einsum('ni,nj,n->ij', design, design, weight, optimize=False)
    covariation = np.einsum('ni,nk,n->ik', design, response, weight, optimize=False)
    regularizer = np.diag(np.r_[0., np.full(design.shape[1] - 1, penalty)])
    return np.linalg.solve(covariance + regularizer, covariation)


def point_ridge(packet, norm, coefficients):
    design = np.column_stack((np.ones(len(packet['movie'])), norm.normalize(packet)))
    correction = np.einsum('ni,ik->nk', design, coefficients, optimize=False)
    return packet['proposal_px'] + norm.residual_mean + norm.residual_scale * correction


@torch.no_grad()
def point_neural(packet, norm, model):
    features = torch.from_numpy(norm.normalize(packet))
    correction = np.concatenate([model(features[i:i + 1024]).numpy()
                                 for i in range(0, len(features), 1024)])
    return packet['proposal_px'] + norm.residual_mean + norm.residual_scale * correction


def bank_geometry(bank, proposal, scale):
    z = (bank.astype(float) - proposal.astype(float)[:, None, :]) / scale
    average = z.mean(axis=1)
    scatter = z.std(axis=1)
    centered = z - average[:, None, :]
    covariance = (centered[:, :, 0] * centered[:, :, 1]).mean(axis=1)
    stats = np.column_stack((average, scatter, covariance))
    repeated = np.broadcast_to(stats[:, None, :], (*z.shape[:2], 5))
    return np.concatenate((z, np.sum(z * z, axis=2, keepdims=True), centered, repeated), axis=2).astype(np.float32)


def risk_features(x, geometry):
    tiled = np.broadcast_to(x[:, None, :], (*geometry.shape[:2], x.shape[1]))
    return torch.from_numpy(np.concatenate((tiled, geometry), axis=2))


@torch.no_grad()
def select_risk(packet, norm, bank, model):
    x = norm.normalize(packet)
    geometry = bank_geometry(bank, packet['proposal_px'], norm.residual_scale)
    pieces = [model(risk_features(x[i:i + 256], geometry[i:i + 256])).squeeze(-1).numpy()
              for i in range(0, len(x), 256)]
    base = np.sum(((bank - packet['proposal_px'][:, None]) / norm.residual_scale) ** 2, axis=2)
    indices = (base + np.concatenate(pieces)).argmin(axis=1)
    return bank[np.arange(len(bank)), indices]


def fit_point(train, val, norm, validation_banks, *, seed, weight_decay, epochs=120):
    torch.manual_seed(seed + 700001)
    random = np.random.default_rng(seed + 700002)
    x = torch.from_numpy(norm.normalize(train))
    model = SmallMLP(x.shape[1], 2)
    optimiser = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=weight_decay)
    response = torch.from_numpy(((train['target_px'] - train['proposal_px'] - norm.residual_mean)
                                / norm.residual_scale).astype(np.float32))
    weight = torch.tensor(weights(train['movie']), dtype=torch.float32)
    best, best_score, best_epoch, history = None, float('inf'), 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = random.permutation(len(x))
        for i in range(0, len(order), 512):
            batch = order[i:i + 512]
            loss = (torch.sum((model(x[batch]) - response[batch]) ** 2, dim=1) * weight[batch]).mean()
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimiser.step()
        model.eval()
        point = point_neural(val, norm, model)
        score = float(np.mean([rmse(nearest(bank, point), val) for bank in validation_banks]))
        best, best_score, best_epoch = restore_best(model, best, best_score, best_epoch, history, score, 1e-6)
        if epoch - best_epoch >= 14 or (epoch == 60 and not permits_extension(history, best_epoch)):
            break
    model.load_state_dict(best)
    return model.eval(), dict(best_epoch=best_epoch, validation_score=best_score, history=history)


def fit_risk(train, val, norm, training_bank, validation_bank, *, seed, epochs=120):
    if training_bank.shape != (len(train['features']), CANDIDATES, 2):
        raise ValueError('The risk fit requires 64 cross-fitted candidate vectors per training origin.')
    torch.manual_seed(seed + 800001)
    random = np.random.default_rng(seed + 800002)
    x = norm.normalize(train)
    geometry = bank_geometry(training_bank, train['proposal_px'], norm.residual_scale)
    model = SmallMLP(x.shape[1] + geometry.shape[2], 1)
    optimiser = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    target = np.sum((training_bank - train['target_px'][:, None]) ** 2, axis=2)
    distance = np.sum((training_bank - train['proposal_px'][:, None]) ** 2, axis=2)
    label = (target - distance) / norm.residual_scale ** 2
    weight = torch.tensor(weights(train['movie']), dtype=torch.float32)
    best, best_score, best_epoch, history = None, float('inf'), 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = random.permutation(len(x))
        for i in range(0, len(order), 128):
            batch = order[i:i + 128]
            members = np.stack([random.choice(CANDIDATES, 8, replace=False) for _ in batch])
            sampled = geometry[batch[:, None], members]
            actual = torch.tensor(label[batch[:, None], members], dtype=torch.float32)
            actual -= actual.mean(dim=1, keepdim=True)
            forecast = model(risk_features(x[batch], sampled)).squeeze(-1)
            forecast = forecast - forecast.mean(dim=1, keepdim=True)
            loss = (((forecast - actual) ** 2).mean(dim=1) * weight[batch]).mean()
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimiser.step()
        model.eval()
        score = rmse(select_risk(val, norm, validation_bank, model), val)
        best, best_score, best_epoch = restore_best(model, best, best_score, best_epoch, history, score, 1e-6)
        if epoch - best_epoch >= 14 or (epoch == 30 and not permits_extension(history, best_epoch)):
            break
    model.load_state_dict(best)
    return model.eval(), dict(best_epoch=best_epoch, validation_score=best_score, history=history)
