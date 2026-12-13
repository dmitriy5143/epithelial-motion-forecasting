"""Fit downstream displacement heads given numeric features and starting forecasts."""

import math
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


TIMESTEPS = 100
CANDIDATES = 64


@dataclass(frozen=True)
class Scaling:
    feature_mean: np.ndarray
    feature_std: np.ndarray
    residual_mean: np.ndarray
    residual_std: np.ndarray

    @classmethod
    def fit(cls, features, residuals):
        x = clip(features, 1e6)
        y = clip(residuals, 1e6)
        return cls(x.mean(0, keepdims=True), np.maximum(x.std(0, keepdims=True), 1e-6),
                   y.mean(0, keepdims=True), np.maximum(y.std(0, keepdims=True), 1e-4))

    def features(self, features):
        return clip((clip(features, 1e6) - self.feature_mean) / self.feature_std, 8)

    def residuals(self, residuals):
        return ((residuals - self.residual_mean) / self.residual_std).astype(np.float32)


def clip(values, bound):
    return np.clip(np.nan_to_num(values, nan=0, posinf=bound, neginf=-bound), -bound, bound).astype(np.float32)


class ConditionalMixture(nn.Module):
    """Five full-covariance bivariate Gaussian components by default."""

    def __init__(self, feature_dim, components=5):
        super().__init__()
        self.components = components
        self.net = nn.Sequential(nn.Linear(feature_dim, 160), nn.SiLU(), nn.Linear(160, 160),
                                 nn.SiLU(), nn.Linear(160, 6 * components))
        with torch.no_grad():
            self.net[-1].bias.view(components, 6)[:, 3:5].fill_(math.log(.625 / .375))

    def forward(self, features):
        z = self.net(features).view(-1, self.components, 6)
        return torch.log_softmax(z[:, :, 0], dim=1), z[:, :, 1:3], \
            -5 + 8 * torch.sigmoid(z[:, :, 3:5]), .95 * torch.tanh(z[:, :, 5])

    def nll(self, features, residuals):
        log_prob, means, log_std, rho = self(features)
        u = (residuals[:, None, :] - means) * torch.exp(-log_std)
        determinant = 1 - rho * rho
        quadratic = u[:, :, 0] ** 2 + u[:, :, 1] ** 2 - 2 * rho * u[:, :, 0] * u[:, :, 1]
        densities = -math.log(2 * math.pi) - log_std.sum(dim=2) - .5 * torch.log(determinant) \
            - .5 * quadratic / determinant
        return -torch.logsumexp(log_prob + densities, dim=1)


class ConditionalDiffusion(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(feature_dim + 5, 160), nn.SiLU(), nn.LayerNorm(160),
                                 nn.Linear(160, 160), nn.SiLU(), nn.Linear(160, 2))

    def forward(self, features, noisy, time):
        embeds = torch.cat((time, torch.sin(math.pi * time), torch.cos(math.pi * time)), dim=1)
        return self.net(torch.cat((features, noisy, embeds), dim=1))


def schedule():
    return torch.cumprod(1 - torch.linspace(.0001, .02, TIMESTEPS), dim=0).clamp(1e-5, .99999)


def noise_pair(n, random):
    return torch.randint(0, TIMESTEPS, (n,), generator=random), torch.randn((n, 2), generator=random)


def diffusion_loss(model, x, residual, times, noise, sqrt_a, sqrt_other, return_x0=False):
    noisy = sqrt_a[times, None] * residual + sqrt_other[times, None] * noise
    t = (times.float()[:, None] + 1.) / TIMESTEPS
    estimate = model(x, noisy, t)
    if return_x0:
        return (noisy - sqrt_other[times, None] * estimate) / sqrt_a[times, None].clamp_min(1e-5)
    return F.mse_loss(estimate, noise)


def film_weights(movie):
    _, index, n = np.unique(movie, return_inverse=True, return_counts=True)
    return (len(movie) / (len(n) * n[index])).astype(np.float32)


@torch.no_grad()
def native_nll(model, x, y, movie, norm):
    values = np.concatenate([model.nll(x[i:i + 4096], y[i:i + 4096]).numpy()
                             for i in range(0, len(x), 4096)]).astype(float)
    values += float(np.log(norm.residual_std.astype(float)).sum())
    return float(np.mean([values[movie == film].mean() for film in np.unique(movie)]))


def training_arrays(train, val, norm):
    return tuple(torch.from_numpy(value) for packet in (train, val)
                 for value in (norm.features(packet['features']),
                               norm.residuals(packet['target_px'] - packet['proposal_px'])))


def restore_best(model, best, best_score, best_epoch, history, score, threshold):
    history.append(score)
    if score < best_score - threshold:
        return deepcopy(model.state_dict()), score, len(history)
    return best, best_score, best_epoch


def permits_extension(history, best_epoch):
    first, last = np.mean(history[-8:-4]), np.mean(history[-4:])
    return best_epoch >= len(history) - 2 or (first - last) / max(abs(first), 1e-12) > .005


def fit_mixture(train, val, norm, *, seed, epochs, weight_decay=.01, components=5, historical=False):
    x, y, x_val, y_val = training_arrays(train, val, norm)
    weights = torch.from_numpy(film_weights(train['movie']))
    torch.manual_seed(seed + 100000)
    model = ConditionalMixture(x.shape[1], components)
    optimiser = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=weight_decay)
    rng = np.random.default_rng(seed + 100100)
    best, best_score, best_epoch, history = None, float('inf'), 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(x))
        for offset in range(0, len(order), 2048):
            batch = order[offset:offset + 2048]
            loss = (model.nll(x[batch], y[batch]) * weights[batch]).mean()
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimiser.step()
        model.eval()
        score = native_nll(model, x_val, y_val, val['movie'], norm)
        best, best_score, best_epoch = restore_best(model, best, best_score, best_epoch, history, score, 1e-6)
        if historical and (epoch - best_epoch >= 14 or (epoch == 56 and not permits_extension(history, best_epoch))):
            break
    model.load_state_dict(best)
    return model.eval(), dict(best_epoch=best_epoch, validation_score=best_score, history=history)


def fit_diffusion(train, val, norm, *, seed, epochs, historical=False):
    x, y, x_val, y_val = training_arrays(train, val, norm)
    y = torch.clamp(y, -12, 12)
    y_val = torch.clamp(y_val, -12, 12)
    seed += 30
    torch.manual_seed(seed + 100000)
    model = ConditionalDiffusion(x.shape[1])
    optimiser = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    rng = np.random.default_rng(seed + 100100)
    random = torch.Generator(device='cpu').manual_seed(seed + 100200)
    validation_random = torch.Generator(device='cpu').manual_seed(seed + 901001)
    val_t, val_noise = noise_pair(len(x_val), validation_random)
    alphas = schedule()
    sqrt_a, sqrt_other = torch.sqrt(alphas), torch.sqrt(1 - alphas)
    best, best_score, best_epoch, history = None, float('inf'), 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(x))
        for offset in range(0, len(order), 2048):
            batch = order[offset:offset + 2048]
            features, outcomes = x[batch], y[batch]
            t, eps = noise_pair(len(batch), random)
            loss = diffusion_loss(model, features, outcomes, t, eps, sqrt_a, sqrt_other)
            t_rep, eps_rep = noise_pair(4 * len(batch), random)
            rep_x = features[:, None, :].expand(-1, 4, -1).reshape(len(batch) * 4, -1)
            rep_y = outcomes[:, None, :].expand(-1, 4, -1).reshape(len(batch) * 4, -1)
            clouds = diffusion_loss(model, rep_x, rep_y, t_rep, eps_rep, sqrt_a, sqrt_other,
                                    return_x0=True).reshape(len(batch), 4, 2)
            risk = torch.sum((clouds - outcomes[:, None, :]).square(), dim=-1)
            loss = loss + .03 * torch.mean(torch.min(risk, dim=1).values)
            scatter = torch.sqrt(torch.mean(torch.var(clouds, dim=1, unbiased=False), dim=-1) + 1e-8)
            loss = loss + .0005 * F.relu(.05 - scatter).square().mean()
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimiser.step()
        model.eval()
        with torch.no_grad():
            score = float(diffusion_loss(model, x_val, y_val, val_t, val_noise, sqrt_a, sqrt_other))
        best, best_score, best_epoch = restore_best(model, best, best_score, best_epoch, history, score, 1e-5)
        if historical and (epoch - best_epoch >= 14 or (epoch == 56 and not permits_extension(history, best_epoch))):
            break
    model.load_state_dict(best)
    return model.eval(), dict(best_epoch=best_epoch, validation_score=best_score, history=history)


def keyed_random(domain, seed, example_id):
    key = f'{domain}|{seed}|{example_id}'.encode()
    return np.random.default_rng(int.from_bytes(sha256(key).digest()[:16], 'little'))


def random_cloud(ids, seed):
    return np.stack([keyed_random('coverage_K64_initial_v4', seed, i).standard_normal((CANDIDATES, 2),
                                                                                   dtype=np.float32) for i in ids])


@torch.no_grad()
def sample_mixture(model, norm, issued, *, seed, historical=False):
    x = norm.features(issued['features'])
    result, means = [], []
    for start in range(0, len(x), 1536):
        stop = min(start + 1536, len(x))
        log_prob, mu, log_std, rho = [z.numpy() for z in model(torch.from_numpy(x[start:stop]))]
        probabilities = np.exp(log_prob)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        cdf = np.cumsum(probabilities, axis=1)
        cdf[:, -1] = 1.
        ids = issued['example_id'][start:stop]
        eps = random_cloud(ids, seed)
        uniform = np.stack([keyed_random('coverage_MDN_component_assignment_20261106', seed, i).random(CANDIDATES)
                            for i in ids])
        component = (uniform[:, :, None] > cdf[:, None, :]).sum(axis=2)
        rows = np.arange(stop - start)[:, None]
        correlation = rho[rows, component]
        z = np.stack((eps[:, :, 0], correlation * eps[:, :, 0]
                      + np.sqrt(1 - correlation * correlation) * eps[:, :, 1]), axis=2)
        residuals = mu[rows, component] + np.exp(log_std[rows, component]) * z
        proposal = issued['proposal_px'][start:stop]
        # Both routes use the same affine transformation. Preserve their original
        # float32 addition order for exact comparison with each saved experiment.
        scaled = residuals * norm.residual_std
        if historical:
            result.append(proposal[:, None] + (scaled + norm.residual_mean))
        else:
            result.append(proposal[:, None] + scaled + norm.residual_mean)
        means.append(proposal + (probabilities[:, :, None] * mu).sum(axis=1) * norm.residual_std + norm.residual_mean)
    return np.concatenate(result).astype(np.float32), np.concatenate(means).astype(np.float32)


@torch.no_grad()
def sample_diffusion(model, norm, issued, *, seed, steps=16, scale=1.1):
    x = torch.from_numpy(norm.features(issued['features']))
    indices = np.linspace(TIMESTEPS - 1, 0, steps, dtype=np.int64)
    alphas = schedule()
    chunks = []
    for start in range(0, len(x), 1536):
        xb = x[start:start + 1536]
        n = len(xb)
        ids = issued['example_id'][start:start + n]
        z = scale * torch.from_numpy(random_cloud(ids, seed)).reshape(n * CANDIDATES, 2)
        context = xb[:, None, :].repeat(1, CANDIDATES, 1).reshape(n * CANDIDATES, -1)
        for pos, index in enumerate(indices):
            time = torch.full((n * CANDIDATES, 1), (int(index) + 1) / TIMESTEPS)
            eps = model(context, z, time)
            a = alphas[int(index)]
            x0 = ((z - torch.sqrt(1 - a) * eps) / torch.sqrt(a).clamp_min(1e-5)).clamp(-8, 8)
            if pos + 1 < len(indices):
                aa = alphas[int(indices[pos + 1])]
                z = torch.sqrt(aa) * x0 + torch.sqrt(1 - aa) * eps
            else:
                z = x0
        chunks.append(z.reshape(n, CANDIDATES, 2).numpy())
    residuals = clip(np.concatenate(chunks) * norm.residual_std + norm.residual_mean, 1e4)
    return issued['proposal_px'][:, None, :] + residuals
