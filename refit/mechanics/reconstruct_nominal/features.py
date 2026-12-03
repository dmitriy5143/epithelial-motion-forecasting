"""Rebuild the nominal Fig 4B predictors from aligned traction and stress maps."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter


PIXEL_UM = 0.66
INTERVAL_MIN = 10.0
HISTORY = 3
GRID_STRIDE = 6
SCALES = (1, 2, 4, 8)
EPS = 1e-8
CONDITIONS = ('low_density', 'high_density', 'cytod', 'cn03_1_4', 'cn03_5_8')
MECHANICS_FIELDS = ('tx', 'ty', 'Sxx', 'Syy', 'Sxy')
DIFFERENCES = {
    'traction_delta_x': 'traction_x',
    'traction_delta_y': 'traction_y',
    'traction_delta_magnitude': 'traction_magnitude',
    'stress_delta_mean': 'stress_mean',
    'stress_delta_deviator': 'stress_deviator',
    'stress_delta_xy': 'stress_xy',
}


@lru_cache(maxsize=1)
def columns():
    schema = json.loads((Path(__file__).resolve().parents[1] / 'columns.json').read_text())
    return tuple(schema['kinematic']), tuple(schema['mechanical'])


def condition_values(condition, island):
    if condition not in CONDITIONS or not island.startswith('island'):
        raise ValueError(f'Unexpected condition or island: {condition}/{island}.')
    cytod = condition == 'cytod'
    cn03 = condition.startswith('cn03')
    treated = (cytod and int(island.removeprefix('island')) >= 4) or condition == 'cn03_5_8'
    return {
        'is_high_density': float(condition == 'high_density'),
        'is_cytod': float(cytod),
        'is_cn03': float(cn03),
        'is_treated': float(treated),
        'is_phase2': float(cytod or cn03),
    }


def time_last(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 2:
        return values[..., None]
    if values.ndim != 3:
        raise ValueError(f'A measured field must be 2-D or time-last 3-D: {values.shape}.')
    return values


def component_gradients(x, y, spacing, prefix):
    dx_dy, dx_dx = np.gradient(x, spacing, spacing)
    dy_dy, dy_dx = np.gradient(y, spacing, spacing)
    return {
        f'{prefix}_div': dx_dx + dy_dy,
        f'{prefix}_curl': dy_dx - dx_dy,
        f'{prefix}_shear_normal': dx_dx - dy_dy,
        f'{prefix}_shear_offdiag': dx_dy + dy_dx,
        f'{prefix}_grad_norm': np.sqrt(dx_dx**2 + dx_dy**2 + dy_dx**2 + dy_dy**2),
    }


def project_maps(map_x, map_y, cell_x, cell_y):
    x_axis = np.asarray(map_x[0, :], dtype=np.float64)
    y_axis = np.asarray(map_y[:, 0], dtype=np.float64)
    if (not np.array_equal(map_x, np.broadcast_to(x_axis, map_x.shape))
            or not np.array_equal(map_y, np.broadcast_to(y_axis[:, None], map_y.shape))
            or np.any(np.diff(x_axis) <= 0) or np.any(np.diff(y_axis) <= 0)):
        raise ValueError('The mechanical grid must be increasing and rectilinear.')
    query = np.column_stack((cell_y.ravel(), cell_x.ravel()))

    def interpolate(field):
        linear = RegularGridInterpolator(
            (y_axis, x_axis), field, bounds_error=False, fill_value=np.nan,
        )
        return linear(query).reshape(cell_x.shape)

    return interpolate


def mechanics_features(traction, spacing):
    tx, ty, sxx, syy, sxy = traction
    stress_mean = (sxx + syy) / 2.0
    stress_deviator = (sxx - syy) / 2.0
    angle2 = np.arctan2(sxy, stress_deviator)
    gradients = component_gradients(tx, ty, spacing, 'traction')
    mean_y, mean_x = np.gradient(stress_mean, spacing, spacing)
    _, sxx_x = np.gradient(sxx, spacing, spacing)
    sxy_y, sxy_x = np.gradient(sxy, spacing, spacing)
    syy_y, _ = np.gradient(syy, spacing, spacing)
    stress_div_x = sxx_x + sxy_y
    stress_div_y = sxy_x + syy_y
    thickness_um = 5.0
    balance_x = stress_div_x + tx / thickness_um
    balance_y = stress_div_y + ty / thickness_um
    return {
        'traction_x': tx,
        'traction_y': ty,
        'traction_magnitude': np.hypot(tx, ty),
        'traction_div': gradients['traction_div'],
        'traction_curl': gradients['traction_curl'],
        'traction_grad_norm': gradients['traction_grad_norm'],
        'stress_xx': sxx,
        'stress_yy': syy,
        'stress_xy': sxy,
        'stress_mean': stress_mean,
        'stress_deviator': stress_deviator,
        'stress_shear_magnitude': np.sqrt(stress_deviator**2 + sxy**2),
        'stress_principal_cos2': np.cos(angle2),
        'stress_principal_sin2': np.sin(angle2),
        'stress_grad_norm': np.hypot(mean_x, mean_y),
        'stress_div_x': stress_div_x,
        'stress_div_y': stress_div_y,
        'force_balance_x': balance_x,
        'force_balance_y': balance_y,
        'force_balance_magnitude': np.hypot(balance_x, balance_y),
    }


def smoothed_features(maps, interpolate, radial_x, radial_y, sigma):
    tx, ty, sxx, syy, sxy = (
        interpolate(gaussian_filter(field, sigma=sigma, mode='nearest')) for field in maps
    )
    return {
        f'traction_x_s{sigma}': tx,
        f'traction_y_s{sigma}': ty,
        f'traction_magnitude_s{sigma}': np.hypot(tx, ty),
        f'traction_radial_s{sigma}': tx * radial_x + ty * radial_y,
        f'traction_tangential_s{sigma}': tx * -radial_y + ty * radial_x,
        f'stress_mean_s{sigma}': (sxx + syy) / 2.0,
        f'stress_deviator_s{sigma}': (sxx - syy) / 2.0,
        f'stress_xy_s{sigma}': sxy,
        f'stress_rr_s{sigma}': sxx * radial_x**2 + 2.0 * sxy * radial_x * radial_y + syy * radial_y**2,
        f'stress_tt_s{sigma}': sxx * radial_y**2 - 2.0 * sxy * radial_x * radial_y + syy * radial_x**2,
        f'stress_rt_s{sigma}': (
            radial_x * radial_y * (syy - sxx) + (radial_x**2 - radial_y**2) * sxy
        ),
    }


def interactions(mechanics, vx, vy, radial_x, radial_y, domain):
    traction_x, traction_y = mechanics['traction_x'], mechanics['traction_y']
    speed = np.maximum(np.hypot(vx, vy), EPS)
    traction_norm = np.maximum(mechanics['traction_magnitude'], EPS)
    dot = traction_x * vx + traction_y * vy
    velocity_angle = np.arctan2(vy, vx)
    stress_angle = 0.5 * np.arctan2(mechanics['stress_xy'], mechanics['stress_deviator'])
    valid = domain & np.isfinite(mechanics['traction_magnitude'])
    radial = traction_x[valid] * radial_x[valid] + traction_y[valid] * radial_y[valid]
    tangential = traction_x[valid] * -radial_y[valid] + traction_y[valid] * radial_x[valid]
    return {
        'traction_velocity_dot': dot,
        'traction_velocity_cross': traction_x * vy - traction_y * vx,
        'traction_velocity_cosine': dot / (traction_norm * speed),
        'stress_velocity_alignment': np.cos(2.0 * (stress_angle - velocity_angle)),
        'global_traction_radial_mean': np.full(vx.shape, float(np.nanmean(radial))),
        'global_traction_tangential_mean': np.full(vx.shape, float(np.nanmean(tangential))),
        'global_traction_magnitude_mean': np.full(
            vx.shape, float(np.nanmean(mechanics['traction_magnitude'][valid])),
        ),
        'global_stress_mean': np.full(vx.shape, float(np.nanmean(mechanics['stress_mean'][valid]))),
        'global_stress_anisotropy_mean': np.full(
            vx.shape, float(np.nanmean(mechanics['stress_shear_magnitude'][valid])),
        ),
    }


def kinematic_features(vx, vy, frame, spacing, distance, centered_x, centered_y,
                       radius, issue, frames, metadata):
    lag1_x, lag2_x, lag3_x = (vx[..., frame - lag] for lag in (1, 2, 3))
    lag1_y, lag2_y, lag3_y = (vy[..., frame - lag] for lag in (1, 2, 3))
    return {
        'vel_lag1_x': lag1_x,
        'vel_lag1_y': lag1_y,
        'vel_lag1_speed': np.hypot(lag1_x, lag1_y),
        'vel_lag2_x': lag2_x,
        'vel_lag2_y': lag2_y,
        'vel_lag3_x': lag3_x,
        'vel_lag3_y': lag3_y,
        'vel_accel_x': lag1_x - lag2_x,
        'vel_accel_y': lag1_y - lag2_y,
        **component_gradients(lag1_x, lag1_y, spacing, 'flow'),
        'boundary_distance_um': distance,
        'x_centered': centered_x,
        'y_centered': centered_y,
        'radius_norm': radius,
        'frame_norm': np.full(lag1_x.shape, frame / max(vx.shape[-1] - 1, 1)),
        'issue_frame_norm': np.full(lag1_x.shape, issue / max(frames - 1, 1)),
        **{name: np.full(lag1_x.shape, value) for name, value in metadata.items()},
    }


def build_island_features(condition, island, cell, domain, maps):
    """Return one island's features, innovations, and (issue, y, x) row keys."""
    metadata = condition_values(condition, island)
    x, y = (np.asarray(cell[key], dtype=np.float64) for key in ('x', 'y'))
    vx, vy = (time_last(cell[key]) * PIXEL_UM / INTERVAL_MIN for key in ('u', 'v'))
    domain = np.asarray(domain) > 0
    fields = tuple(time_last(maps[key]) for key in MECHANICS_FIELDS)
    if vx.shape != vy.shape or vx.shape[:2] != x.shape or x.shape != y.shape or domain.ndim != 3:
        raise ValueError('The velocity, coordinate and domain grids are inconsistent.')
    if any(field.shape != (*maps['x'].shape, len(domain)) for field in fields):
        raise ValueError('The mechanical fields and imaging timeline are inconsistent.')
    if maps['x'].shape != maps['y'].shape:
        raise ValueError('The mechanical coordinate grids have different shapes.')
    interpolate = project_maps(maps['x'], maps['y'], x, y)

    start = 6 if metadata['is_phase2'] else 0
    raw_start = len(domain) - vx.shape[-1] - 1
    offset = start - raw_start
    if not 0 <= offset < vx.shape[-1] or raw_start < 0:
        raise ValueError(f'Cannot align cell motion to the imaging timeline for {condition}/{island}.')
    vx, vy = vx[..., offset:], vy[..., offset:]
    spacing = float(np.median(np.diff(x[0]))) * PIXEL_UM
    grid_y, grid_x = np.indices(x.shape)
    stride = (grid_y % GRID_STRIDE == 0) & (grid_x % GRID_STRIDE == 0)
    image_y = np.clip(np.rint(y).astype(np.int64) - 1, 0, domain.shape[1] - 1)
    image_x = np.clip(np.rint(x).astype(np.int64) - 1, 0, domain.shape[2] - 1)
    centered_x, centered_y = x - float(np.nanmean(x)), y - float(np.nanmean(y))
    radius = np.hypot(centered_x, centered_y)
    radial_x = centered_x / np.maximum(radius, EPS)
    radial_y = centered_y / np.maximum(radius, EPS)
    radius_scale = max(float(np.nanmax(radius)), EPS)
    kinetic_columns, mechanical_columns = columns()
    kinematic_rows, mechanical_rows, targets, keys = [], [], [], []

    @lru_cache(maxsize=2)
    def at_issue(issue):
        maps_at_time = tuple(field[..., issue] for field in fields)
        mechanics = mechanics_features(tuple(map(interpolate, maps_at_time)), spacing)
        for sigma in SCALES:
            mechanics.update(smoothed_features(maps_at_time, interpolate, radial_x, radial_y, sigma))
        return mechanics

    for frame in range(HISTORY, vx.shape[-1]):
        issue = start + frame
        issue_domain = domain[issue]
        valid_domain = issue_domain[image_y, image_x]
        now = at_issue(issue)
        if not (valid_domain & np.isfinite(now['traction_magnitude'])).any():
            continue
        previous = at_issue(issue - 1)
        mechanics = {
            **now,
            **interactions(now, vx[..., frame - 1], vy[..., frame - 1],
                           radial_x, radial_y, valid_domain),
        }
        valid = stride & valid_domain
        for value in mechanics.values():
            valid &= np.isfinite(value)
        # The issue-to-next displacement is used only to define the target and its support.
        dx = vx[..., frame] - vx[..., frame - 1]
        dy = vy[..., frame] - vy[..., frame - 1]
        valid &= (np.isfinite(vx[..., frame]) & np.isfinite(vy[..., frame])
                  & np.isfinite(dx) & np.isfinite(dy))
        if not valid.any():
            continue
        distance = distance_transform_edt(issue_domain)[image_y, image_x] * PIXEL_UM
        kinematic = kinematic_features(
            vx, vy, frame, spacing, distance, centered_x / radius_scale,
            centered_y / radius_scale, radius / radius_scale, issue, len(domain), metadata,
        )
        mechanics.update({name: now[key] - previous[key] for name, key in DIFFERENCES.items()})
        kinematic_rows.append(np.column_stack([kinematic[key][valid] for key in kinetic_columns]))
        mechanical_rows.append(np.column_stack([mechanics[key][valid] for key in mechanical_columns]))
        targets.append(np.column_stack((dx[valid], dy[valid])))
        keys.append(np.column_stack((np.full(valid.sum(), issue), grid_y[valid], grid_x[valid])))

    if not keys:
        raise ValueError(f'No eligible feature rows for {condition}/{island}.')
    # Historically all numerical rows were rounded to float32 before the fit.
    values = {
        'kinematic': np.concatenate(kinematic_rows).astype(np.float32).astype(np.float64),
        'mechanical': np.concatenate(mechanical_rows).astype(np.float32),
        'innovation': np.concatenate(targets).astype(np.float32).astype(np.float64),
        'keys': np.concatenate(keys).astype(np.int32),
    }
    if len(values['keys']) > 40_000:
        raise ValueError('Unexpected island beyond the reference cohort row count limit.')
    if not all(np.isfinite(array).all() for array in values.values()):
        raise ValueError(f'Nonfinite predictors or targets for {condition}/{island}.')
    return values


def assemble_feature_matrices(components, recordings):
    """Combine exact row order with the separate fold-code order in the refit manifest."""
    fold_code = {name: index for index, name in enumerate(recordings)}
    if not components or not set(components) <= fold_code.keys():
        raise ValueError('The reconstructed recordings must belong to the reference cohort.')
    ordered = sorted(components, key=lambda group: (CONDITIONS.index(group.split('/')[0]), group))
    types = ('kinematic', 'mechanical', 'innovation')
    matrices = {key: np.concatenate([components[name][key] for name in ordered]) for key in types}
    groups = np.concatenate([
        np.full(len(components[name]['keys']), fold_code[name], dtype=np.uint8)
        for name in ordered
    ])
    return {**matrices, 'groups': groups}
