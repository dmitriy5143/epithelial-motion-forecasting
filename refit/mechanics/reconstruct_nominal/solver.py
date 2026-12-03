"""Nominal Fourier traction microscopy and plane-stress monolayer inversion.

The archived bead displacement vectors and grid coordinates are in image
pixels. Frozen finite-element and interpolation connectivity preserve the
original island geometry. The outputs are in pascals on the bead grid.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


PIXEL_UM = 0.66
SUBSTRATE_MODULUS_PA = 6000.0
SUBSTRATE_POISSON = 0.48
MONOLAYER_POISSON = 0.30
MONOLAYER_THICKNESS_M = 5e-6


def _spatial_frequency(count, spacing):
    # The Nyquist mode is positive in the source Fourier convention.
    negative_start = -((count - 1) // 2)
    modes = np.r_[0:count // 2 + 1, negative_start:0]
    return (2 * np.pi / count / spacing) * modes


def _traction(u, v, grid_spacing_px):
    """Apply the inverse surface Green tensor to reflected displacements."""
    rows, cols = u.shape
    spacing = grid_spacing_px * PIXEL_UM
    padded_u = np.pad(u * PIXEL_UM, ((rows, rows), (cols, cols)), mode="symmetric")
    padded_v = np.pad(v * PIXEL_UM, ((rows, rows), (cols, cols)), mode="symmetric")
    u_hat = np.fft.fft2(padded_u)
    v_hat = np.fft.fft2(padded_v)

    kx = _spatial_frequency(3 * cols, spacing)[None, :]
    ky = _spatial_frequency(3 * rows, spacing)[:, None]
    k = np.sqrt(kx**2 + ky**2)
    k[0, 0] = 1.0
    nu = SUBSTRATE_POISSON
    scale = 2 * (1 + nu)
    gxx = (kx**2 / (1 - nu) + ky**2) / (scale * k)
    gyy = (kx**2 + ky**2 / (1 - nu)) / (scale * k)
    gxy = nu * kx * ky / ((1 - nu) * scale * k)
    if rows % 2 == 0:
        gxy[3 * rows // 2, :] = 0.0
    if cols % 2 == 0:
        gxy[:, 3 * cols // 2] = 0.0

    # The zero mode is the finite-area compliance of the reflected domain.
    half_x = 3 * cols * spacing / 2
    half_y = 3 * rows * spacing / 2
    diagonal = np.sqrt(half_x**2 + half_y**2)
    lx = np.log(diagonal + half_x) - np.log(diagonal - half_x)
    ly = np.log(diagonal + half_y) - np.log(diagonal - half_y)
    gxx[0, 0] = np.pi / (scale * (half_y * lx + (1 - nu) * half_x * ly))
    gyy[0, 0] = np.pi / (scale * ((1 - nu) * half_y * lx + half_x * ly))
    center = (slice(rows, 2 * rows), slice(cols, 2 * cols))
    tx = np.fft.ifft2(gxx * u_hat + gxy * v_hat).real[center]
    ty = np.fft.ifft2(gxy * u_hat + gyy * v_hat).real[center]
    return tx * SUBSTRATE_MODULUS_PA, ty * SUBSTRATE_MODULUS_PA


def _equilibrate(tx, ty, x, y, domain):
    """Return island tractions after the four nominal moment/force passes."""
    rows = domain.any(axis=1)
    cols = domain.any(axis=0)
    center_x = ((x * domain).sum(axis=1)[rows] / domain.sum(axis=1)[rows]).mean()
    center_y = ((y * domain).sum(axis=0)[cols] / domain.sum(axis=0)[cols]).mean()
    inside = domain.T
    dx, dy = x.T[inside] - center_x, y.T[inside] - center_y
    radius = np.sqrt(dx**2 + dy**2)
    if np.any(radius == 0):
        raise ValueError("The nominal moment correction is undefined at the domain center")
    angle = np.arctan2(dy, dx)
    sin_angle, cos_angle = np.sin(angle), np.cos(angle)
    force_x, force_y = tx.T[inside], ty.T[inside]
    for _ in range(4):
        radial = force_x * cos_angle + force_y * sin_angle
        angular = -force_x * sin_angle + force_y * cos_angle
        angular -= (angular * radius).mean() / radius
        force_x = radial * cos_angle - angular * sin_angle
        force_y = radial * sin_angle + angular * cos_angle
        force_x -= force_x.mean()
        force_y -= force_y.mean()
    return force_x, force_y


def _mesh_elements(points, triangles):
    """Keep the frozen finite elements with usable signed area."""
    x, y = points[triangles].transpose(2, 1, 0)
    x1, x2, x3 = x
    y1, y2, y3 = y
    area = ((x2 * y3 - x3 * y2) + (x3 * y1 - x1 * y3) + (x1 * y2 - x2 * y1)) / 2
    keep = area >= 1e-6 * np.median(area)
    area = area[keep]
    if not len(area) or np.any(area <= 0):
        raise ValueError("The frozen grid must contain positively oriented finite elements")
    elements = triangles[keep]
    x1, x2, x3 = x[:, keep]
    y1, y2, y3 = y[:, keep]
    inverse_double_area = 1 / (2 * area[:, None])
    dx = np.column_stack((y2 - y3, y3 - y1, y1 - y2)) * inverse_double_area
    dy = np.column_stack((x3 - x2, x1 - x3, x2 - x1)) * inverse_double_area
    strain = np.zeros((len(elements), 3, 6))
    strain[:, 0, ::2] = dx
    strain[:, 1, 1::2] = dy
    strain[:, 2, ::2] = dy
    strain[:, 2, 1::2] = dx
    centroids = np.column_stack(((x1 + x2 + x3) / 3, (y1 + y2 + y3) / 3))
    return elements, area, strain, centroids


def _plane_stress(points, triangles, force_x, force_y):
    """Solve the linear triangular finite-element problem in SI units."""
    elements, area, strain, centroids = _mesh_elements(points, triangles)
    bulk = 1 / (3 * (1 - 2 * MONOLAYER_POISSON))
    shear = 1 / (2 * (1 + MONOLAYER_POISSON))
    # Each constant material parameter is averaged over the three nodes.
    bulk = (bulk + bulk + bulk) / 3
    shear = (shear + shear + shear) / 3
    thickness = (3 * MONOLAYER_THICKNESS_M) / 3
    constitutive = (2 * shear / (3 * bulk + 4 * shear)) * np.array([
        [6 * bulk + 2 * shear, 3 * bulk - 2 * shear, 0],
        [3 * bulk - 2 * shear, 6 * bulk + 2 * shear, 0],
        [0, 0, (3 * bulk + 4 * shear) / 2],
    ])
    element_stiffness = ((area * thickness)[:, None, None] * strain.transpose(0, 2, 1))
    element_stiffness = element_stiffness @ constitutive @ strain
    element_dofs = (2 * elements[:, :, None] + np.arange(2)).reshape(-1, 6)
    n_dofs = 2 * len(points)
    row_ids = np.broadcast_to(element_dofs[:, :, None], element_stiffness.shape)
    column_ids = np.broadcast_to(element_dofs[:, None, :], element_stiffness.shape)
    stiffness = coo_matrix(
        (element_stiffness.ravel(), (row_ids.ravel(), column_ids.ravel())),
        shape=(n_dofs, n_dofs),
    ).tocsc()
    x, y = points.T
    grid_spacing = np.unique(x)[1] - np.min(x)
    left_nodes = np.flatnonzero(abs(x - x.min()) < 1e-6 * grid_spacing)
    right_nodes = np.flatnonzero(abs(x - x.max()) < 1e-6 * grid_spacing)
    left = left_nodes[np.argmin(abs(y[left_nodes] - y[left_nodes].mean()))]
    right = right_nodes[np.argmin(abs(y[right_nodes] - y[right_nodes].mean()))]
    free = np.ones(n_dofs, dtype=bool)
    free[[2 * left + 1, 2 * right + 1, 2 * right]] = False
    force = -np.column_stack((force_x, force_y)).ravel() * grid_spacing**2
    displacement = np.zeros(n_dofs)
    displacement[free] = spsolve(stiffness[free, :][:, free], force[free], use_umfpack=False)
    stress = (constitutive @ strain @ displacement[element_dofs, None]).squeeze(axis=2)
    if not np.all(np.isfinite(stress)):
        raise ValueError("The frozen finite-element system did not produce finite stresses")
    return centroids, stress


def _render_stress(centroids, stress, x, y, interpolation):
    valid = interpolation[..., 0] >= 0
    vertices = interpolation[valid]
    p0, p1, p2 = centroids[vertices].transpose(1, 0, 2)
    xs, ys = (p1 - p0).T
    xt, yt = (p2 - p0).T
    xq, yq = (np.column_stack((x[valid], y[valid])) - p0).T
    determinant = xs * yt - xt * ys
    if np.any(determinant == 0):
        raise ValueError("A frozen interpolation face has zero area")
    alpha = ((xq * yt - xt * yq) / determinant)[:, None]
    beta = ((xs * yq - xq * ys) / determinant)[:, None]
    s0, s1, s2 = stress[vertices].transpose(1, 0, 2)
    rendered = np.zeros(x.shape + (3,))
    rendered[valid] = s0 + alpha * (s1 - s0) + beta * (s2 - s0)
    return rendered[..., 0], rendered[..., 1], rendered[..., 2]


def reconstruct_frame(u, v, x, y, domain, triangles, interpolation):
    """Return (tx, ty, Sxx, Syy, Sxy) on a frozen nominal island grid.

    `u`, `v`, `x`, `y` are matching square 2-D arrays in original pixels.
    `domain` is a boolean mask on that grid. `triangles` indexes masked grid
    nodes in column-major order. `interpolation` has shape (rows, cols, 3)
    and identifies three element centroids for each grid point, with -1 for
    grid points outside the interpolation support. Both index arrays are
    zero-based and contain numerical geometry only.
    """
    u, v, x, y = (np.asarray(field, dtype=float) for field in (u, v, x, y))
    domain = np.asarray(domain, dtype=bool)
    triangles = np.asarray(triangles)
    interpolation = np.asarray(interpolation)
    if u.ndim != 2 or u.shape[0] != u.shape[1] or u.shape[0] < 2:
        raise ValueError("The frozen protocol requires a square two-dimensional grid")
    if any(field.shape != u.shape for field in (v, x, y, domain)):
        raise ValueError("Displacements, coordinates and domain must share a grid")
    if any(not np.all(np.isfinite(field)) for field in (u, v, x, y)):
        raise ValueError("Displacements and coordinates must be finite")
    spacing = x[0, 1] - x[0, 0]
    if (spacing <= 0 or not np.allclose(np.diff(x, axis=1), spacing)
            or not np.allclose(np.diff(y, axis=0), spacing)
            or not np.allclose(x, x[:1, :]) or not np.allclose(y, y[:, :1])):
        raise ValueError("The coordinates must describe an equally spaced image grid")
    if (triangles.ndim != 2 or triangles.shape[1] != 3 or len(triangles) == 0
            or not np.issubdtype(triangles.dtype, np.integer)
            or np.min(triangles) < 0 or np.max(triangles) >= domain.sum()):
        raise ValueError("Mesh triangles must index the masked grid nodes")
    if (interpolation.shape != x.shape + (3,)
            or not np.issubdtype(interpolation.dtype, np.integer)
            or np.min(interpolation) < -1
            or np.any(np.any(interpolation == -1, axis=2) != np.all(interpolation == -1, axis=2))):
        raise ValueError("Frozen interpolation must supply three centroid indices or three -1 values per grid point")
    tx, ty = _traction(u, v, spacing)
    force_x, force_y = _equilibrate(tx, ty, x, y, domain)
    x_m, y_m = x * (PIXEL_UM * 1e-6), y * (PIXEL_UM * 1e-6)
    points = np.column_stack((x_m.T[domain.T], y_m.T[domain.T]))
    centroids, stress = _plane_stress(points, triangles, force_x, force_y)
    if np.max(interpolation) >= len(centroids):
        raise ValueError("Interpolation references nonexistent finite-element centroids")
    return tx, ty, *_render_stress(centroids, stress, x_m, y_m, interpolation)
