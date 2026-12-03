"""Verify and load the released displacement inputs for the nominal analysis."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation


PIXEL_METRES = 0.66e-6
CELL_KEYS = ("x", "y", "u", "v")
BEAD_KEYS = (*CELL_KEYS, "d0", "inc", "w0")
INPUT_FILES = {"beads.npz", "cells.npz", "domain.npz", "mesh.npz"}
INTERPOLATION_FILE = "interpolation.npz"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_manifest(input_directory):
    """Read the input manifest. Frame and recording ordinals start at zero."""
    manifest_path = Path(input_directory) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["schema_version"] != 1:
        raise ValueError(f"{manifest_path}: unsupported input format")
    recordings = manifest["recordings"]
    if not recordings or len(recordings) != len({item["id"] for item in recordings}):
        raise ValueError(f"{manifest_path}: missing or duplicate recording IDs")
    for ordinal, item in enumerate(recordings):
        name = f'{item["condition"]}/{item["island"]}'
        if (
            item["ordinal"] != ordinal
            or item["id"] != name
            or len(Path(name).parts) != 2
            or Path(name).is_absolute()
            or ".." in Path(name).parts
            or item["frames"] < 1
        ):
            raise ValueError(f"{manifest_path}: invalid recording entry {item}")
    return manifest


def align_domain(binary_image, x, y, d0):
    """Sample a one-based image mask on the bead grid and dilate by six cells."""
    row_indices = y[:, 0].astype(np.intp) - 1
    column_indices = x[0, :].astype(np.intp) - 1
    step = int(np.asarray(d0).item())
    if (
        step < 1
        or not np.all(x == column_indices + 1)
        or not np.all(y == row_indices[:, None] + 1)
        or not np.all(np.diff(column_indices) == step)
        or not np.all(np.diff(row_indices) == step)
        or row_indices[0] < 0
        or row_indices[-1] >= binary_image.shape[0]
        or column_indices[0] < 0
        or column_indices[-1] >= binary_image.shape[1]
    ):
        raise ValueError("The bead grid does not match the declared image sampling.")
    row_offset, column_offset = np.ogrid[-6:7, -6:7]
    disk = row_offset**2 + column_offset**2 <= 6**2
    return binary_dilation(binary_image[np.ix_(row_indices, column_indices)], structure=disk)


def mesh_points(x, y, domain):
    """Return coordinates in the archived mesh's column-major order, in metres."""
    selected = domain.ravel(order="F")
    return np.column_stack((x.ravel(order="F")[selected], y.ravel(order="F")[selected])) * PIXEL_METRES


def _read_npz(path, expected_keys):
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(expected_keys):
            raise ValueError(f"{path}: unexpected array names {archive.files}")
        return {key: archive[key] for key in expected_keys}


def _validate_vectors(arrays, label):
    x, y, u, v = (arrays[key] for key in CELL_KEYS)
    if (
        x.ndim != 2
        or x.shape != y.shape
        or u.ndim != 3
        or u.shape != v.shape
        or u.shape[:2] != x.shape
        or any(array.dtype != np.dtype("float64") for array in (x, y, u, v))
    ):
        raise ValueError(f"{label}: inconsistent coordinates or displacements")


def load_recording(input_directory, recording):
    """Load an ID or manifest-record dict from an extracted input archive.

    Displacements use the original (row, column, time) convention and full
    image masks are indexed as (time, row, column). Mesh node and optional
    interpolation indices are zero-based. The frame mesh mask is on the bead
    grid. Cell and bead coordinates retain their original one-based pixels.
    """
    input_directory = Path(input_directory)
    manifest = load_manifest(input_directory)
    name = recording["id"] if isinstance(recording, dict) else recording
    entry = next((item for item in manifest["recordings"] if item["id"] == name), None)
    if entry is None:
        raise ValueError(f"Unknown input recording {name!r}")
    path = input_directory / name
    checksums = entry["sha256"]
    committed_files = set(checksums)
    complete_files = INPUT_FILES | {INTERPOLATION_FILE}
    accepted_files = (complete_files,) if INTERPOLATION_FILE in manifest["files"] else (INPUT_FILES, complete_files)
    if committed_files not in accepted_files:
        raise ValueError(f"{name}: unexpected input files {sorted(committed_files)}")
    for filename, digest in checksums.items():
        if sha256(path / filename) != digest:
            raise ValueError(f"{path / filename}: SHA-256 mismatch")

    cell = _read_npz(path / "cells.npz", CELL_KEYS)
    bead = _read_npz(path / "beads.npz", BEAD_KEYS)
    _validate_vectors(cell, f"{name} cell")
    _validate_vectors(bead, f"{name} bead")
    for key in ("d0", "inc", "w0"):
        value = bead[key]
        if value.shape != (1, 1) or value.dtype != np.dtype("float64") or not np.isfinite(value).all():
            raise ValueError(f"{name}: invalid acquisition parameter {key}")
    domain = _read_npz(path / "domain.npz", ("domain",))["domain"]
    mesh = _read_npz(path / "mesh.npz", ("triangle_offsets", "triangles"))
    offsets = mesh["triangle_offsets"]
    triangles = mesh["triangles"]
    x, y = bead["x"], bead["y"]
    frames = entry["frames"]
    if (
        bead["u"].shape[-1] != frames
        or domain.ndim != 3
        or domain.dtype != np.dtype("bool")
        or list(domain.shape) != entry["domain_shape"]
        or list(x.shape) != entry["bead_grid_shape"]
        or list(cell["u"].shape) != entry["cell_displacement_shape"]
        or offsets.shape != (frames + 1,)
        or offsets.dtype != np.dtype("uint32")
        or offsets[0] != 0
        or offsets[-1] != len(triangles)
        or np.any(offsets[1:] <= offsets[:-1])
        or triangles.ndim != 2
        or triangles.shape[1] != 3
        or triangles.dtype != np.dtype("uint32")
    ):
        raise ValueError(f"{name}: inconsistent frame count, grid dimensions or triangle indices")

    interpolation = None
    if INTERPOLATION_FILE in checksums:
        interpolation = _read_npz(path / INTERPOLATION_FILE, ("interpolation",))["interpolation"]
        if interpolation.shape != (frames, *x.shape, 3) or interpolation.dtype != np.dtype("int32"):
            raise ValueError(f"{name}: inconsistent interpolation geometry")

    meshes = []
    for frame, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:])):
        aligned = align_domain(domain[frame], x, y, bead["d0"])
        points = mesh_points(x, y, aligned)
        frame_triangles = triangles[start:stop]
        if frame_triangles.max() >= len(points):
            raise ValueError(f"{name} frame {frame}: triangle node index outside the mesh")
        frame_mesh = {"domain": aligned, "triangles": frame_triangles, "points_m": points}
        if interpolation is not None:
            frame_mesh["interpolation"] = interpolation[frame]
        meshes.append(frame_mesh)
    return {"cell": cell, "bead": bead, "domain": domain, "meshes": tuple(meshes)}
