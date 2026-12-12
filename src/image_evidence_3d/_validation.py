"""Numerical boundaries shared by the geometry solvers."""
from functools import wraps
from numbers import Real

import numpy as np


class GeometryError(ValueError):
    """Invalid inputs or geometry that does not identify a finite estimate."""


def numeric_guard(function):
    @wraps(function)
    def checked(*args, **kwargs):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                return function(*args, **kwargs)
        except (FloatingPointError, np.linalg.LinAlgError, OverflowError) as error:
            raise GeometryError("Geometry is numerically singular or outside float64 range") from error
    return checked


def array(value, name, *, shape=None, columns=None):
    try:
        raw = np.asarray(value)
        if raw.dtype.kind not in "iuf":
            raise GeometryError(f"{name} must contain real numbers")
        result = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise GeometryError(f"{name} must be a finite numeric array") from error
    if not np.isfinite(result).all():
        raise GeometryError(f"{name} must contain finite values")
    if shape is not None and result.shape != shape:
        raise GeometryError(f"{name} must have shape {shape}")
    if columns is not None and (result.ndim != 2 or result.shape[1] != columns or not len(result)):
        raise GeometryError(f"{name} must have shape (N, {columns}) with N >= 1")
    return result.copy()


def positive(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise GeometryError(f"{name} must be a positive finite number")
    result = float(value)
    if not np.isfinite(result) or result <= 0:
        raise GeometryError(f"{name} must be a positive finite number")
    return result


def label(value, name):
    if not isinstance(value, str) or not value.strip():
        raise GeometryError(f"{name} must be a nonempty string")
    return value.strip()


def unit(vector, name, *, tolerance=1e-12):
    scale = np.max(np.abs(vector))
    if scale == 0:
        raise GeometryError(f"{name} is degenerate")
    scaled = vector / scale
    size = np.linalg.norm(scaled)
    if size <= tolerance:
        raise GeometryError(f"{name} is degenerate")
    return scaled / size


def camera_matrix(value, name):
    camera = array(value, name, shape=(3, 4))
    scale = np.max(np.abs(camera))
    if scale == 0:
        raise GeometryError(f"{name} must be a full-rank pinhole camera")
    camera /= scale
    singular = np.linalg.svd(camera[:, :3], compute_uv=False)
    if singular[-1] <= singular[0] * 1e-12:
        raise GeometryError(f"{name} must have a nonsingular 3x3 camera block")
    # For K[R|t] with conventional K[2] == [0, 0, 1], this restores
    # camera-axis depth units and preserves the supplied forward direction.
    camera /= np.linalg.norm(camera[2, :3])
    return camera


def readonly(value):
    result = np.array(value, dtype=np.float64, copy=True)
    result.flags.writeable = False
    return result
