"""Projective height transfer from manually supplied image annotations."""
from collections.abc import Mapping

import numpy as np

from ._validation import GeometryError, array, label, numeric_guard, positive, unit
from .results import HeightEstimate


def _hom(point):
    return np.r_[point, 1.0]


def _line(a, b):
    if np.linalg.norm(a - b) <= 1e-12 * max(1.0, np.linalg.norm(a), np.linalg.norm(b)):
        raise GeometryError("A line requires two distinct image points")
    line = np.cross(_hom(a), _hom(b))
    return line / np.linalg.norm(line[:2])


def _vanishing_point(value, name):
    segments = array(value, name)
    if segments.ndim != 3 or segments.shape[1:] != (2, 2) or len(segments) < 2:
        raise GeometryError(f"{name} must have shape (N, 2, 2) with N >= 2")
    lines = np.array([_line(a, b) for a, b in segments])
    # Two rows need the complete right nullspace. Taller inputs do not need
    # an N×N left factor, which would make many annotations needlessly costly.
    _, singular, vt = np.linalg.svd(lines, full_matrices=len(lines) < 3)
    if singular[1] <= singular[0] * 1e-12:
        raise GeometryError(f"{name} does not determine a unique vanishing point")
    return unit(vt[-1], name)


def _intersection(a, b, name):
    first, second = unit(a, name), unit(b, name)
    cross = np.cross(first, second)
    if np.linalg.norm(cross) <= 1e-12:
        raise GeometryError(f"{name} is not uniquely determined")
    return unit(cross, name)


@numeric_guard
def recover_height(image_data: Mapping, reference_height: float, *, length_unit: str = "m") -> HeightEstimate:
    """Estimate upright target height from a reference on the same ground plane.

    ``points`` is a (4, 2) array: reference base/top, target base/top.
    ``ground_x``, ``ground_y`` and ``vertical`` each contain at least two
    (2, 2) endpoint pairs describing parallel world lines. Coordinates must
    use the same undistorted pinhole image (x right, y down; pixels).
    The output inherits the positive reference height's physical unit.

    These annotations and shared-plane/upright assumptions are supplied,
    not detected or verified. Degenerate constructions raise GeometryError.
    Vertical vanishing points at infinity are supported.
    """
    reference_height = positive(reference_height, "reference_height")
    length_unit = label(length_unit, "length_unit")
    if not isinstance(image_data, Mapping):
        raise GeometryError("image_data must be a mapping of image annotations")
    required = {"points", "ground_x", "ground_y", "vertical"}
    if not required <= image_data.keys():
        raise GeometryError("image_data requires points, ground_x, ground_y and vertical")
    br, tr, bt, tt = array(image_data["points"], "points", shape=(4, 2))
    _line(br, tr)
    _line(bt, tt)
    vx = _vanishing_point(image_data["ground_x"], "ground_x")
    vy = _vanishing_point(image_data["ground_y"], "ground_y")
    vv = _vanishing_point(image_data["vertical"], "vertical")
    horizon = _intersection(vx, vy, "Ground-plane horizon")
    direction_on_plane = _intersection(_line(br, bt), horizon, "Ground transfer direction")
    transfer_line = _intersection(_hom(tr), direction_on_plane, "Transferred top line")
    target_line = _intersection(_hom(bt), vv, "Target vertical")
    transferred_h = _intersection(transfer_line, target_line, "Transferred reference top")
    if abs(transferred_h[2]) <= 1e-12:
        raise GeometryError("Transferred reference top lies at infinity")
    transferred = transferred_h[:2] / transferred_h[2]
    vertical_direction = unit(vv[:2] - bt * vv[2], "Target vertical direction")
    q_target = np.dot(tt - bt, vertical_direction)
    q_reference = np.dot(transferred - bt, vertical_direction)
    q_vanishing = np.dot(vv[:2] - bt * vv[2], vertical_direction)
    numerator = q_target * (q_vanishing - q_reference * vv[2])
    denominator = q_reference * (q_vanishing - q_target * vv[2])
    # Cross-ratio in homogeneous coordinates also covers vv[2] == 0.
    if abs(denominator) <= 1e-12 * max(abs(numerator), abs(denominator), np.finfo(float).tiny):
        raise GeometryError("Height cross-ratio is singular")
    height = reference_height * numerator / denominator
    if not np.isfinite(height) or height <= 0:
        raise GeometryError("Annotations do not yield a positive finite height")
    residual = np.linalg.norm((tt - bt) - q_target * vertical_direction)
    return HeightEstimate(float(height), reference_height, length_unit, horizon,
                          transferred, vv, float(residual))
