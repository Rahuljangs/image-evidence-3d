"""Calibrated two-view DLT and image-space residuals."""
import numpy as np

from ._validation import GeometryError, array, camera_matrix, label, numeric_guard, positive
from .results import TriangulationResult


def _projection(points, camera, require_positive_depth):
    homogeneous = np.column_stack([points, np.ones(len(points))])
    projected = homogeneous @ camera.T
    depth = projected[:, 2]
    scale = np.maximum(np.max(np.abs(projected), axis=1), np.finfo(float).tiny)
    if np.any(np.abs(depth) <= 1e-12 * scale):
        raise GeometryError("A point projects at infinity or on the camera plane")
    if require_positive_depth and np.any(depth <= 0):
        raise GeometryError("A point lies behind a camera")
    pixels = projected[:, :2] / depth[:, None]
    if not np.isfinite(pixels).all():
        raise GeometryError("Projected image coordinates are not finite")
    return pixels, depth


@numeric_guard
def project_points(points, camera, *, require_positive_depth: bool = True) -> np.ndarray:
    """Project (N, 3) world points through a supplied 3×4 K[R|t] camera.

    K uses pixel coordinates and K[2] == [0, 0, 1]; R is world-to-camera.
    Positive camera-axis depth means in front. No distortion is modeled.
    Camera matrices may be multiplied by any positive common scale.
    """
    if not isinstance(require_positive_depth, bool):
        raise GeometryError("require_positive_depth must be a bool")
    points = array(points, "points", columns=3)
    camera = camera_matrix(camera, "camera")
    return _projection(points, camera, require_positive_depth)[0]


@numeric_guard
def reprojection_errors(points, observed, camera, *, require_positive_depth: bool = True) -> np.ndarray:
    """Return one Euclidean pixel residual per point; no ground truth required."""
    observed = array(observed, "observed", columns=2)
    projected = project_points(points, camera, require_positive_depth=require_positive_depth)
    if len(observed) != len(projected):
        raise GeometryError("points and observed must have the same number of rows")
    return np.linalg.norm(projected - observed, axis=1)


@numeric_guard
def triangulate_points(points1, points2, camera1, camera2, *, length_unit: str = "m",
                       min_ray_angle_degrees: float = 0.01,
                       require_positive_depth: bool = True) -> TriangulationResult:
    """Triangulate supplied correspondences with calibrated, oriented cameras.

    Camera convention: P=K[R|t], K[2]=[0,0,1], R orthonormal and world-to-camera.
    Both cameras must share one world frame; translation sets output scale.
    ``length_unit`` labels those translations; it performs no scale recovery.
    Image coordinates are (N,2) undistorted pixels, paired by row.

    The whole call raises GeometryError for invalid/degenerate rows: coincident
    camera centres, nearly parallel rays, unresolved DLT, points at infinity,
    or (by default) negative depth. Inputs are never silently dropped.
    Pixel residuals and ray angles are diagnostics, not uncertainty bounds.
    """
    if not isinstance(require_positive_depth, bool):
        raise GeometryError("require_positive_depth must be a bool")
    length_unit = label(length_unit, "length_unit")
    threshold = positive(min_ray_angle_degrees, "min_ray_angle_degrees")
    if threshold >= 90:
        raise GeometryError("min_ray_angle_degrees must be below 90")
    uv1, uv2 = array(points1, "points1", columns=2), array(points2, "points2", columns=2)
    if uv1.shape != uv2.shape:
        raise GeometryError("points1 and points2 must have matching shapes")
    p1, p2 = camera_matrix(camera1, "camera1"), camera_matrix(camera2, "camera2")
    c1, c2 = -np.linalg.solve(p1[:, :3], p1[:, 3]), -np.linalg.solve(p2[:, :3], p2[:, 3])
    if np.linalg.norm(c1 - c2) <= 1e-12 * max(1.0, np.linalg.norm(c1), np.linalg.norm(c2)):
        raise GeometryError("Camera centres coincide or their baseline is numerically unresolved")
    rays = []
    for uv, p in ((uv1, p1), (uv2, p2)):
        ray = np.linalg.solve(p[:, :3], np.column_stack([uv, np.ones(len(uv))]).T).T
        ray /= np.linalg.norm(ray, axis=1)[:, None]
        rays.append(ray)
    # Acute angle treats parallel and antiparallel rays as equally ill-conditioned.
    cosine = np.clip(np.abs(np.sum(rays[0] * rays[1], axis=1)), 0.0, 1.0)
    angles = np.degrees(np.arctan2(np.linalg.norm(np.cross(rays[0], rays[1]), axis=1), cosine))
    if np.any(angles < threshold):
        raise GeometryError("Ray angle is below min_ray_angle_degrees; depth is ill-conditioned")
    design = np.stack([uv1[:, 0, None] * p1[2] - p1[0],
                       uv1[:, 1, None] * p1[2] - p1[1],
                       uv2[:, 0, None] * p2[2] - p2[0],
                       uv2[:, 1, None] * p2[2] - p2[1]], axis=1)
    _, singular, vh = np.linalg.svd(design)
    if np.any(singular[:, 2] <= singular[:, 0] * 1e-12):
        raise GeometryError("Correspondences do not determine a unique 3D point")
    homogeneous = vh[:, -1]
    if np.any(np.abs(homogeneous[:, 3]) <= 1e-12):
        raise GeometryError("A triangulated point lies at infinity")
    points = homogeneous[:, :3] / homogeneous[:, 3, None]
    a, depths1 = _projection(points, p1, require_positive_depth)
    b, depths2 = _projection(points, p2, require_positive_depth)
    errors = np.column_stack([np.linalg.norm(a - uv1, axis=1), np.linalg.norm(b - uv2, axis=1)])
    return TriangulationResult(points, errors, np.column_stack([depths1, depths2]), angles, length_unit)
