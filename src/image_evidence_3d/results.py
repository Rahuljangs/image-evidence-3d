"""Inspectable return types; arrays are copied and read-only on construction."""
from dataclasses import dataclass

import numpy as np

from ._validation import readonly


@dataclass(frozen=True)
class HeightEstimate:
    """Height in ``length_unit`` and the image-space construction used for it."""

    height: float
    reference_height: float
    length_unit: str
    horizon: np.ndarray
    transferred_top: np.ndarray
    vertical_vanishing_point: np.ndarray
    vertical_residual_px: float

    def __post_init__(self):
        for name in ("horizon", "transferred_top", "vertical_vanishing_point"):
            object.__setattr__(self, name, readonly(getattr(self, name)))

    def to_dict(self) -> dict:
        return {
            "height": float(self.height), "reference_height": float(self.reference_height),
            "length_unit": self.length_unit, "horizon": self.horizon.tolist(),
            "transferred_top_px": self.transferred_top.tolist(),
            "vertical_vanishing_point_homogeneous": self.vertical_vanishing_point.tolist(),
            "vertical_residual_px": float(self.vertical_residual_px),
        }


@dataclass(frozen=True)
class TriangulationResult:
    """N world points, N×2 pixel residuals/depths, and N acute ray angles."""

    points: np.ndarray
    reprojection_errors: np.ndarray
    depths: np.ndarray
    ray_angles_degrees: np.ndarray
    length_unit: str

    def __post_init__(self):
        for name in ("points", "reprojection_errors", "depths", "ray_angles_degrees"):
            object.__setattr__(self, name, readonly(getattr(self, name)))

    def to_dict(self) -> dict:
        return {
            "points": self.points.tolist(), "length_unit": self.length_unit,
            "reprojection_errors_px": self.reprojection_errors.tolist(),
            "camera_axis_depths": self.depths.tolist(),
            "ray_angles_degrees": self.ray_angles_degrees.tolist(),
        }
