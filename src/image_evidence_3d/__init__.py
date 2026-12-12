"""Pure image geometry; no file access, model loading, rendering or network I/O."""

from ._validation import GeometryError
from .evidence import evidence_record
from .multiview import project_points, reprojection_errors, triangulate_points
from .results import HeightEstimate, TriangulationResult
from .single_view import recover_height

__version__ = "0.1.0"
__all__ = [
    "GeometryError", "HeightEstimate", "TriangulationResult", "evidence_record",
    "project_points", "recover_height", "reprojection_errors", "triangulate_points",
]
