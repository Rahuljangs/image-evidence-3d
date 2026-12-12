"""A small JSON-ready record that separates estimates from supplied knowledge."""
import json
from collections.abc import Sequence

from ._validation import GeometryError, label
from .results import HeightEstimate, TriangulationResult


def _labels(values, name, *, required=False):
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise GeometryError(f"{name} must be a sequence of strings")
    result = [label(value, name) for value in values]
    if required and not result:
        raise GeometryError(f"{name} must identify at least one input source")
    return result


def evidence_record(result: HeightEstimate | TriangulationResult, *, sources: Sequence[str],
                    coordinate_frame: str, assumptions: Sequence[str] = (),
                    unknowns: Sequence[str] = ()) -> dict:
    """Return a finite JSON-compatible v0.1 evidence record, without writing it.

    Source identifiers and coordinate frame are supplied by the caller, not
    verified by this function. Additional assumptions/unknowns supplement
    mandatory method limitations. No observation, accuracy or provenance
    validation is implied by serialization.
    """
    if isinstance(result, HeightEstimate):
        method = "projective_height_transfer"
        required_assumptions = ["Undistorted pinhole image and correct parallel-line annotations",
                                "Reference and target are upright with bases on the same plane",
                                "Reference height and its unit are externally supplied"]
        required_unknowns = ["Real-image annotation error and physical validity of the shared-plane assumption",
                             "Calibrated measurement uncertainty", "Object shape and hidden surfaces"]
    elif isinstance(result, TriangulationResult):
        method = "calibrated_two_view_dlt"
        required_assumptions = ["Undistorted pinhole cameras with supplied calibration and poses",
                                "Correct correspondences and shared world frame",
                                "Camera translation supplies scale in the declared unit"]
        required_unknowns = ["Calibration and correspondence error", "Calibrated per-point uncertainty",
                             "Unobserved surfaces and mesh connectivity"]
    else:
        raise GeometryError("result must be a HeightEstimate or TriangulationResult")
    record = {
        "schema_version": "0.1", "status": "estimated", "method": method,
        "sources": _labels(sources, "sources", required=True),
        "coordinate_frame": label(coordinate_frame, "coordinate_frame"),
        "measurements": result.to_dict(),
        "assumptions": required_assumptions + _labels(assumptions, "assumptions"),
        "unknowns": required_unknowns + _labels(unknowns, "unknowns"),
        "hidden_surface_completion": False,
        "provenance_verified": False,
        "uncertainty_calibrated": False,
    }
    try:
        return json.loads(json.dumps(record, allow_nan=False))
    except (ValueError, TypeError) as error:
        raise GeometryError("Evidence contains non-finite or non-JSON values") from error
