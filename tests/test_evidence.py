import dataclasses
import json
import subprocess
import sys

import numpy as np
import pytest

from image_evidence_3d import GeometryError, evidence_record, recover_height, triangulate_points


def test_height_record_is_finite_json_and_preserves_evidence_boundaries(height_case):
    result = recover_height(height_case["annotations"], 2.)
    record = evidence_record(result, sources=["synthetic-scene-v1"],
                             coordinate_frame="Image: top-left origin, x right, y down",
                             assumptions=["Reference was measured externally"],
                             unknowns=["No lens calibration measured for this hypothetical input"])
    assert json.loads(json.dumps(record, allow_nan=False)) == record
    assert record["status"] == "estimated"
    assert record["measurements"]["length_unit"] == "m"
    assert record["measurements"]["height"] == pytest.approx(1.72)
    assert record["provenance_verified"] is False
    assert record["uncertainty_calibrated"] is False
    assert record["hidden_surface_completion"] is False
    assert len(record["assumptions"]) == 4
    assert len(record["unknowns"]) == 4


def test_triangulation_record(stereo_case):
    result = triangulate_points(stereo_case["uv1"], stereo_case["uv2"], stereo_case["p1"], stereo_case["p2"])
    record = evidence_record(result, sources=["left", "right", "calibration"], coordinate_frame="World frame")
    assert record["method"] == "calibrated_two_view_dlt"
    assert len(record["measurements"]["points"]) == len(stereo_case["uv1"])


@pytest.mark.parametrize("kwargs", [dict(sources=[]), dict(sources="image"), dict(sources=[""]),
                                    dict(coordinate_frame=""), dict(assumptions="looks right"), dict(unknowns=[None])])
def test_invalid_evidence_metadata(height_case, kwargs):
    options = dict(sources=["synthetic"], coordinate_frame="pixel frame")
    options.update(kwargs)
    with pytest.raises(GeometryError): evidence_record(recover_height(height_case["annotations"], 2.), **options)


def test_evidence_rejects_forged_nonfinite_result(height_case):
    result = dataclasses.replace(recover_height(height_case["annotations"], 2.), height=float("nan"))
    with pytest.raises(GeometryError): evidence_record(result, sources=["synthetic"], coordinate_frame="pixels")


def test_import_has_no_plotting_cv_model_or_io_side_effects(tmp_path):
    script = '''
import sys
from pathlib import Path
import image_evidence_3d
assert not set(sys.modules) & {"matplotlib", "PIL", "cv2", "torch", "transformers"}
assert not list(Path.cwd().iterdir())
'''
    subprocess.run([sys.executable, "-I", "-c", script], cwd=tmp_path, check=True)
