import copy

import numpy as np
import pytest

from image_evidence_3d import GeometryError, recover_height


def test_retained_ideal_height_and_reference_scale(height_case):
    inputs = height_case["annotations"]
    result = recover_height(inputs, 2.0)
    assert result.height == pytest.approx(height_case["expected_height_m"], abs=1e-8)
    assert result.vertical_residual_px < 1e-8
    assert not result.horizon.flags.writeable
    assert recover_height(inputs, 1.8).height == pytest.approx(0.9 * result.height)
    centimeters = recover_height(inputs, 200., length_unit="cm")
    assert centimeters.height == pytest.approx(100 * result.height)
    assert centimeters.length_unit == "cm"


def test_two_lines_per_direction_are_sufficient(height_case):
    annotations = copy.deepcopy(height_case["annotations"])
    for key in ("ground_x", "ground_y", "vertical"):
        annotations[key] = annotations[key][:2]
    assert recover_height(annotations, 2.).height == pytest.approx(1.72, abs=1e-8)


def test_affine_image_coordinates_preserve_height(height_case):
    transformed = {key: (np.asarray(value) * 2.5 + [123., -57.]).tolist()
                   for key, value in height_case["annotations"].items()}
    assert recover_height(transformed, 2.).height == pytest.approx(1.72, abs=1e-8)


def test_vertical_vanishing_point_at_infinity():
    # Camera looks horizontally along world +y; world z is vertical.
    def image(point):
        x, y, z = point
        return [500. * x / y + 300., 500. * (2. - z) / y + 200.]
    annotations = {
        "points": [image(p) for p in [(-1, 5, 0), (-1, 5, 2), (1, 8, 0), (1, 8, 1.5)]],
        "ground_x": [[image((-2, y, 0)), image((2, y, 0))] for y in (4, 7, 10)],
        "ground_y": [[image((x, 3, 0)), image((x, 12, 0))] for x in (-2, 1, 2)],
        "vertical": [[image((x, 6, 0)), image((x, 6, 3))] for x in (-2, 0, 2)],
    }
    result = recover_height(annotations, 2.)
    assert result.height == pytest.approx(1.5, abs=1e-9)
    assert abs(result.vertical_vanishing_point[2]) < 1e-10


def test_retained_shared_plane_violation_remains_a_limitation(height_case):
    # Exact image data still produces a biased answer if the supplied assumption is false.
    raised = height_case["raised_base_annotations"]
    result = recover_height(raised, 2.)
    assert result.height == pytest.approx(height_case["raised_base_estimate_m"], abs=1e-8)
    assert abs(result.height / 1.72 - 1.) > .18


@pytest.mark.parametrize("reference", [0, -1, float("inf"), float("nan"), True, "2"])
def test_invalid_reference(height_case, reference):
    with pytest.raises(GeometryError):
        recover_height(height_case["annotations"], reference)


@pytest.mark.parametrize("fault", ["missing", "short", "nonfinite", "duplicate_line", "coincident_directions", "same_bases", "same_top"])
def test_degenerate_annotations_rejected(height_case, fault):
    data = copy.deepcopy(height_case["annotations"])
    if fault == "missing": del data["vertical"]
    elif fault == "short": data["vertical"] = data["vertical"][:1]
    elif fault == "nonfinite": data["points"][0][0] = float("nan")
    elif fault == "duplicate_line": data["vertical"] = [data["vertical"][0]] * 3
    elif fault == "coincident_directions": data["ground_y"] = data["ground_x"]
    elif fault == "same_bases": data["points"][2] = data["points"][0]
    else: data["points"][3] = data["points"][2]
    with pytest.raises(GeometryError):
        recover_height(data, 2.)


def test_no_input_mutation(height_case):
    data = {key: np.asarray(value) for key, value in height_case["annotations"].items()}
    before = {key: value.copy() for key, value in data.items()}
    recover_height(data, 2.)
    for key in data:
        np.testing.assert_array_equal(data[key], before[key])
