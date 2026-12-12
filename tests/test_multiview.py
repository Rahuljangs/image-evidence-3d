import numpy as np
import pytest

from image_evidence_3d import GeometryError, project_points, reprojection_errors, triangulate_points


def test_exact_reconstruction_and_independent_projection(cameras):
    p1, p2 = cameras
    truth = np.array([[0., 0., 4.], [.3, -.2, 5.], [-.4, .1, 6.]])
    # Independent analytic pinhole observation, rather than generating it through the API under test.
    a = truth[:, :2] / truth[:, 2, None] * 800 + [320, 240]
    b = (truth[:, :2] - [.4, 0.]) / truth[:, 2, None] * 800 + [320, 240]
    result = triangulate_points(a, b, p1, p2)
    np.testing.assert_allclose(result.points, truth, atol=1e-12)
    np.testing.assert_allclose(project_points(truth, p1), a, atol=1e-12)
    np.testing.assert_allclose(result.reprojection_errors, 0., atol=1e-10)
    np.testing.assert_allclose(result.depths, np.repeat(truth[:, 2, None], 2, axis=1))
    assert np.all(result.ray_angles_degrees > 1.)
    assert not result.points.flags.writeable


def test_retained_noisy_dlt_result(stereo_case):
    result = triangulate_points(stereo_case["uv1"], stereo_case["uv2"], stereo_case["p1"], stereo_case["p2"])
    np.testing.assert_allclose(result.points, stereo_case["reconstructed"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(result.reprojection_errors[:, 0],
                               reprojection_errors(result.points, stereo_case["uv1"], stereo_case["p1"]))


def test_rotated_camera_different_intrinsics_and_world_origin():
    truth = np.array([[1.2, -.3, 5.], [.5, .1, 4.], [1.5, .4, 6.]])
    center1, center2 = np.array([.7, -.2, .5]), np.array([1.2, -.1, .6])
    theta = .14
    rotation = np.array([[np.cos(theta), 0., np.sin(theta)], [0., 1., 0.],
                         [-np.sin(theta), 0., np.cos(theta)]])
    k1 = np.array([[800., 0., 320.], [0., 810., 240.], [0., 0., 1.]])
    k2 = np.array([[950., 5., 300.], [0., 940., 220.], [0., 0., 1.]])
    camera1 = k1 @ np.column_stack([np.eye(3), -center1])
    camera2 = k2 @ np.column_stack([rotation, -rotation @ center2])
    ray1 = (truth - center1) @ k1.T
    ray2 = (truth - center2) @ rotation.T @ k2.T
    a, b = ray1[:, :2] / ray1[:, 2, None], ray2[:, :2] / ray2[:, 2, None]
    result = triangulate_points(a, b, camera1, camera2)
    np.testing.assert_allclose(result.points, truth, atol=1e-11)
    np.testing.assert_allclose(result.depths[:, 0], truth[:, 2] - center1[2])
    np.testing.assert_allclose(result.depths[:, 1], ((truth - center2) @ rotation.T)[:, 2])


def test_camera_matrix_scale_and_world_scale_are_distinct(cameras):
    p1, p2 = cameras
    points = np.array([[.2, .1, 4.], [0., -.2, 3.]])
    a, b = project_points(points, p1), project_points(points, p2)
    scaled_matrices = triangulate_points(a, b, p1 * 3.7, p2 * .04)
    np.testing.assert_allclose(scaled_matrices.points, points, atol=1e-12)
    p2_scaled_world = p2.copy()
    p2_scaled_world[:, 3] *= 100
    centimeters = triangulate_points(a, b, p1, p2_scaled_world, length_unit="cm")
    np.testing.assert_allclose(centimeters.points, points * 100, atol=1e-9)
    assert centimeters.length_unit == "cm"


def test_reprojection_reports_image_distance_not_world_accuracy(cameras):
    p1, _ = cameras
    points = [[0., 0., 4.]]
    np.testing.assert_allclose(reprojection_errors(points, [[323., 244.]], p1), [5.])


def test_cheirality_default_and_explicit_diagnostic_override(cameras):
    p1, p2 = cameras
    point = [[.1, .2, -4.]]
    a = project_points(point, p1, require_positive_depth=False)
    b = project_points(point, p2, require_positive_depth=False)
    with pytest.raises(GeometryError, match="behind"):
        project_points(point, p1)
    with pytest.raises(GeometryError, match="behind"):
        triangulate_points(a, b, p1, p2)
    result = triangulate_points(a, b, p1, p2, require_positive_depth=False)
    assert np.all(result.depths < 0)
    np.testing.assert_allclose(result.points, point)


@pytest.mark.parametrize("fault", ["same_camera", "parallel", "weak_baseline", "singular_camera", "mismatch", "empty", "nonfinite", "complex", "threshold", "boolean"])
def test_invalid_or_degenerate_triangulation(cameras, fault):
    p1, p2 = cameras
    a, b = np.array([[320., 240.]]), np.array([[240., 240.]])
    kwargs = {}
    if fault == "same_camera": p2 = p1.copy()
    elif fault == "parallel": b = a.copy()
    elif fault == "weak_baseline": b = a - [1e-7, 0.]
    elif fault == "singular_camera": p2[2] = 0
    elif fault == "mismatch": b = np.vstack([b, b])
    elif fault == "empty": a = b = np.empty((0, 2))
    elif fault == "nonfinite": a[0, 0] = np.nan
    elif fault == "complex": a = a.astype(complex) + 1j
    elif fault == "threshold": kwargs["min_ray_angle_degrees"] = 90
    else: kwargs["require_positive_depth"] = "yes"
    with pytest.raises(GeometryError):
        triangulate_points(a, b, p1, p2, **kwargs)


@pytest.mark.parametrize("point", [[[0, 0, 0]], [[np.inf, 0, 1]], [[1, 2]], []])
def test_projection_invalid_inputs(cameras, point):
    with pytest.raises(GeometryError):
        project_points(point, cameras[0])


def test_projection_invalid_camera_and_observation_count(cameras):
    with pytest.raises(GeometryError): project_points([[0, 0, 1]], np.eye(3))
    with pytest.raises(GeometryError): reprojection_errors([[0, 0, 1]], [[1, 1], [2, 2]], cameras[0])
