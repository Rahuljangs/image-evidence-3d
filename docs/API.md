# Python geometry API

`image-evidence-3d` is the distribution name; import `image_evidence_3d`.
Python 3.10+ and NumPy are sufficient. The core does not read files, download
models, render plots, create directories or contact a service. It does not
detect image features, find correspondences or estimate camera calibration.

## Single-view height transfer

```python
from image_evidence_3d import recover_height

# annotations is a mapping of numeric arrays/lists described below.
measurement = recover_height(annotations, reference_height=2.0, length_unit="m")
print(measurement.height)
```

Required annotation fields:

- `points`: shape `(4, 2)` in this order: reference base, reference top,
  target base, target top.
- `ground_x`, `ground_y`: each shape `(N, 2, 2)`, `N >= 2`. Each item has
  two image endpoints. Within each group the physical lines are parallel;
  the two groups have distinct directions on the shared ground plane.
- `vertical`: shape `(N, 2, 2)`, `N >= 2`, annotating upright physical lines.

Use undistorted pixel coordinates in the same image, with x right and y down.
Reference and target must be upright and their bases must share a plane.
The reference height must be positive and finite; its declared unit determines
the output unit. Changing `length_unit` alone does not convert numbers.

The returned `HeightEstimate` contains `height`, `reference_height`,
`length_unit`, a homogeneous `horizon`, `transferred_top` in pixels,
a homogeneous `vertical_vanishing_point`, and `vertical_residual_px`.
Homogeneous lines/points are defined up to a nonzero scale. A vertical
vanishing point at infinity is supported. The residual is the target top's
perpendicular distance from the estimated vertical through its base; it is
not an accuracy bound.

Degenerate segments, repeated/undetermined directions, coincident bases,
singular cross-ratios and nonpositive estimates raise `GeometryError`, a
subclass of `ValueError`. A plausible finite answer does **not** verify the
annotations or shared-plane assumption. The retained raised-base regression
intentionally demonstrates a wrong answer despite exact pixel coordinates.

## Projection and calibrated triangulation

```python
from image_evidence_3d import project_points, reprojection_errors, triangulate_points

pixels = project_points(world_points, camera)
residual_px = reprojection_errors(world_points, observed_pixels, camera)
result = triangulate_points(left_pixels, right_pixels, left_camera, right_camera,
                            length_unit="m", min_ray_angle_degrees=0.01)
```

World points have shape `(N, 3)` and image points `(N, 2)`, with `N >= 1`.
Correspondences are supplied in matching row order. Cameras have shape `(3, 4)`
and convention `P = K [R | t]`: `R` is an orthonormal world-to-camera rotation,
`t` is translation in the declared world unit, and the final row of `K` is
`[0, 0, 1]`. Camera axes are x right, y down, z forward. Both cameras must use
the same world frame. Intrinsics and observations must agree about pixel
origin and image size. Lens distortion must already be removed.

Any positive scalar multiple of a camera matrix is accepted. Negative scaling
reverses its orientation for positive-depth checks. The package checks finite
values and numerical rank, but cannot establish that supplied matrices
represent the real cameras or that the declared physical unit is correct.

`project_points` returns `(N, 2)` pixel coordinates. `reprojection_errors`
returns `(N,)` Euclidean pixel distances to the supplied observations.
`triangulate_points` returns a `TriangulationResult` with:

- `points`: `(N, 3)` world coordinates, with scale supplied by translation.
- `reprojection_errors`: `(N, 2)` pixel distances, left then right.
- `depths`: `(N, 2)` signed camera-axis depths in the world unit, left then right.
- `ray_angles_degrees`: `(N,)` acute angles between back-projected rays.
- `length_unit`: the caller's unit label, default `m`.

Triangulation is homogeneous DLT, with no robust fitting, bundle adjustment or
outlier removal. Nearly parallel rays below the specified positive threshold,
coincident cameras, points at infinity, rank-deficient cameras and invalid
arrays raise `GeometryError`. The threshold must be below 90 degrees. If any
row fails, the whole call fails; there is no silent row filtering. Call per
point or pre-screen in the caller when partial acceptance is needed.

All three functions reject points behind cameras by default. Set
`require_positive_depth=False` explicitly for diagnostic work; depths can then
be negative. Points on the projection plane remain invalid. A small pixel
residual does not prove accurate depth, correct correspondences or calibration.
The ray-angle threshold is a conditioning screen, not a calibrated confidence
interval. Very large coordinates and numerically unresolved geometries are
outside this float64 implementation's supported range.

## Evidence contract

```python
import json
from image_evidence_3d import evidence_record

record = evidence_record(result, sources=["left-frame-7", "right-frame-7", "calibration-v2"],
                         coordinate_frame="Left camera frame; metres",
                         assumptions=["Cameras were stationary"],
                         unknowns=["Calibration drift has not been measured"])
json_text = json.dumps(record, allow_nan=False)
```

Version `0.1` records `method`, `status`, `measurements`, caller-supplied
`sources` and `coordinate_frame`, plus mandatory and additional `assumptions`
and `unknowns`. Every result is labeled `estimated`; provenance verification,
calibrated uncertainty and hidden-surface completion are explicitly false.
The function returns a new finite JSON-compatible dictionary and writes
nothing. Sources are labels, not fetched or verified references.

Results expose `to_dict()` for a smaller numerical payload. Returned arrays
are copied and initially read-only; callers should treat result objects as
immutable. Serialization records supplied information and does not independently
validate physical accuracy or prevent a caller from fabricating input metadata.

## Optional work

`pip install 'image-evidence-3d[visualization]'` adds Matplotlib and Pillow;
`pip install 'image-evidence-3d[cv]'` adds OpenCV. These are dependency groups
for callers and research scripts, not extra core API promises. The preserved
experiments have separately pinned environments in `requirements*.txt`.
Learned-depth models and benchmark photographs are not in the wheel or sdist.
