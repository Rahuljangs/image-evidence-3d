# Image Evidence 3D

Small NumPy geometry tools with explicit scale, assumptions and evidence.

- Projective height transfer from annotated parallel lines and a known reference.
- Calibrated two-view DLT triangulation from supplied pixel correspondences.
- Projection, reprojection residuals, positive-depth and ray-angle checks.
- JSON-ready evidence records that keep estimates, supplied knowledge and unknowns distinct.

The core runs offline and has no plotting, model, filesystem or network side
effects. It requires Python 3.10+ and NumPy. This is an alpha numerical library,
not an automatic photo-to-3D reconstruction service.

## Install

```sh
python -m pip install image-evidence-3d
```

## Triangulate supplied observations

```python
import json
import numpy as np
from image_evidence_3d import triangulate_points, evidence_record

# Supplied calibration: 800 px focal length and a 0.4 m baseline.
K = np.array([[800., 0., 320.], [0., 800., 240.], [0., 0., 1.]])
left = K @ np.column_stack([np.eye(3), np.zeros(3)])
right = K @ np.column_stack([np.eye(3), [-.4, 0., 0.]])
result = triangulate_points([[320., 240.]], [[240., 240.]], left, right,
                            length_unit="m")
print(result.points.round(6))  # [[0. 0. 4.]]
record = evidence_record(result, sources=["left-frame", "right-frame", "calibration"],
                         coordinate_frame="Left camera: x right, y down, z forward; metres")
print(json.dumps(record, allow_nan=False))
```

The camera convention is `K[R|t]` with world-to-camera rotation, conventional
pixel intrinsics and positive depth in front of the camera. Correspondences,
calibration and physical scale are supplied by the caller. Undistort image
coordinates before using these functions.

`recover_height(annotations, reference_height=2.0)` transfers a known height
to a target using two ground-parallel line families and vertical lines.
Reference and target must be upright on the same ground plane. See the
[API guide](https://github.com/Rahuljangs/image-evidence-3d/blob/main/docs/API.md)
for exact array shapes, coordinate conventions and return types.

Invalid or degenerate geometry raises `GeometryError` (`ValueError`). Results
include diagnostic residuals and ray angles; they are not calibrated uncertainty
bounds. Small image error does not prove accurate depth. The library cannot
verify correct correspondences, true calibration, shared-plane assumptions or
source provenance. It does not infer hidden surfaces or mesh connectivity.

## Examples and research

The [offline example](https://github.com/Rahuljangs/image-evidence-3d/blob/main/examples/offline_geometry.py)
uses fictional observations and needs no API key, model download or GPU.
The [research repository](https://github.com/Rahuljangs/image-evidence-3d)
retains four bounded experiments and their limitations. The library is tested
against owned synthetic regression fixtures; it makes no new claim of
validated measurement accuracy on arbitrary real photographs.

Optional `[visualization]` dependencies add Matplotlib/Pillow and `[cv]` adds
OpenCV for callers. Model weights, benchmark photos and the experiment archive
are excluded from the wheel and source distribution.

Original library source and documentation use the MIT license. Third-party
research assets and dependencies retain their own terms; see
[provenance](https://github.com/Rahuljangs/image-evidence-3d/blob/main/THIRD_PARTY.md).
