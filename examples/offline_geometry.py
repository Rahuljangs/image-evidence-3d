"""A complete offline geometry/evidence example; only NumPy is required."""
import json

import numpy as np

from image_evidence_3d import evidence_record, triangulate_points


def main():
    # Supplied calibration: 800 px focal length, 40 cm camera separation.
    k = np.array([[800., 0., 320.], [0., 800., 240.], [0., 0., 1.]])
    left = k @ np.column_stack([np.eye(3), np.zeros(3)])
    right = k @ np.column_stack([np.eye(3), [-.4, 0., 0.]])
    result = triangulate_points([[320., 240.], [360., 260.]],
                                [[240., 240.], [280., 260.]], left, right, length_unit="m")
    np.testing.assert_allclose(result.points, [[0., 0., 4.], [.2, .1, 4.]], atol=1e-10)
    record = evidence_record(result, sources=["fictional-left", "fictional-right", "supplied-camera-calibration"],
                             coordinate_frame="Left camera: x right, y down, z forward; metres",
                             assumptions=["This example uses exact fictional pixel correspondences"])
    print(json.dumps(record, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
