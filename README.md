# Image Evidence 3D

**Measure objects in images and reconstruct visible 3D points from calibrated camera pairs.**

![Matching points in two calibrated views gives depth by triangulation. A synthetic 520-point surface illustrates the method. The separate Middlebury test measured 7.03 mm median depth error.](https://raw.githubusercontent.com/Rahuljangs/image-evidence-3d/main/docs/diagrams/overview.svg)

The **`image-evidence-3d` Python library** provides projective height transfer,
calibrated two-view triangulation, projection/reprojection checks and
JSON-ready evidence records. Its core needs only NumPy and runs entirely
offline. Supply image annotations or matched points and camera calibration;
the library performs numerical measurement, not automatic photo interpretation.

## Install and use the library

Python **3.10+**:

```sh
python -m pip install image-evidence-3d
```

For an unreleased source checkout, use `python -m pip install .` instead.

```python
import numpy as np
from image_evidence_3d import triangulate_points, evidence_record

# Supplied 800 px focal length and 0.4 m camera separation.
K = np.array([[800., 0., 320.], [0., 800., 240.], [0., 0., 1.]])
left = K @ np.column_stack([np.eye(3), np.zeros(3)])
right = K @ np.column_stack([np.eye(3), [-.4, 0., 0.]])
result = triangulate_points([[320., 240.]], [[240., 240.]], left, right)
print(result.points.round(6))  # [[0. 0. 4.]] metres
record = evidence_record(result, sources=["left-frame", "right-frame", "calibration"],
                         coordinate_frame="Left camera: x right, y down, z forward; metres")
```

[API and coordinate conventions](docs/API.md) · [Complete offline example](examples/offline_geometry.py) · [Package release and build checks](docs/PACKAGE-RELEASE.md)

`recover_height(annotations, reference_height=2.0)` estimates an upright target's
height from a known reference and annotated parallel lines. Invalid or
degenerate geometry raises `GeometryError`; no invalid rows are silently
discarded. Result diagnostics describe reprojection and ray geometry, not a
guarantee of physical accuracy. [The API guide](docs/API.md) states the required
shared-plane, scale, calibration and correspondence assumptions.

Optional `image-evidence-3d[visualization]` and `image-evidence-3d[cv]` dependency
groups add plotting libraries and OpenCV. Models, benchmark images and the
experiment archive are not bundled in the installed library.

## The research behind the library

This research project compares projective measurement, calibrated triangulation, image stereo matching and learned monocular depth. Each experiment keeps its inputs, numerical method, measurements and limitations close to the code. An accompanying JSON evidence contract shows how a downstream reconstruction agent could distinguish observations from assumptions.

The project began with a practical idea from image-based height analysis: extract reference dimensions, perspective and other visible constraints before asking a model to build 3D geometry. These four PoCs test that measurement layer. The later LLM-assisted builder is still a proposed application, and its improvement over an unconstrained reconstruction has not been measured.

![Synthetic single-view height measurement with a known reference](experiments/single_view/single_view_geometry.png)

*A seeded synthetic scene: the estimator receives image annotations and a 2 m reference. It does not receive the target height, camera pose or target depth.*

## Start with the geometry

Use Python **3.12**. The synthetic experiments need no account, API key, downloaded dataset, trained model or GPU.

For a no-install introduction, follow the [guided evidence tour](docs/TRY_IT.md#inspect-the-results-without-installing-anything). For a free local trial, the commands below run entirely on your CPU after dependency installation. There is no project-hosted upload-and-reconstruct demo.

```sh
git clone https://github.com/Rahuljangs/image-evidence-3d.git
cd image-evidence-3d
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-synthetic.txt

# Re-run both seeded studies, compare their numbers, and validate the evidence contract.
python tools/verify.py
```

New results, plots, meshes and a verification receipt appear in `runs/verification/`. The retained evidence in `experiments/` stays unchanged. You can also run either study separately:

```sh
python experiments/single_view/run.py
python experiments/multiview/run.py
```

Those commands write to `runs/single_view/` and `runs/multiview/`. Every runner accepts `--output-dir`. See [reproduction](docs/REPRODUCING.md) for the optional real-image and learned-depth paths.

The expected verification receipt reports `passed: true`, with **62 single-view** and **222 multiview** numeric comparisons. The [hands-on guide](docs/TRY_IT.md#change-one-assumption) shows how to reproduce the raised-ground-plane failure and reference-scale error without editing the solver or overwriting results.

## Four experiments, four different claims

- **Single-view height transfer.** A naive pixel ratio estimates a 1.72 m target as 1.154 m because reference and target are at different depths. Projective geometry recovers 1.720 m in the ideal synthetic scene. At 1 px independent endpoint noise, 2,000 trials have 0.81% median absolute error. Raising the target base 35 cm while assuming one ground plane introduces 18.92% error. This verifies a geometric solver, not automatic detection or real-person measurement. [Code and evidence](experiments/single_view/).
- **Calibrated two-view geometry.** At 0.5 px coordinate noise and approximately 4.2–4.8 m scene depth, a 3 cm baseline gives 32.19 cm median 3D error; a 1 m baseline gives 1.01 cm. Both have roughly 0.24 px median reprojection error. Exact cameras and correspondences are supplied, and mesh connectivity comes from the synthetic grid. [Code and evidence](experiments/multiview/).
- **Real stereo matching.** OpenCV SGBM on the Middlebury Motorcycle-perfect pair produces 17,461 colored visible-surface points. Median camera-axis depth error is 7.03 mm over 75.91% of valid reference pixels; the remaining pixels are unmatched or rejected. Calibration and the 193.001 mm baseline provide scale. This is one scene, with ground truth used only for evaluation. [Retained measurements](experiments/real_stereo/results.json).
- **One-photo learned depth.** The pinned Depth Anything V2 Small model achieves rank correlation 0.9719 with reference disparity and 98.97% depth-order accuracy on 144,011 sampled pairs separated by more than 10% in true depth. These are relative ordering measures. Metric dimensions, hidden surfaces and generalization are unverified; training overlap with the benchmark is unknown. [Retained measurements](experiments/monocular/results.json).

These figures describe the original 2026-12-05 study. [Verification](docs/VERIFICATION.md) records which parts were rerun during repository preparation. The real benchmark photographs and their derived visualization/geometry arrays are acquired or regenerated locally; the repository includes their numerical receipts and source, not a dataset mirror.

![Wider camera baselines improve synthetic 3D accuracy while reprojection error stays similar](experiments/multiview/baseline_noise_results.png)

*A low image residual alone does not establish accurate dimensions. This controlled sweep holds camera knowledge and correspondences fixed.*

## An evidence contract for reconstruction

![Image Evidence 3D architecture](docs/diagrams/architecture.svg)

[Editable diagram source](docs/diagrams/architecture.dot)

The [original evidence manifest](evidence_manifest.json) retains the original study record. `build_evidence_manifest.py` creates an expanded four-experiment contract from retained result files and explicitly marks absent generated artifacts:

```sh
python build_evidence_manifest.py
```

The new contract goes to `runs/evidence_manifest.json`. A learned prior remains a prior; a generated backside cannot be presented as an observed surface. [Architecture and evidence](docs/ARCHITECTURE.md) explains this boundary.

In the intended workflow, an LLM would organize observed corners, edges, planes, silhouettes, landmarks and cross-view matches; ask for missing reference dimensions or views; and explain the remaining uncertainty. Numerical geometry would perform the measurement and consistency checks. The [evidence checklist and next physical-object experiment](docs/TRY_IT.md#from-a-demonstration-to-a-physical-object) make that division concrete without presenting it as a completed product.

## Explore the source

- `experiments/single_view/` — vanishing geometry, height transfer, noise and assumption sensitivity.
- `experiments/multiview/` — homogeneous DLT triangulation, baseline/noise sweeps, scale ambiguity, synthetic OBJ/PLY output.
- `experiments/real_stereo/` — pinned Middlebury acquisition, left/right consistency filtering, depth scoring and point-cloud export.
- `experiments/monocular/` — pinned Small checkpoint, strict model loading, relative-depth inference and ordering evaluation.
- `tools/verify.py` — independent fresh output locations, seeded result comparisons and evidence checks.
- `docs/` — reproduction, provenance, scope, verification and the [full original research narrative](docs/RESEARCH_NOTES.md).

For a related browser illustration, the [official Depth Anything V2 demo](https://huggingface.co/spaces/depth-anything/Depth-Anything-V2) belongs to the upstream authors. Its checked source uses the **Large** model, while this repository evaluated a pinned **Small** checkpoint. It is an optional illustration of relative depth; its current anonymous inference and quota were not verified during this refinement. The local synthetic trial above is the verified route that needs no paid service.

## Status and contribution

This is a research repository with four bounded experiments. It has not established automatic scene understanding, calibrated uncertainty on arbitrary photographs, complete object meshes, or physically verified dimensions for an unconstrained real object. An LLM orchestration layer is a proposed application, not an evaluated implementation.

Useful contributions include explicit assumption-failure cases, independently measured physical objects, calibrated uncertainty, and comparisons that report missing geometry alongside error. See [CONTRIBUTING](CONTRIBUTING.md), [data handling](SECURITY.md), and [third-party provenance](THIRD_PARTY.md).

Original source code and accompanying documentation are available under the
[MIT license](LICENSE). Upstream code, models and datasets retain their own
terms; this license does not grant rights to benchmark photographs or model
weights. See [third-party provenance](THIRD_PARTY.md).
