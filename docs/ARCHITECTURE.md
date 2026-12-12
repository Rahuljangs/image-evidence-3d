# Architecture and evidence boundaries

The repository is four scripts plus a result-to-contract assembler. There is no server, browser application, autonomous agent or hidden service dependency.

## Single-view measurement

Annotated segments define two ground-parallel directions and one vertical direction. SVD estimates their vanishing points. The ground horizon and image line connecting the two bases transfer the known reference height to the target depth. A signed projective ratio then estimates target height. The estimator receives only those 2D observations and the reference length; camera and target truth stay in the simulator and scorer.

The study perturbs every annotated endpoint, tests a raised target base, and demonstrates that uniformly scaling the scene leaves the pixels unchanged. Its reported Monte Carlo interval is sensitivity under a stipulated noise model, not a calibrated real-image confidence interval.

## Multiview triangulation

Two calibrated cameras project a 520-point synthetic surface. Homogeneous DLT solves one four-equation SVD per point from noisy correspondences. The study varies baseline and coordinate noise, compares camera-space 3D error with image reprojection error, and separately recovers scale from a known edge. Camera estimation, matching and surface topology are supplied rather than learned.

## Real stereo

The fixed OpenCV StereoSGBM configuration estimates disparity in each direction. An image-only consistency test rejects uncertain matches. Depth follows `baseline × focal / (disparity + principal-point offset)`. The exporter samples only accepted predicted geometry; reference depth never fills missing vertices. Coverage and accepted-pixel error are separate measurements.

## Learned monocular depth

Depth Anything V2 Small receives one resized RGB image. The output is arbitrary relative inverse depth. Independent reference disparity supports rank and sampled ordering measurements. No reference scale is fitted to the prediction. High ordering accuracy does not determine metric lengths or fine boundary quality.

## Contract semantics

`build_evidence_manifest.py` assembles units, observation provenance, supplied references, predicted geometry status, validation scope, assumptions and unknowns. It is an example interface for a future reconstruction agent. Consumers must respect `metric_scale: unknown`, absent/optional artifact status and `hidden_surface_completion: false`; converting every output into an authoritative metric mesh would discard the central evidence distinctions.
