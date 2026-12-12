> Historical study narrative. Commands and artifact references below describe the original workspace. Use the current [reproduction guide](REPRODUCING.md) for safe output locations and the [export scope](EXPORT.md) for omitted third-party-derived files.

# Original research notes — 2026-12-05

Research and four executed proof-of-concept experiments, 5 December 2026.

The promising product is a geometry evidence layer: extract image observations, attach physical constraints and uncertainty, solve geometry, and give an LLM a verifiable scene description. One arbitrary photograph cannot uniquely determine absolute size or unseen surfaces. Extra assumptions can produce a useful model, but must remain visible as assumptions.

## What the experiments established

1. **Single-image height measurement, synthetic.** A true 1.72 m upright target at a different depth from a 2 m reference was estimated as 1.154 m by a naive pixel ratio. Projective geometry recovered 1.720 m. With independent 1 px standard-deviation noise on every annotated endpoint, 2,000 trials had 0.81% median absolute error and 2.36% 95th-percentile error. Raising the target base 35 cm while still assuming a shared ground plane introduced 18.92% error. The estimator receives only image annotations and the reference height; it does not receive target depth or camera parameters. This verifies a solver, not automatic detection or real human measurement.

2. **Two-view reconstruction, synthetic.** At 0.5 px coordinate noise, 3 cm camera separation produced 32.19 cm median 3D point error; 1 m separation produced 1.01 cm. Points were roughly 4.2–4.8 m away. Both cases had about 0.24 px median reprojection error. Exact calibration, poses and correspondences were supplied. The exported OBJ uses supplied grid topology. Camera recovery, feature matching and unseen geometry are outside this test.

3. **Two real photographs, measured benchmark.** OpenCV SGBM matched Middlebury's Motorcycle-perfect pair at 741 × 500 pixels. Provided calibration, a 193.001 mm baseline and the benchmark disparity search bound supplied the geometric context. After an image-only left/right consistency filter, median absolute camera-axis depth error was 7.03 mm (0.258%); 90th-percentile error was 39.63 mm (1.084%). This covered 75.91% of valid ground-truth pixels; 24.09% remained unmatched/rejected. Of accepted pixels, 7.65% still exceeded 1 px disparity error. Counting missing results, 70.10% of all valid ground-truth pixels were within 1 px. This is one calibrated scene, not a general accuracy guarantee. Ground truth was used only for evaluation, never to fill the point cloud. Export: 17,461 colored visible-surface points in metres.

4. **One-photo learned depth, real benchmark.** Depth Anything V2 Small received only the left motorcycle photograph. Its relative inverse-depth prediction had Spearman rank correlation 0.9719 with ground-truth disparity. It correctly ordered nearer/farther pixels for 98.97% of 144,011 sampled pairs whose true depths differed by more than 10%. All 370,500 prediction pixels were finite; 360,076 had valid ground truth. One MPS forward pass plus output resizing took 1.13 seconds. These are global depth-ordering results, not metric dimensions or fine-detail accuracy. Many random pairs are easy; training overlap with this familiar benchmark is unknown. The official checkpoint revision is pinned, hashes are saved, and no ground truth was used for inference or scale calibration.

Each experiment includes its source, JSON measurements and labeled plots. The synthetic scripts include scale ambiguity checks: scaling the entire scene and camera translation together preserves all projected pixels. An image fit alone therefore cannot establish metric truth.

## Files

- `experiments/single_view/run.py`, `metrics.json`, `image_annotations.json`, `single_view_geometry.png`, `noise_and_assumptions.png`.
- `experiments/multiview/run.py`, `results.json`, `baseline_noise_sweep.csv`, `baseline_noise_results.png`, `stereo_reconstruction.png`, `reconstructed_surface.obj` and `.ply`.
- `experiments/real_stereo/run.py`, `results.json`, `comparison.png`, `motorcycle_visible_surface.ply`.
- `experiments/monocular/run.py`, `results.json`, `comparison.png`, `relative_inverse_depth.npy`, and pinned processor/model configs.
- `evidence_manifest.json`: a concrete example of the provenance, units, assumptions and unknowns a downstream LLM should receive.

## Reproduce

Python 3.12 is suitable. A clean environment can be prepared with `python3.12 -m venv .venv` and `.venv/bin/python -m pip install -r requirements.txt`. Run each script from the project root:

```sh
.venv/bin/python experiments/single_view/run.py
.venv/bin/python experiments/multiview/run.py
.venv/bin/python experiments/real_stereo/run.py
```

The stereo script also needs `curl` and downloads approximately 38 MiB of public benchmark data on first execution. Input SHA-256 hashes are recorded in its JSON. The real benchmark has its own source terms; it is not original project data. Synthetic runs are seeded; timing and learned-model numerical results can vary by hardware/runtime.

For the optional learned-depth experiment, install `requirements-monocular.txt`, run the real-stereo script to obtain its input data, then run `.venv/bin/python experiments/monocular/run.py`. It downloads the pinned 99 MB checkpoint directly into RAM on each run; it does not cache weights on disk. The script applies the official DINO attention-key renames when loading the older checkpoint into Transformers 5, with strict key/shape validation. Run `python3 build_evidence_manifest.py` after all four experiments to refresh the evidence contract.

The original 2026-12-05 runs reused an existing environment after a failed installation. The retained results identify those dependency versions. The new private repository preparation performs a clean synthetic reproduction separately; see [verification](VERIFICATION.md). Original measurements above are unchanged.

Depth Anything V2 Small was executed in that original study; the other learned models below were researched only. Reported real-stereo runtime measures the two matching calls only and excludes download, image decoding, plotting and export.

## Which image evidence is useful

- **Corners, line segments and vanishing points:** constrain plane orientation, parallel directions and perspective. Real-world parallelism is an assumption to verify.
- **Known lengths or scale markers:** resolve metric scale. A reference on one plane does not give a universal pixels-per-centimetre conversion for the whole image.
- **Planar quadrilaterals and homographies:** rectify a flat surface and measure within it when its metric geometry is known. They do not recover depth away from that plane.
- **Silhouettes and occlusions:** constrain visible boundaries and front/behind ordering. One silhouette does not reveal thickness; multiple silhouettes can still miss concavities.
- **Circles, symmetry and repeated parts:** provide strong parametric constraints if the object really has those properties. They must not be silently imposed on arbitrary objects.
- **Shared texture and parallax across views:** support correspondence, camera estimation and triangulation. Blurred, reflective, transparent and textureless areas remain difficult; moving objects violate a static-scene model.
- **Shadows and shading:** can constrain shape or light direction in suitable setups. Unknown lighting, reflectance and multiple lights can create ambiguous explanations.
- **Human landmarks and pose:** help identify endpoints and articulation. Shoes, hair, posture, occluded feet, camera tilt and differing ground heights affect apparent height. Population proportions are priors, not measurements of an individual.
- **Metadata:** focal length, sensor dimensions, distortion calibration and capture pose can reduce unknowns. Cropping/resizing and missing or incorrect EXIF must be handled.
- **Learned depth, normals and object categories:** supply useful initial estimates. A prediction called metric depth still needs verification against independent dimensions.

## Proposed first product slice

Start with rigid, matte objects with clear edges: a box, small piece of furniture or mechanical part. Support an annotated single photograph with one measured dimension, then add overlapping views. Extract observations with vision tools; ask for confirmation of key references; solve cameras and geometric constraints numerically; fit a parametric shape or measured surface; render it back into all source views; validate dimensions against held-out physical measurements. Add generated hidden surfaces only as a separately labeled completion.

The LLM should orchestrate tools, recognize objects, explain assumptions and request the most informative next view. Numerical geometry, optimization and measurement checks should run in code. A useful structured observation carries image ID, pixel coordinates, coordinate convention, uncertainty, source method and visibility. A constraint carries units, provenance and assumptions. Geometry should distinguish observed, inferred and unknown regions.

The next meaningful validation is a small set of physical objects with ruler/caliper measurements withheld from fitting: compare an unconstrained image-to-3D baseline against the same pipeline with dimensions, planes, symmetry and extra views added one at a time. Measure dimension error, surface error, completeness and failure rate. The current tests have not yet measured the improvement of an LLM or generative 3D model.

## Primary research and implementation sources

- [Criminisi, Reid and Zisserman: Single View Metrology](https://www.robots.ox.ac.uk/~vgg/publications/2000/Criminisi00a/) establishes projective measurement from vanishing geometry and references, including uncertainty.
- [OpenCV calibration and 3D reconstruction](https://docs.opencv.org/4.13.0/d9/d0c/group__calib3d.html) and [StereoSGBM](https://docs.opencv.org/4.13.0/d2/d85/classcv_1_1StereoSGBM.html) provide numerical building blocks used here.
- [COLMAP tutorial](https://colmap.github.io/tutorial.html) describes camera estimation, sparse reconstruction, dense depth, fusion and meshing from overlapping photographs.
- [Middlebury 2014 data and calibration](https://vision.middlebury.edu/stereo/data/scenes2014/) supplies the real-image test and the relation `Z = baseline * focal / (disparity + doffs)`.
- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) supplies relative-depth models and separate metric variants. Small is Apache-2.0; check the specific checkpoint before adopting another variant.
- [MoGe](https://github.com/microsoft/MoGe) predicts richer single-image geometry; current MoGe-3 main has Mac compatibility limitations, so pin an appropriate version for local experimentation.
- [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) unifies single/multiple-image geometry. Licensing and metric-output conventions differ by model.
- [VGGT](https://github.com/facebookresearch/vggt) and [DUSt3R](https://github.com/naver/dust3r) are learned camera/geometry reconstruction candidates. Compare specific versions against a conventional baseline before adoption.
- [Photometric stereo under unknown lighting](https://www.weizmann.ac.il/math/ronen/sites/math.ronen/files/uploads/basri_jacobs_kemelmacher_-_photometric_stereo_with_general_unknown_lighting.pdf) explains useful lighting constraints and their ambiguities.

Source capabilities were checked on 5 December 2026. This research inventory is broader than the four executed experiments.
