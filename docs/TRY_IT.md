# A guided trial of the geometry evidence

The project grew out of image-based height analysis: a known object and perspective can sometimes reveal a dimension, but the result depends on the reference and scene assumptions. The intended next use is to supply such measurements to a 3D-building agent. The four PoCs establish a small evidence layer; they do not yet measure whether an LLM produces a better final object.

## Inspect the results without installing anything

Start with these retained artifacts in the repository:

1. [Single-view illustration](../experiments/single_view/single_view_geometry.png): reference and target are at different depths. A pixel ratio gives 1.154 m; projective transfer gives the synthetic target's 1.720 m.
2. [Noise and assumption failure](../experiments/single_view/noise_and_assumptions.png): small annotation error produces a spread; violating the common-ground-plane assumption produces a systematic bias.
3. [Baseline comparison](../experiments/multiview/baseline_noise_results.png): at the same image noise, camera separation changes 3D accuracy substantially even though image reprojection error stays similar.
4. [Real stereo receipt](../experiments/real_stereo/results.json): read error and accepted-pixel coverage together. The colored cloud represents visible accepted surface points, not a closed object or an inferred backside.
5. [Monocular receipt](../experiments/monocular/results.json): rank/order accuracy assesses near/far consistency. The output unit is explicitly arbitrary inverse depth, with no established metric scale.

These figures and JSON files are the project's own experiment evidence, not a browser inference service. The original interactive presentation was a local editor Canvas; it was not a deployed web application and is not required to inspect the results here.

## Run the verified free local trial

Follow the Python 3.12 setup in the [reproduction guide](REPRODUCING.md), then run:

```sh
python tools/verify.py
```

This uses local CPU computation, no paid API, no account, no learned-model download and no network requests after dependencies are installed. It writes new outputs under `runs/verification/`. A successful receipt reports:

- `passed: true`.
- 62 single-view and 222 multiview numerical comparisons against retained evidence.
- Four experiment sections in the assembled contract.
- No changes to the retained experiment files.

The calculations deliberately include failure examples. Passing verification means those outcomes were reproduced; it does not mean every assumption is valid for a new photo.

## Change one assumption

After the synthetic dependencies are installed, the following example uses the existing solver functions. It creates no result files and does not edit the source:

```sh
python - <<'PY'
import runpy

study = runpy.run_path("experiments/single_view/run.py")
for ground_offset, reference in [(0.0, 2.0), (0.35, 2.0), (0.0, 1.8)]:
    observations, truth = study["make_scene"](ground_offset=ground_offset)
    estimate, _ = study["recover_height"](observations, reference)
    error = 100 * (estimate / truth["target_height_m"] - 1)
    print(f"base offset={ground_offset:.2f} m, supplied reference={reference:.2f} m "
          f"-> estimate={estimate:.3f} m, error={error:+.2f}%")
PY
```

Expected estimates are approximately **1.720 m**, **2.045 m**, and **1.548 m**. The second case raises the target base by 35 cm while leaving the solver's shared-plane assumption in place. The third supplies a reference that is 10% too small, so the recovered target is also 10% too small. The actual target remains 1.72 m in all three cases.

The estimator's input contract is specific: `points` contains reference base, reference top, target base and target top; `ground_x` and `ground_y` each contain four annotated image segments in a world-parallel ground direction; `vertical` contains four vertical-direction segments. Coordinates are pixels, with the origin at top left. Camera parameters and target dimensions are used by simulation/scoring, not passed to `recover_height`.

An arbitrary real photograph still needs correct annotations and justified assumptions. The current code has no automatic detector or upload interface that supplies them for you.

## Compare visual fit with geometric accuracy

This standard-library-only snippet reads the retained comparison without rerunning it:

```sh
python - <<'PY'
import json
from pathlib import Path

result = json.loads(Path("experiments/multiview/results.json").read_text())
for row in result["sweep"]:
    if row["pixel_noise_sigma"] == 0.5 and row["baseline_m"] in (0.03, 1.0):
        print(f"baseline={row['baseline_m']:.2f} m: "
              f"3D error={row['median_3d_error_cm']:.2f} cm, "
              f"reprojection error={row['median_reprojection_error_px']:.3f} px")
PY
```

The 3 cm and 1 m camera separations have approximately 32.19 cm and 1.01 cm median 3D error respectively, but both reproject at roughly 0.24 px. A plausible render from the input viewpoint can therefore conceal substantial depth error. These scenes have exact supplied poses and correspondences; they do not include real feature-matching failures.

## From a demonstration to a physical object

The original research proposed this next experiment; it has not been performed:

1. Choose a rigid, matte object with clear edges, such as a box, a small piece of furniture or a mechanical part.
2. Record image observations: corners, edge/plane relationships, silhouettes, visible landmarks, overlap across views and relevant camera metadata. Keep every annotation tied to its image and pixel convention.
3. Provide one or more known reference dimensions for fitting. Keep separate ruler/caliper measurements withheld for independent evaluation.
4. Label assumptions such as upright objects, a shared ground plane, symmetry or fixed camera calibration. Preserve uncertain or occluded regions explicitly.
5. Freeze an unconstrained baseline and a comparison supplied with references/geometry, then evaluate the same object and images. Measure held-out dimension error, surface completeness and failure rate; a visually convincing result alone is insufficient.
6. Add a view or reference when it resolves a specific unknown. Treat generated thickness/backside detail as completion unless supported by additional evidence.

In that proposed workflow, an LLM would organize observations, suggest the next informative view and explain assumptions. Numerical solvers would enforce constraints and score measurements. A learned depth map could initialize a soft prior, while its metre scale and hidden surfaces remain unverified.

## Related upstream browser illustration

The [official Depth Anything V2 Space](https://huggingface.co/spaces/depth-anything/Depth-Anything-V2) is maintained by the model authors. Its public API reported `RUNNING` and a ready domain on 2026-12-12. Its [checked app source](https://huggingface.co/spaces/depth-anything/Depth-Anything-V2/blob/fae40e32b82d49845a91a8d697bac8a21176fd61/app.py) selects the **Large** model; this repository's measured run used a pinned **Small** checkpoint.

It is a related illustration of relative depth, not this project's hosted demo or a reproduction of the reported scores. Anonymous inference, queue availability and current quota were not verified in this documentation pass. The reproducible local geometry trial above has no paid-service dependency.
