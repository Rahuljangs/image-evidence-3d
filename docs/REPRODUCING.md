# Reproducing the experiments

Run commands from the repository root with Python 3.12. The retained `experiments/` files are historical evidence. New output defaults to ignored `runs/` folders; choose a fresh `--output-dir` for each comparison. Do not point that flag at an archived experiment folder.

## Offline synthetic studies

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-synthetic.txt
python tools/verify.py
```

The verification command executes the full seeded single-view noise study and multiview baseline/noise sweep. It compares result schemas and numeric values with retained receipts (absolute/relative tolerance 1e-6), checks the evidence contract, and confirms that no retained file changed. It does not merely check that scripts exit successfully. Numerical variation beyond that tolerance is a reason to investigate the environment, not to overwrite the reference.

The synthetic `.npz` file is a small, owned numerical fixture containing observations, cameras, reconstructed points and separately labeled truth. It is not a model checkpoint. OBJ connectivity is supplied by the grid rather than recovered from photographs.

Read `runs/verification/verification.json` first: it should report `passed: true`, 62 single-view numeric comparisons, 222 multiview comparisons, and a valid four-stage contract. Open `runs/verification/single_view/noise_and_assumptions.png` to see the assumption failure, then `runs/verification/multiview/baseline_noise_results.png` to compare 3D error with reprojection error. The generated synthetic mesh is `runs/verification/multiview/reconstructed_surface.obj`; its grid topology is supplied.

The [guided trial](TRY_IT.md) adds a short no-output-file example that changes the ground-plane assumption and reference height. It also explains exactly what someone must supply before adapting the ideas to a real photograph. The current runners do not accept an arbitrary uploaded image and infer all annotations or camera poses automatically.

## Real calibrated stereo

```sh
python -m pip install -r requirements.txt
python experiments/real_stereo/run.py
```

This requires `curl` and downloads approximately 38 MiB from the official Middlebury source into `data/middlebury/Motorcycle-perfect/`. The script checks all four files against the SHA-256 values recorded by the original study before processing. A changed or incomplete cached input is rejected. The script does not silently accept a different dataset revision.

To use an existing verified cache and a separate output folder:

```sh
python experiments/real_stereo/run.py \
  --data-dir /path/to/Motorcycle-perfect \
  --output-dir runs/stereo-repeat
```

New outputs include `comparison.png`, `motorcycle_visible_surface.ply` and `results.json`. Ground-truth disparity is used for scoring only. Input calibration, baseline and the provided `ndisp` bound are used by reconstruction. The matching timer excludes downloads, decoding, plotting and exports.

Inspect both `left_right_consistent.median_depth_error_mm` and `left_right_consistent.coverage_of_gt_valid_pct`. The retained result is 7.03 mm at 75.91% coverage: ignoring rejected/unmatched pixels would overstate the completeness of the reconstruction. `p90_depth_error_mm` is 39.63 mm. These measure depth along the left camera's Z axis, not all object dimensions or full-mesh accuracy.

## Optional learned relative depth

```sh
python -m pip install -r requirements-monocular.txt
python experiments/monocular/run.py
```

Run the stereo command first to populate the benchmark cache. The learned-depth runner downloads the **99,173,660-byte** pinned checkpoint into RAM on each run; it does not store model weights on disk. It uses MPS when available, otherwise CPU, with no CUDA-specific path. This is optional and is not part of CI.

Model revision: `depth-anything/Depth-Anything-V2-Small-hf@5426e4f0f36572d16453bbda7a8389317b1bef99`. Configuration, processor and checkpoint hashes must match the original provenance. The loader applies the explicit DINO attention-key rename required by the recorded Transformers 5 environment, then requires every state-dictionary key and shape to match. It never enables arbitrary repository code or loads a pickle checkpoint.

The retained package versions were used in the original study. Clean installation of the geometry dependencies was checked during preparation; the optional complete learned-model environment and inference were not rerun. New learned results should record their environment and timing separately.

The resulting `.npy` values are arbitrary relative inverse-depth units. Do not read them as metres or infer a person's height from their numerical range. The official external [Depth Anything V2 demo](https://huggingface.co/spaces/depth-anything/Depth-Anything-V2) can illustrate this model family, but its checked app uses Large and does not reproduce this repository's pinned Small benchmark. No hosted demo is required by the verified local workflow.

## Build a fresh evidence contract

From the retained numeric evidence:

```sh
python build_evidence_manifest.py --output runs/retained-evidence.json
```

After all four runners have produced results in `runs/`:

```sh
python build_evidence_manifest.py --results-root runs --output runs/fresh-evidence.json
```

The builder does no reconstruction. It copies reported metrics, identifies the chosen result tree, includes all four experiment types and marks whether each referenced artifact is present. The original root manifest remains unchanged; its older references to omitted artifacts are historical records, not a claim that those files are bundled.
