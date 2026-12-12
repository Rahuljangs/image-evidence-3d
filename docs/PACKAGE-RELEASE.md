# Package release: 0.1.0

The reusable NumPy library is extracted from the retained geometry experiments.
Original experiment runners, observations, plots and result receipts remain
unchanged. The library adds explicit input validation, positive-depth and
ray-angle checks, support for a vertical vanishing point at infinity, typed
result objects and a general evidence-record function. It does not claim a new
real-image benchmark or reproduce the optional learned model.

The wheel contains only `image_evidence_3d`, distribution metadata and the
original-code MIT license. The source distribution also includes package
tests, small owned synthetic regression fixtures, the offline example and
package documentation. It excludes the experiment archive, benchmark/model
files, generated results and local environments. `THIRD_PARTY.md` preserves
the research repository's separate upstream terms.

## Build and verify

```sh
python -m pip install build twine
python -m build
python -m twine check dist/*
python -m pip install --force-reinstall 'dist/image_evidence_3d-0.1.0-py3-none-any.whl' pytest
python -I -m pytest -q tests
python -I examples/offline_geometry.py
```

Run this in a disposable virtual environment. Test the actual wheel from
outside the source tree, then build/install the sdist in a second clean
environment and repeat the example/tests. The `src/` layout and isolated
Python invocation prevent a checkout import from disguising a broken wheel.
The original `python tools/verify.py` still checks the separate historical
synthetic experiments with their pinned plotting environment.

## Publishing

`.github/workflows/package-checks.yml` builds and installs distribution
artifacts on supported Python versions. `release.yml` is manually dispatched
from a version tag such as `v0.1.0`; it requires that the tag and project version
agree, builds and checks the distributions, then publishes through the `pypi`
GitHub environment using PyPI Trusted Publishing. No token is stored in source.

The owner must configure the corresponding PyPI trusted publisher for
`Rahuljangs/image-evidence-3d`, workflow `release.yml`, environment `pypi`, before
dispatch. Repository access, registry project ownership and environment
protection remain separate setup steps. A prepared workflow is not evidence
that a package version has been uploaded. Check the completed publishing run
and registry artifact hashes for the version you use.

## Evidence boundaries

The regression fixtures contain only owned synthetic annotations and a small
subset of the retained synthetic stereo correspondences. Ground truth is used
for tests, not supplied to the triangulator. Neither distributions nor examples
contain private photographs, private collection text, model weights, credentials
or workstation paths. Package tests establish numerical behavior and input
handling, not calibrated accuracy on arbitrary real images.

## Local release verification

On 2026-12-12, all **50 package tests** and the offline example passed against
an installed wheel on Python **3.12.15 / NumPy 2.5.5**, and against an installed
sdist on Python **3.10.22 / NumPy 1.24.4**. Both ran outside the repository with
isolated Python imports. Wheel and sdist metadata passed `twine check`.

Archive inspection found only the intended source, package documentation and
owned synthetic fixtures. Gitleaks reported no leaks in the candidate tree or
the two existing history commits. Additional checks found no workstation paths
or private-source labels; all **23 protected original experiment, manifest and
upstream-license files** matched the pre-extraction commit byte-for-byte.
The local sdist owner metadata was normalized before handoff. Hosted CI and
registry publication are separate later steps, not claimed by these local checks.
