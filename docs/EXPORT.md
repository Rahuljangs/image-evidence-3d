# Snapshot scope and provenance

Prepared 2026-12-12 from the Image Evidence to Measured 3D research workspace. The original folder and retained original results were not modified.

Included: all four authored experiment runners; the evidence builder; original numeric receipts and annotations; small owned synthetic observation arrays and OBJ/PLY geometry; all synthetic plots; the optional model's small configuration/processor files; original research narrative; and new reproduction/verification/contribution documentation.

Excluded: virtual environments and caches; raw Middlebury photographs, disparity and calibration files; real-scene comparison plots, colored point cloud and relative-depth array; model weights; and the original Git metadata. The numerical result receipts retain hashes and describe the omitted outputs. They are not a claim that those files are in this snapshot.

`SOURCE-MANIFEST.json` records the SHA-256 identities of copied files before preparation changes. The original result JSON files, synthetic data and plots are preserved byte-for-byte. Packaging changes are limited to portable output/cache options, pinned-input verification, execution-date metadata on new runs, the expanded evidence contract, removal of machine-specific prose, and documentation/check tooling. The mathematical solvers and scoring formulas were not changed.

The original root `evidence_manifest.json` remains an archival record with its original artifact references. The current builder writes a new contract, includes the multiview stage, and marks artifact availability explicitly. New runs default to ignored directories rather than overwriting the archive.

A separate `docs/SNAPSHOT-FILES.json` records the original prepared source
snapshot's file hashes, excluding itself. It is retained as historical evidence
and is not a manifest of the later Python package or current checkout.

The 0.1.0 package extraction adds `src/image_evidence_3d`, package metadata,
tests, owned synthetic regression fixtures, an offline example and publishing
workflows. It leaves `experiments/`, the original evidence manifest and both
historical source/snapshot manifests unchanged. Original code and documentation
now use the owner-selected MIT license; third-party terms remain separate.
See [package release scope](PACKAGE-RELEASE.md) for the wheel/sdist contents.
Dataset-derived media remain excluded from these distributions.
