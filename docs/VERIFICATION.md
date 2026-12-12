# Verification receipt — 2026-12-12

The private preparation used a clean Python 3.12.15 environment installed from `requirements.txt`. The original working folder and its Git history were not changed.

## Fresh checks

- **Full single-view study:** passed the solver's exact recovery, scale-ambiguity and reference-error checks; all 62 numeric values matched the retained receipt at absolute/relative tolerance 1e-6. This includes 2,000 annotation-noise trials at each of five levels.
- **Full synthetic multiview study:** passed noiseless triangulation, projective scale invariance and measured-edge scale recovery; all 222 numeric values matched the retained receipt at the same tolerance. The original 100-trial noisy sweep was rerun, not replaced by a smaller smoke test.
- **Evidence contract:** all four stages present; retained stereo and monocular metrics matched their source receipts; unknown monocular scale and absent hidden-surface completion remained explicit. All 19 retained experiment files were unchanged by the synthetic verification.
- **Real stereo rerun:** used an external copy of the four existing benchmark files, each verified against the original SHA-256. Raw and filtered metric dictionaries, 17,461-vertex count, image size and baseline matched the original exactly. Runtime was measured again but was not substituted for the historical timing or presented as a performance comparison.
- **Input integrity:** a valid cached file passed without network access; a changed calibration file and an unknown input filename were both rejected. These checks exercise the new acquisition guards.
- **Optional model provenance:** the two included configuration-file hashes matched the retained model receipt. Source syntax was checked; the 99 MB model was not downloaded or executed during this preparation.

The 2026-12-05 learned-depth result remains historical evidence. This preparation does not add a second scene, a model generalization result, a physical dimension validation, or a new training run. GitHub Actions runs the two synthetic studies and contract checks on Ubuntu; remote CI status is separate from this local receipt.

## Repeating these checks

`python tools/verify.py` regenerates the synthetic plots and geometry in a separate ignored output tree, validates the contract, and checks that retained evidence did not change. The [reproduction guide](REPRODUCING.md) covers the optional stereo rerun and learned-model environment. Benchmark images and derived artifacts remain local rather than entering the repository.
