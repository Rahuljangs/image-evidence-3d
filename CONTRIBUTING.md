# Contributing

Start with the [synthetic reproduction](docs/REPRODUCING.md), then describe a concrete geometric failure or a measurable improvement.

- Freeze the reference method, input data and scoring rule before inspecting the final comparison.
- Keep new results in a new output directory. Preserve historical receipts and explain any intended reference update in its own change.
- Report units, coordinate frames, source hashes, assumptions, coverage, rejected points and failure cases alongside error.
- Separate supplied camera/pose/scale knowledge from quantities actually estimated by the method.
- Do not use scoring ground truth to fill predictions, select a favorable example, or silently tune the final comparison.
- Use owned or appropriately licensed synthetic/real inputs. Do not commit private photographs, model weights or raw third-party datasets.

Run `python tools/verify.py` for changes to the geometry or evidence contract. For real-stereo changes, include a new receipt and a comparison using the same verified input hashes. Model experiments need their own environment, checkpoint identity, task metrics and limits; CI deliberately avoids downloading weights.

Original project licensing is still undecided for public release. Keep third-party notices attached to copied material and document its source.
