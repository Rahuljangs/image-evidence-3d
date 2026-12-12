# Sources, models and dataset provenance

## Original material

The geometry experiment scripts, seeded synthetic scenes, plots, meshes, evidence contract and research narrative are retained from the project workspace. The owner has selected the [MIT license](LICENSE) for original source code and accompanying documentation, including the extracted `image_evidence_3d` package. Owned synthetic examples and regression fixtures accompany that code. This grant does not relicense third-party material. [Export scope](docs/EXPORT.md) identifies source changes and excluded material.

## Middlebury benchmark

The real-image experiment uses **Motorcycle-perfect** from the [official 2014 Middlebury stereo datasets](https://vision.middlebury.edu/stereo/data/scenes2014/). That source identifies its creators, acquisition paper, calibration convention and permitted disparity search bound. The source page was checked on 2026-12-12; it did not establish a blanket redistribution license for this repository.

Raw images/calibration/disparity and the derived comparison images, colored cloud and prediction array are therefore not bundled. Runners acquire the source directly and create outputs in ignored directories. Numerical measurements and acquisition URLs/hashes remain in the result receipts. Data availability must not be presented as ownership or as an open-source license to the photographs. Resolve the relevant dataset/display terms before distributing those image-derived artifacts publicly.

## Depth Anything V2 Small

The optional model is [Depth Anything V2 Small, Transformers version, at the pinned revision](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/blob/5426e4f0f36572d16453bbda7a8389317b1bef99/README.md). Its model card specifies Apache-2.0. The [upstream repository](https://github.com/DepthAnything/Depth-Anything-V2) credits Lihe Yang and collaborators. This project's contribution is the bounded inference/evaluation experiment, not the pretrained model.

Only its small configuration/processor JSON files are retained, with exact SHA-256 identities in `experiments/monocular/results.json`. Model weights are not included. The [Apache-2.0 text](third_party/DEPTH_ANYTHING_LICENSE.txt) applies to the corresponding upstream material, separately from the MIT license for original project code. Other Depth Anything model sizes can have different terms; this provenance concerns only the pinned Small checkpoint.

## Numerical libraries and prior work

NumPy, Matplotlib, Pillow and OpenCV are external dependencies installed through the pinned requirements files. The optional path also uses SciPy, PyTorch, Torchvision, Transformers and Safetensors; their licenses remain with those distributions. No library source is vendored.

The projective measurement is informed by [Criminisi, Reid and Zisserman, Single View Metrology](https://www.robots.ox.ac.uk/~vgg/publications/2000/Criminisi00a/). The real stereo implementation uses [OpenCV StereoSGBM](https://docs.opencv.org/4.x/d2/d85/classcv_1_1StereoSGBM.html). The full [research notes](docs/RESEARCH_NOTES.md) distinguish these implemented methods from other models that were only investigated.
