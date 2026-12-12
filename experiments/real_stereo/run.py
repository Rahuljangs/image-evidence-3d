"""Measured real-photo stereo proof of concept, not single-image inference.

Run: python experiments/real_stereo/run.py
Dependencies: numpy, opencv-python(-headless), matplotlib, Pillow.
Downloads ~38 MiB of public Middlebury Motorcycle-perfect benchmark files.
Known calibration and baseline supply metric scale; GT is used ONLY to score.
No hyperparameter search against GT. This is one scene, not a benchmark suite.
Sources:
https://vision.middlebury.edu/stereo/data/scenes2014/
https://docs.opencv.org/4.x/d2/d85/classcv_1_1StereoSGBM.html
"""
from pathlib import Path
import argparse
from datetime import datetime, timezone
import hashlib
import json
import re
import subprocess
import time

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[1] / "data" / "middlebury" / "Motorcycle-perfect"
SOURCE = "https://vision.middlebury.edu/stereo/data/scenes2014/datasets/Motorcycle-perfect/"

EXPECTED_SHA256 = {'calib.txt': '04ad21246ac7beb81fd7d8d9ad908da855f89c0818dcd90461d6d3a50f96d48b', 'im0.png': 'caed0f8d075dd962c3720b134c6684f3b8e0cbd621c608c626093c6427b08edf', 'im1.png': '3202c23bdab212b31f4f6505607f0d539a8bdf59fc20ea85cc2b5a43012ac3c0', 'disp0.pfm': 'e380ceec77374a25ab0632c5cefe9c5f431aff545f8397157d3915566a77c2fd'}


def download(name):
    DATA.mkdir(parents=True, exist_ok=True)
    if name not in EXPECTED_SHA256:
        raise ValueError("Unknown benchmark input")
    p = DATA / name
    if not p.exists():
        print("Downloading", name, flush=True)
        tmp = p.with_suffix(p.suffix + ".part")
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                        "--max-time", "120", "--output", str(tmp), SOURCE + name], check=True)
        tmp.replace(p)
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    if actual != EXPECTED_SHA256[name]:
        raise ValueError(f"SHA-256 mismatch for {name}; refusing changed benchmark data")
    return p


def read_pfm(path):
    with path.open("rb") as f:
        assert f.readline().strip() == b"Pf"
        w, h = map(int, f.readline().split())
        scale = float(f.readline())
        data = np.fromfile(f, dtype="<f4" if scale < 0 else ">f4")
    return np.flipud(data.reshape(h, w)).copy()


def score(mask, gt_valid, disparity, gt_disparity, depth, gt_depth):
    selected = mask & gt_valid
    d_err = np.abs(disparity[selected] - gt_disparity[selected])
    z_err = np.abs(depth[selected] - gt_depth[selected])
    rel = z_err / gt_depth[selected]
    good = selected & (np.abs(disparity - gt_disparity) <= 1.0)
    return {
        "evaluated_pixels": int(selected.sum()),
        "coverage_of_gt_valid_pct": float(100 * selected.sum() / gt_valid.sum()),
        "median_disparity_error_px": float(np.median(d_err)),
        "mean_disparity_error_px": float(d_err.mean()),
        "bad_gt1px_pct_of_evaluated": float(100 * (d_err > 1).mean()),
        "median_depth_error_mm": float(1000 * np.median(z_err)),
        "p90_depth_error_mm": float(1000 * np.percentile(z_err, 90)),
        "median_relative_depth_error_pct": float(100 * np.median(rel)),
        "p90_relative_depth_error_pct": float(100 * np.percentile(rel, 90)),
        "within_1px_pct_of_all_gt_valid_including_unmatched": float(100 * good.sum() / gt_valid.sum()),
    }


def export_ply(path, xyz, colors):
    with path.open("w") as f:
        f.write("ply\nformat ascii 1.0\ncomment units meters; visible surfaces only\n")
        f.write(f"element vertex {len(xyz)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p, c in zip(xyz, colors):
            f.write(f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {c[0]} {c[1]} {c[2]}\n")


def main(output_dir=None, data_dir=None):
    global ROOT, DATA
    if data_dir is not None:
        DATA = Path(data_dir)
    ROOT = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parents[2] / "runs" / "real_stereo"
    ROOT.mkdir(parents=True, exist_ok=True)
    paths = {name: download(name) for name in ("calib.txt", "im0.png", "im1.png", "disp0.pfm")}
    calib = dict(line.split("=", 1) for line in paths["calib.txt"].read_text().splitlines() if "=" in line)
    cam = np.array([float(n) for n in re.findall(r"[-+]?\d*\.?\d+", calib["cam0"])]).reshape(3, 3)
    scale = 0.25
    baseline_m = float(calib["baseline"]) / 1000
    doffs = float(calib["doffs"]) * scale
    fx = cam[0, 0] * scale
    # OpenCV resize maps pixel centres: principal points must include the offset.
    cx = (cam[0, 2] + 0.5) * scale - 0.5
    cy = (cam[1, 2] + 0.5) * scale - 0.5
    left = cv2.imread(str(paths["im0.png"]))
    right = cv2.imread(str(paths["im1.png"]))
    assert left is not None and right.shape == left.shape
    size = (int(left.shape[1] * scale), int(left.shape[0] * scale))
    left = cv2.resize(left, size, interpolation=cv2.INTER_AREA)
    right = cv2.resize(right, size, interpolation=cv2.INTER_AREA)
    # Ground truth sampled at resize pixel centres using nearest-neighbour;
    # no interpolation across infinities or depth discontinuities.
    gt_full = read_pfm(paths["disp0.pfm"])
    xs = np.rint((np.arange(size[0]) + .5) / scale - .5).astype(int)
    ys = np.rint((np.arange(size[1]) + .5) / scale - .5).astype(int)
    gt = gt_full[np.ix_(ys, xs)] * scale
    gt_valid = np.isfinite(gt) & (gt > 0)
    gt_depth = np.full_like(gt, np.nan)
    gt_depth[gt_valid] = baseline_m * fx / (gt[gt_valid] + doffs)
    num_disp = int(np.ceil(float(calib["ndisp"]) * scale / 16) * 16)
    block_size = 5
    kwargs = dict(numDisparities=num_disp, blockSize=block_size,
                  P1=8 * 3 * block_size**2, P2=32 * 3 * block_size**2,
                  disp12MaxDiff=1, preFilterCap=31, uniquenessRatio=10,
                  speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    start = time.perf_counter()
    disp = cv2.StereoSGBM_create(minDisparity=0, **kwargs).compute(left, right).astype(np.float32) / 16
    reverse = cv2.StereoSGBM_create(minDisparity=-num_disp, **kwargs).compute(right, left).astype(np.float32) / 16
    matching_seconds = time.perf_counter() - start
    valid = disp > 0
    depth = np.full_like(disp, np.nan)
    depth[valid] = baseline_m * fx / (disp[valid] + doffs)
    yy, xx = np.indices(disp.shape)
    xr = np.rint(xx - disp).astype(int)
    in_bounds = (xr >= 0) & (xr < size[0])
    reverse_at_match = reverse[yy, np.clip(xr, 0, size[0] - 1)]
    consistent = valid & in_bounds & (reverse_at_match > -num_disp - 1) & (np.abs(disp + reverse_at_match) <= 1)
    raw_stats = score(valid, gt_valid, disp, gt, depth, gt_depth)
    filtered_stats = score(consistent, gt_valid, disp, gt, depth, gt_depth)

    # Export depends on predictions and image-only consistency, never GT.
    sample = consistent & (xx % 4 == 0) & (yy % 4 == 0)
    z = depth[sample]
    xyz = np.column_stack(((xx[sample] - cx) * z / fx, (yy[sample] - cy) * z / fx, z))
    rgb = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
    export_ply(ROOT / "motorcycle_visible_surface.ply", xyz, rgb[sample])
    reproj_x = fx * xyz[:, 0] / xyz[:, 2] + cx
    assert np.max(np.abs(reproj_x - xx[sample])) < 1e-9
    assert np.all(np.isfinite(xyz)) and np.all(xyz[:, 2] > 0)

    result = {
        "experiment": "real_calibrated_stereo", "date": datetime.now(timezone.utc).date().isoformat(), "protocol_date": "2026-12-05",
        "dataset": "Middlebury 2014 Motorcycle-perfect", "source": SOURCE,
        "status": "executed", "synthetic": False,
        "input_size_px": list(size), "resize_scale": scale,
        "baseline_mm": baseline_m * 1000, "focal_px_resized": fx,
        "principal_point_resized": [cx, cy], "doffs_px_resized": doffs,
        "gt_valid_pixels": int(gt_valid.sum()),
        "gt_depth_range_m": [float(np.nanmin(gt_depth)), float(np.nanmax(gt_depth))],
        "parameters": {**kwargs, "numDisparities": num_disp},
        "matching_seconds_including_reverse": matching_seconds,
        "raw": raw_stats, "left_right_consistent": filtered_stats,
        "exported_vertices": len(xyz),
        "dependencies": {"numpy": np.__version__, "opencv": cv2.__version__, "matplotlib": matplotlib.__version__},
        "assumptions": ["Provided rectified images, intrinsics and known 193.001 mm camera baseline.",
                        "Disparity search range uses the benchmark-provided ndisp bound.",
                        "One fixed parameter set; ground truth used only for scoring, never filling/export.",
                        "Metrics are depth along camera Z, not object dimensions or full 3D mesh error.",
                        "Accuracy reported on accepted pixels; coverage and missing pixels reported separately.",
                        "Downsampling and nearest GT sampling affect depth-boundary errors.",
                        "No monocular model, automatic camera estimation or hidden-surface reconstruction tested."],
        "inputs": {name: {"url": SOURCE + name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for name, path in paths.items()}
    }
    (ROOT / "results.json").write_text(json.dumps(result, indent=2) + "\n")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("Real input: Middlebury Motorcycle (left view)")
    truth = axes[0, 1].imshow(gt_depth, cmap="viridis", vmin=2, vmax=5)
    axes[0, 1].set_title("Measured ground-truth depth")
    fig.colorbar(truth, ax=axes[0, 1], label="Camera Z depth (m)", shrink=.8)
    estimate = axes[1, 0].imshow(np.where(consistent, depth, np.nan), cmap="viridis", vmin=2, vmax=5)
    axes[1, 0].set_title(f"Stereo estimate: {filtered_stats['coverage_of_gt_valid_pct']:.1f}% GT coverage")
    fig.colorbar(estimate, ax=axes[1, 0], label="Camera Z depth (m)", shrink=.8)
    err = np.where(consistent & gt_valid, 100 * np.abs(depth - gt_depth) / gt_depth, np.nan)
    plotted = axes[1, 1].imshow(err, cmap="magma", vmin=0, vmax=10)
    axes[1, 1].set_title(f"Accepted pixels: median {filtered_stats['median_relative_depth_error_pct']:.2f}% error")
    fig.colorbar(plotted, ax=axes[1, 1], label="Absolute relative depth error (%, clipped at 10)", shrink=.8)
    for ax in axes.flat:
        ax.set_xlabel("Image x (pixels)")
        ax.set_ylabel("Image y (pixels)")
    fig.suptitle("Two real photos + known cameras → measured visible 3D surfaces", fontsize=15)
    fig.savefig(ROOT / "comparison.png", dpi=125)
    plt.close(fig)
    print(json.dumps({k: result[k] for k in ["input_size_px", "gt_depth_range_m", "matching_seconds_including_reverse", "raw", "left_right_consistent", "exported_vertices"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="New outputs; defaults to runs/real_stereo")
    parser.add_argument("--data-dir", type=Path, help="Acquisition cache; defaults to data/middlebury/Motorcycle-perfect")
    args = parser.parse_args()
    main(args.output_dir, args.data_dir)
