#!/usr/bin/env python3
"""One real-photo Depth Anything V2 Small inference, evaluated as RELATIVE depth.

Run: python experiments/monocular/run.py
Requires torch, transformers, safetensors, scipy, numpy, Pillow, matplotlib, cv2.
Uses the benchmark cache created by the real-stereo runner (or --data-dir).
Downloads the pinned official 99 MB checkpoint into RAM; never saves weights.
Only config, provenance, quarter-resolution relative prediction and plot persist.
Ground-truth disparity is used only for evaluation. No metric scale is inferred.
This is one familiar benchmark scene. Possible training overlap is unknown.
"""
from pathlib import Path
import argparse
from datetime import datetime, timezone
import hashlib
import json
import subprocess
import time

import cv2
import numpy as np
from PIL import Image
from scipy.stats import spearmanr
import torch
import transformers
from transformers import DepthAnythingConfig, DepthAnythingForDepthEstimation, DPTImageProcessor
from safetensors.torch import load as load_safetensors
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[1] / "data" / "middlebury" / "Motorcycle-perfect"
MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"
URL = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/"

MODEL_SHA256 = {'config.json': 'c56698d3643dde1f83ea2212759e6b31a22b8f827246a36dd007ee8a22b3ff75', 'preprocessor_config.json': 'd41175c0d889477ca8fc67191e540faef14baf6275157b3fdecf78469e6bbf84', 'model.safetensors': '3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70'}
INPUT_SHA256 = {'calib.txt': '04ad21246ac7beb81fd7d8d9ad908da855f89c0818dcd90461d6d3a50f96d48b', 'im0.png': 'caed0f8d075dd962c3720b134c6684f3b8e0cbd621c608c626093c6427b08edf', 'disp0.pfm': 'e380ceec77374a25ab0632c5cefe9c5f431aff545f8397157d3915566a77c2fd'}


def get_bytes(name):
    if name not in MODEL_SHA256:
        raise ValueError("Unknown model file")
    data = subprocess.run(["curl", "-LfsS", "--max-time", "180", URL + name],
                          check=True, capture_output=True).stdout
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256[name]:
        raise ValueError(f"SHA-256 mismatch for model file {name}")
    return data


def read_pfm(path):
    with path.open("rb") as f:
        assert f.readline().strip() == b"Pf"
        w, h = map(int, f.readline().split())
        scale = float(f.readline())
        arr = np.fromfile(f, dtype="<f4" if scale < 0 else ">f4")
    return np.flipud(arr.reshape(h, w)).copy()


def main(output_dir=None, data_dir=None):
    global ROOT, DATA
    if data_dir is not None:
        DATA = Path(data_dir)
    ROOT = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parents[2] / "runs" / "monocular"
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, expected in INPUT_SHA256.items():
        p = DATA / name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Missing or changed benchmark file {name}; run real_stereo first")
    started = time.perf_counter()
    provenance = {}
    for name in ["config.json", "preprocessor_config.json"]:
        data = get_bytes(name)
        (ROOT / name).write_bytes(data)
        provenance[name] = hashlib.sha256(data).hexdigest()
    config = DepthAnythingConfig.from_dict(json.loads((ROOT / "config.json").read_text()))
    processor = DPTImageProcessor.from_dict(json.loads((ROOT / "preprocessor_config.json").read_text()))
    print("Downloading checkpoint into RAM", flush=True)
    t = time.perf_counter()
    weights = get_bytes("model.safetensors")
    download_seconds = time.perf_counter() - t
    weights_bytes = len(weights)
    provenance["model.safetensors"] = hashlib.sha256(weights).hexdigest()
    state = load_safetensors(weights)
    model = DepthAnythingForDepthEstimation(config)
    # The pinned checkpoint predates Transformers 5 attention-key renaming.
    # Exact Dinov2Model renames from installed transformers/conversion_mapping.py;
    # strict=True below still verifies every key and tensor shape.
    rename_map = {
        "attention.attention.query": "attention.q_proj",
        "attention.attention.key": "attention.k_proj",
        "attention.attention.value": "attention.v_proj",
        "attention.output.dense": "attention.o_proj",
    }
    renaming_applied = any("attention.q_proj" in k for k in model.state_dict())
    if renaming_applied:
        renamed = {}
        for key, value in state.items():
            for old, new in rename_map.items():
                key = key.replace(old, new)
            renamed[key] = value
        state = renamed
    model.load_state_dict(state, strict=True)
    del state, weights
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device).eval()

    rgb_full = np.array(Image.open(DATA / "im0.png").convert("RGB"))
    scale = 0.25
    size = (int(rgb_full.shape[1] * scale), int(rgb_full.shape[0] * scale))
    rgb = cv2.resize(rgb_full, size, interpolation=cv2.INTER_AREA)
    inputs = processor(images=Image.fromarray(rgb), return_tensors="pt")
    processed_shape = list(inputs["pixel_values"].shape)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    print(f"Running one forward pass on {device}, tensor {processed_shape}", flush=True)
    if device == "mps":
        torch.mps.synchronize()
    t = time.perf_counter()
    with torch.inference_mode():
        result = model(**inputs).predicted_depth
        result = torch.nn.functional.interpolate(result.unsqueeze(1), size=(size[1], size[0]),
                                                 mode="bicubic", align_corners=False).squeeze()
    if device == "mps":
        torch.mps.synchronize()
    inference_seconds = time.perf_counter() - t
    prediction = result.float().cpu().numpy()
    del model, inputs, result
    assert np.isfinite(prediction).all(), "Non-finite model outputs; evaluation aborted"
    np.save(ROOT / "relative_inverse_depth.npy", prediction)

    gt_full = read_pfm(DATA / "disp0.pfm")
    xs = np.rint((np.arange(size[0]) + 0.5) / scale - 0.5).astype(int)
    ys = np.rint((np.arange(size[1]) + 0.5) / scale - 0.5).astype(int)
    disparity = gt_full[np.ix_(ys, xs)] * scale
    calib = dict(line.split("=", 1) for line in (DATA / "calib.txt").read_text().splitlines() if "=" in line)
    doffs = float(calib["doffs"]) * scale
    valid = np.isfinite(disparity) & (disparity > 0) & np.isfinite(prediction)
    pred_valid, disp_valid = prediction[valid], disparity[valid]
    rho = float(spearmanr(pred_valid, disp_valid).statistic)
    rng = np.random.default_rng(20261205)
    pairs = rng.integers(0, len(pred_valid), (200000, 2))
    # Inverse depth proportional to disparity+doffs; constant metric factor cancels.
    za = 1 / (disp_valid[pairs[:, 0]] + doffs)
    zb = 1 / (disp_valid[pairs[:, 1]] + doffs)
    separated = np.abs(za - zb) / np.minimum(za, zb) > 0.10
    pairs = pairs[separated]
    true_order = np.sign(disp_valid[pairs[:, 0]] - disp_valid[pairs[:, 1]])
    predicted_order = np.sign(pred_valid[pairs[:, 0]] - pred_valid[pairs[:, 1]])
    accuracy = float(100 * np.mean(predicted_order == true_order))

    results = {
        "status": "success", "executed_on": datetime.now(timezone.utc).date().isoformat(),
        "experiment": "Single-photo learned RELATIVE inverse depth on Middlebury Motorcycle-perfect",
        "model_id": MODEL, "model_revision": REVISION,
        "model_card": f"https://huggingface.co/{MODEL}",
        "model_license_as_reported_by_official_card": "Apache-2.0",
        "input_image": "benchmark-cache/im0.png",
        "source_scene": "https://vision.middlebury.edu/stereo/data/scenes2014/datasets/Motorcycle-perfect/",
        "image_sha256": hashlib.sha256((DATA / "im0.png").read_bytes()).hexdigest(),
        "file_sha256": provenance,
        "weights_downloaded_bytes": weights_bytes, "weights_saved_to_disk": False,
        "torch_version": torch.__version__, "transformers_version": transformers.__version__,
        "official_v4_to_v5_dinov2_key_renaming_applied": renaming_applied,
        "device": device, "input_size_px": list(size), "model_tensor_shape": processed_shape,
        "forward_passes": 1, "download_seconds": download_seconds,
        "forward_and_output_resize_seconds": inference_seconds,
        "total_seconds": time.perf_counter() - started,
        "valid_ground_truth_pixels": int(valid.sum()),
        "finite_prediction_pixels": int(np.isfinite(prediction).sum()),
        "total_prediction_pixels": int(prediction.size),
        "spearman_correlation_prediction_vs_gt_disparity": rho,
        "ordinal_pairs_sampled": 200000,
        "ordinal_pairs_with_gt_depth_separation_gt10percent": int(len(pairs)),
        "ordinal_pair_accuracy_percent": accuracy,
        "ordinal_sampling_seed": 20261205,
        "output_units": "arbitrary relative inverse-depth units, NOT metres",
        "ground_truth_used_for_inference_or_calibration": False,
        "limitations": [
            "One familiar benchmark scene, not a generalization benchmark; training overlap unknown.",
            "Rank/order metrics measure closer-vs-farther consistency, not dimensions or metric accuracy.",
            "Random pixel pairs often span easy large depth differences; accuracy is not local-boundary quality.",
            "Ground truth is sampled at quarter-resolution pixel centres; boundary sampling can affect scores.",
            "Ground truth and calibration are evaluation-only; model receives one RGB image.",
            "No 3D mesh, hidden surface inference, camera estimation, or scale recovery is evaluated here.",
        ],
    }
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.7), layout="constrained")
    axes[0].imshow(rgb)
    axes[0].set_title("One RGB image supplied to model")
    p = axes[1].imshow(prediction, cmap="magma")
    axes[1].set_title("Predicted relative inverse depth")
    fig.colorbar(p, ax=axes[1], shrink=0.75, label="Arbitrary units; brighter = closer")
    q = axes[2].imshow(np.where(valid, disparity, np.nan), cmap="magma")
    axes[2].set_title("Ground-truth disparity: evaluation only")
    fig.colorbar(q, ax=axes[2], shrink=0.75, label="Disparity (px, quarter resolution)")
    for ax in axes:
        ax.set_xlabel("Image x (px)")
        ax.set_ylabel("Image y (px)")
    fig.suptitle(f"Depth Anything V2 Small: rank correlation {rho:.3f}; depth ordering {accuracy:.1f}%", fontsize=13)
    fig.supxlabel("One Middlebury Motorcycle scene. No metric depth claimed. Training overlap unknown.", fontsize=10)
    fig.savefig(ROOT / "comparison.png", dpi=150)
    plt.close(fig)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="New outputs; defaults to runs/monocular")
    parser.add_argument("--data-dir", type=Path, help="Benchmark cache; defaults to data/middlebury/Motorcycle-perfect")
    args = parser.parse_args()
    main(args.output_dir, args.data_dir)
