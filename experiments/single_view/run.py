#!/usr/bin/env python3
"""Synthetic single-view metrology, with annotation-noise and assumption tests.

Run from the repository: .venv/bin/python experiments/single_view/run.py
All estimator inputs are image annotations and ONE known reference height.
The scene generator's camera and target dimensions are used only for rendering
and scoring. This is a controlled geometry test, not a real-photo benchmark.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
SEED = 314159


def hom(p):
    return np.r_[p, 1.0]


def finite(p):
    if abs(p[2]) < 1e-10:
        raise ValueError("Required image point lies at infinity")
    return p[:2] / p[2]


def line(a, b):
    l = np.cross(hom(a), hom(b))
    return l / np.linalg.norm(l[:2])


def vanishing_point(segments):
    """Least-squares intersection of annotated parallel-world line images."""
    lines = np.array([line(a, b) for a, b in segments])
    _, _, vt = np.linalg.svd(lines)
    return vt[-1]


def recover_height(image_data, reference_height):
    """Projective height transfer; no intrinsics, pose or target depth input."""
    b_ref, t_ref, b_tar, t_tar = image_data["points"]
    vx = vanishing_point(image_data["ground_x"])
    vy = vanishing_point(image_data["ground_y"])
    vv = vanishing_point(image_data["vertical"])
    horizon = np.cross(vx, vy)
    horizon /= np.linalg.norm(horizon[:2])
    ground_direction = np.cross(line(b_ref, b_tar), horizon)
    transferred = finite(np.cross(np.cross(hom(t_ref), ground_direction),
                                  np.cross(hom(b_tar), vv)))
    vertical_vp = finite(vv)
    # Signed affine coordinates along the target's vertical image line.
    # h = constant * coordinate / (vanishing_coordinate - coordinate).
    direction = vertical_vp - b_tar
    direction /= np.linalg.norm(direction)
    q_tar = np.dot(t_tar - b_tar, direction)
    q_ref = np.dot(transferred - b_tar, direction)
    q_inf = np.dot(vertical_vp - b_tar, direction)
    ratio = (q_tar / (q_inf - q_tar)) / (q_ref / (q_inf - q_ref))
    return reference_height * ratio, {
        "horizon": horizon, "transferred_top": transferred,
        "vertical_vanishing_point": vertical_vp,
        "ground_direction": ground_direction,
    }


def make_scene(ground_offset=0.0, global_scale=1.0):
    # World coordinates: x right, y forward on ground, z up.
    camera = np.array([0.0, -8.0, 2.2]) * global_scale
    look_at = np.array([0.0, 4.0, 1.0]) * global_scale
    forward = look_at - camera
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    rotation = np.stack([right, -up, forward])
    intrinsic = np.array([[950., 0, 600.], [0, 950., 400.], [0, 0, 1.]])

    def project(world):
        world = np.array(world, dtype=float) * global_scale
        p = intrinsic @ rotation @ (world - camera)
        assert p[2] > 0
        return finite(p)

    ref_h, target_h = 2.0, 1.72
    points = np.array([project(p) for p in [
        [-1.8, 1., 0.], [-1.8, 1., ref_h],
        [1.2, 5.5, ground_offset], [1.2, 5.5, ground_offset + target_h],
    ]])
    segments = {
        "ground_x": [[[-4, y, 0], [4, y, 0]] for y in [0, 3, 6, 9]],
        "ground_y": [[[x, -1, 0], [x, 10, 0]] for x in [-4, -2, 2, 4]],
        "vertical": [[[x, y, 0], [x, y, 3]] for x, y in [(-4, 0), (4, 0), (-4, 8), (4, 8)]],
    }
    observed = {key: np.array([[project(a), project(b)] for a, b in pairs])
                for key, pairs in segments.items()}
    observed["points"] = points
    truth = {"reference_height_m": ref_h * global_scale,
             "target_height_m": target_h * global_scale,
             "camera_height_m": camera[2],
             "target_ground_offset_m": ground_offset * global_scale}
    return observed, truth


def add_noise(observed, sigma, rng):
    return {key: values + rng.normal(0, sigma, values.shape)
            for key, values in observed.items()}


def noise_trials(observed, truth, trials=2000):
    rng = np.random.default_rng(SEED)
    rows = []
    for sigma in [0.0, 0.5, 1.0, 2.0, 4.0]:
        estimates, failed = [], 0
        for _ in range(trials):
            try:
                estimate, _ = recover_height(add_noise(observed, sigma, rng), truth["reference_height_m"])
                if not np.isfinite(estimate) or estimate <= 0:
                    failed += 1
                else:
                    estimates.append(estimate)
            except (ValueError, np.linalg.LinAlgError):
                failed += 1
        estimates = np.array(estimates)
        abs_percent = abs(estimates / truth["target_height_m"] - 1) * 100
        rows.append({
            "annotation_noise_sigma_px": sigma, "trials": trials, "failed_trials": failed,
            "median_height_m": float(np.median(estimates)),
            "height_p025_m": float(np.quantile(estimates, .025)),
            "height_p975_m": float(np.quantile(estimates, .975)),
            "median_absolute_error_percent": float(np.median(abs_percent)),
            "p95_absolute_error_percent": float(np.quantile(abs_percent, .95)),
        })
    return rows


def plot_scene(observed, estimated, details, naive, truth):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(12, 7))
    fig.patch.set_facecolor("#f5f5f2")
    ax.set_facecolor("#f5f5f2")
    for key in ["ground_x", "ground_y", "vertical"]:
        for a, b in observed[key]:
            ax.plot(*np.array([a, b]).T, color="#c3c7ca", lw=1,
                    ls=":" if key == "vertical" else "-")
    h = details["horizon"]
    xx = np.array([60, 1140])
    yy = -(h[0] * xx + h[2]) / h[1]
    ax.plot(xx, yy, color="#697078", ls="--", lw=1.3)
    ax.text(68, yy[0] - 12, "Ground-plane horizon inferred from parallel lines", color="#444b52")
    br, tr, bt, tt = observed["points"]
    transferred = details["transferred_top"]
    ax.plot(*np.array([br, tr]).T, color="#116d70", lw=9, solid_capstyle="round")
    ax.plot(*np.array([bt, tt]).T, color="#273b51", lw=9, solid_capstyle="round")
    ax.scatter(*observed["points"].T, c="white", edgecolor="#222222", zorder=5, s=40)
    ax.plot(*np.array([tr, transferred]).T, "--", color="#116d70", lw=1.4)
    ax.plot(*np.array([bt, transferred]).T, ":", color="#116d70", lw=2)
    ax.scatter(*transferred, s=45, marker="x", color="#116d70", zorder=5)
    ax.annotate("Known reference: 2.00 m\nCloser to the camera", xy=tr, xytext=(130, 160),
                arrowprops={"arrowstyle": "-", "color": "#116d70"}, color="#116d70")
    ax.annotate("Target truth: 1.72 m\nFarther from the camera", xy=tt, xytext=(820, 160),
                arrowprops={"arrowstyle": "-", "color": "#273b51"}, color="#273b51")
    ax.annotate("2.00 m transferred to target depth", xy=transferred, xytext=(800, 350),
                arrowprops={"arrowstyle": "-", "color": "#116d70"}, color="#116d70")
    ax.text(75, 660, f"Naive image-height ratio: {naive:.3f} m ({100*(naive/truth['target_height_m']-1):+.1f}%)\n"
            f"Perspective-corrected estimate: {estimated:.3f} m", fontsize=13,
            color="#273b51", va="top")
    ax.set(title="Single-image height recovery — synthetic controlled experiment",
           xlabel="Image x (pixels)", ylabel="Image y (pixels)", xlim=(0, 1200), ylim=(800, 0))
    ax.set_aspect("equal")
    fig.text(.08, .025, "Estimator sees 2D endpoints, parallel-direction annotations and the 2.00 m reference only.\n"
             "Assumptions: shared ground plane, upright objects, pinhole image; camera parameters and target depth are not supplied.",
             fontsize=9, color="#555b61")
    fig.tight_layout(rect=[0, .07, 1, 1])
    fig.savefig(OUT / "single_view_geometry.png", dpi=150)
    plt.close(fig)


def plot_noise(rows, elevated, true_height):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1.5, 1]})
    sigma = np.array([r["annotation_noise_sigma_px"] for r in rows])
    med = np.array([r["median_height_m"] for r in rows])
    lo = np.array([r["height_p025_m"] for r in rows])
    hi = np.array([r["height_p975_m"] for r in rows])
    ax.errorbar(sigma, med, yerr=[med-lo, hi-med], color="#116d70", marker="o", capsize=5,
                label="Median and central 95% of estimates")
    ax.axhline(true_height, color="#273b51", ls="--", label=f"Ground truth: {true_height:.2f} m")
    ax.set(title="Height sensitivity to annotation noise", xlabel="Independent endpoint noise σ (pixels)", ylabel="Recovered height (m)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=.15)
    bx.bar(["Shared plane", "Target base\nraised 0.35 m"], [true_height, elevated], color=["#116d70", "#697078"], width=.55)
    bx.axhline(true_height, color="#273b51", ls="--")
    bx.set(title="A violated assumption creates bias", ylabel="Recovered height (m)", ylim=(0, 2.5))
    for x, value in enumerate([true_height, elevated]):
        bx.text(x, value+.06, f"{value:.3f} m", ha="center")
    fig.suptitle("Synthetic benchmark: 2,000 trials at each noise level", fontsize=13)
    fig.text(.07, .015, "Noise affects reference/target endpoints and all calibration segments. Raised-base case uses exact endpoints. Seed: 314159.", fontsize=8)
    fig.tight_layout(rect=[0, .04, 1, .95])
    fig.savefig(OUT / "noise_and_assumptions.png", dpi=150)
    plt.close(fig)


def main(output_dir=None):
    global OUT
    OUT = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parents[2] / "runs" / "single_view"
    OUT.mkdir(parents=True, exist_ok=True)
    observed, truth = make_scene()
    estimated, details = recover_height(observed, truth["reference_height_m"])
    br, tr, bt, tt = observed["points"]
    naive = truth["reference_height_m"] * np.linalg.norm(tt-bt) / np.linalg.norm(tr-br)
    assert abs(estimated - truth["target_height_m"]) < 1e-8, (estimated, truth)
    # Removing the known reference leaves global physical scale indeterminate.
    ambiguity = []
    for scale in [.5, 1., 2.]:
        other, other_truth = make_scene(global_scale=scale)
        delta = max(float(np.max(abs(other[k]-observed[k]))) for k in observed)
        assert delta < 1e-9
        ambiguity.append({"scene_scale_factor": scale,
                          "target_height_m": other_truth["target_height_m"],
                          "maximum_image_coordinate_difference_px": delta})
    noise = noise_trials(observed, truth)
    elevated_data, _ = make_scene(ground_offset=.35)
    elevated_estimate, _ = recover_height(elevated_data, truth["reference_height_m"])
    wrong_reference_estimate, _ = recover_height(observed, 1.8)
    assert abs(wrong_reference_estimate / estimated - .9) < 1e-9
    result = {
        "experiment": "Synthetic single-view metrology; no learned model or real-photo validation",
        "seed": SEED,
        "estimator_inputs": ["2D reference base and top", "2D target base and top",
                             "four line segments in each of two ground-parallel directions",
                             "four vertical line segments", "reference height in meters"],
        "not_supplied_to_estimator": ["camera intrinsics", "camera pose", "target depth", "target height"],
        "assumptions": ["pinhole camera with no uncorrected lens distortion", "reference and target upright",
                        "reference and target bases on one plane", "correct parallel-direction annotations"],
        "truth": truth,
        "ideal": {"recovered_height_m": float(estimated),
                  "absolute_error_m": float(abs(estimated-truth["target_height_m"])),
                  "naive_pixel_ratio_height_m": float(naive),
                  "naive_error_percent": float(100*(naive/truth["target_height_m"]-1))},
        "noise_trials": noise,
        "assumption_violations": {
            "target_base_raised_035m": {"recovered_height_m": float(elevated_estimate),
                "error_percent": float(100*(elevated_estimate/truth["target_height_m"]-1))},
            "reference_10_percent_too_small": {"recovered_height_m": float(wrong_reference_estimate),
                "error_percent": float(100*(wrong_reference_estimate/truth["target_height_m"]-1))}},
        "global_scale_ambiguity_without_known_reference": ambiguity,
        "self_checks": ["ideal recovery within 1e-8 m", "0.5x/1x/2x scenes project identically within 1e-9 pixels",
                        "reference-scale error propagates proportionally"],
    }
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    (OUT / "image_annotations.json").write_text(json.dumps({k:v.tolist() for k,v in observed.items()}, indent=2) + "\n")
    plot_scene(observed, estimated, details, naive, truth)
    plot_noise(noise, elevated_estimate, truth["target_height_m"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="New output folder; defaults to runs/single_view")
    main(parser.parse_args().output_dir)
