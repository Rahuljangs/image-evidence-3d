#!/usr/bin/env python3
"""Small calibrated two-view geometry experiment (SYNTHETIC, not image matching).

Run from the project root:
    python experiments/multiview/run.py

Dependencies: numpy, matplotlib. No trained weights, network calls, or GPU.
The retained measurements were produced with the versions recorded in requirements.txt.

The inputs to reconstruction are two sets of 2D point coordinates, camera
intrinsics, and camera poses. Correspondences and poses are supplied exactly;
this does NOT evaluate feature detection, matching, pose estimation, occlusion,
texture reconstruction, a real camera, or an end-to-end scanning product.
Ground truth is used only to simulate observations and evaluate results. The
triangulator never receives the true 3D coordinates. A separate scale exercise
reconstructs with unit baseline and then uses one measured 1.5 m edge.

The surface mesh has supplied grid connectivity. Its export does not imply
that topology or invisible surfaces have been inferred from photographs.
"""

from pathlib import Path
import argparse
import csv
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUT = Path(__file__).resolve().parent
SEED = 20261205
K = np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 480.0], [0.0, 0.0, 1.0]])
NX, NY = 26, 20


def make_surface():
    x, y = np.meshgrid(np.linspace(-0.75, 0.75, NX), np.linspace(-0.5, 0.5, NY))
    z = 4.5 + 0.3 * np.sin(2.0 * np.pi * (x + 0.75) / 1.5) * np.cos(np.pi * y)
    return np.column_stack([x.ravel(), y.ravel(), z.ravel()])


def cameras(baseline):
    p1 = K @ np.column_stack([np.eye(3), np.zeros(3)])
    p2 = K @ np.column_stack([np.eye(3), [-baseline, 0.0, 0.0]])
    return p1, p2


def project(points, camera):
    q = np.column_stack([points, np.ones(len(points))]) @ camera.T
    return q[:, :2] / q[:, 2:3]


def triangulate(uv1, uv2, p1, p2):
    """Homogeneous DLT: four image equations, SVD per point."""
    a = np.stack(
        [
            uv1[:, 0, None] * p1[2] - p1[0],
            uv1[:, 1, None] * p1[2] - p1[1],
            uv2[:, 0, None] * p2[2] - p2[0],
            uv2[:, 1, None] * p2[2] - p2[1],
        ],
        axis=1,
    )
    _, _, vh = np.linalg.svd(a)
    homogeneous = vh[:, -1, :]
    return homogeneous[:, :3] / homogeneous[:, 3:4]


def errors(estimate, truth, uv1, uv2, p1, p2):
    reproj = np.stack([project(estimate, p1) - uv1, project(estimate, p2) - uv2])
    homogeneous = np.column_stack([estimate, np.ones(len(estimate))])
    behind = ((homogeneous @ p1[2]) <= 0) | ((homogeneous @ p2[2]) <= 0)
    return {
        "position_error_m": np.linalg.norm(estimate - truth, axis=1),
        "absolute_depth_error_m": np.abs(estimate[:, 2] - truth[:, 2]),
        "reprojection_error_px": np.linalg.norm(reproj, axis=2).ravel(),
        "behind_camera": behind,
    }


def summarize(values):
    return {
        "median_3d_error_cm": float(100 * np.median(values["position_error_m"])),
        "p95_3d_error_cm": float(100 * np.percentile(values["position_error_m"], 95)),
        "median_depth_error_cm": float(100 * np.median(values["absolute_depth_error_m"])),
        "median_reprojection_error_px": float(np.median(values["reprojection_error_px"])),
        "p95_reprojection_error_px": float(np.percentile(values["reprojection_error_px"], 95)),
        "negative_depth_percent": float(100 * np.mean(values["behind_camera"])),
    }


def export_surface(points):
    with (OUT / "reconstructed_surface.ply").open("w") as f:
        f.write("ply\nformat ascii 1.0\ncomment Synthetic calibrated stereo; known grid topology\n")
        f.write(f"element vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\n")
        f.write("end_header\n")
        np.savetxt(f, points, fmt="%.9f")
    with (OUT / "reconstructed_surface.obj").open("w") as f:
        f.write("# Synthetic stereo reconstruction; coordinates in metres; supplied grid topology\n")
        for p in points:
            f.write("v %.9f %.9f %.9f\n" % tuple(p))
        for iy in range(NY - 1):
            for ix in range(NX - 1):
                a = iy * NX + ix + 1
                b, c, d = a + 1, a + NX, a + NX + 1
                f.write(f"f {a} {b} {c}\nf {b} {d} {c}\n")


def main(output_dir=None):
    global OUT
    OUT = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parents[2] / "runs" / "multiview"
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    truth = make_surface()
    baseline_values = [0.03, 0.10, 0.50, 1.0]
    noise_values = [0.0, 0.25, 0.5, 1.0, 2.0]
    trials = 100
    sweep = []
    for baseline in baseline_values:
        p1, p2 = cameras(baseline)
        exact1, exact2 = project(truth, p1), project(truth, p2)
        assert np.all((exact1[:, 0] >= 0) & (exact1[:, 0] < 1280))
        assert np.all((exact2[:, 0] >= 0) & (exact2[:, 0] < 1280))
        for noise in noise_values:
            values = []
            for _ in range(trials if noise else 1):
                uv1 = exact1 + rng.normal(0, noise, exact1.shape)
                uv2 = exact2 + rng.normal(0, noise, exact2.shape)
                estimated = triangulate(uv1, uv2, p1, p2)
                values.append(errors(estimated, truth, uv1, uv2, p1, p2))
            pooled = {key: np.concatenate([v[key] for v in values]) for key in values[0]}
            sweep.append({"baseline_m": baseline, "pixel_noise_sigma": noise,
                          "sample_count": len(pooled["position_error_m"]), **summarize(pooled)})

    # Hold out a fresh noise draw for a concrete mesh export and illustration.
    baseline, noise = 1.0, 0.5
    p1, p2 = cameras(baseline)
    exact1, exact2 = project(truth, p1), project(truth, p2)
    uv1 = exact1 + rng.normal(0, noise, exact1.shape)
    uv2 = exact2 + rng.normal(0, noise, exact2.shape)
    estimate = triangulate(uv1, uv2, p1, p2)
    export_surface(estimate)
    np.savez_compressed(OUT / "synthetic_observations.npz", uv1=uv1, uv2=uv2,
                        K=K, p1=p1, p2=p2, truth_for_evaluation=truth,
                        reconstructed=estimate)

    # Absolute scale: scaling both baseline and world leaves every pixel unchanged.
    arbitrary_factor = 3.7
    s1, s2 = cameras(baseline * arbitrary_factor)
    scale_pixel_difference = float(max(
        np.max(np.abs(project(truth * arbitrary_factor, s1) - exact1)),
        np.max(np.abs(project(truth * arbitrary_factor, s2) - exact2)),
    ))

    # A separate 25 cm-baseline case, reconstructed with assumed unit baseline.
    # Correct scale comes only from the supplied physical edge length, not true baseline.
    actual_baseline = 0.25
    real_p1, real_p2 = cameras(actual_baseline)
    unit_p1, unit_p2 = cameras(1.0)
    known_length_m = 1.5
    scale_trials = []
    for sigma in [0.0, 0.5, 1.0]:
        scale_factors, position_errors, raw_lengths = [], [], []
        for _ in range(trials if sigma else 1):
            a = project(truth, real_p1) + rng.normal(0, sigma, (len(truth), 2))
            b = project(truth, real_p2) + rng.normal(0, sigma, (len(truth), 2))
            arbitrary_cloud = triangulate(a, b, unit_p1, unit_p2)
            edge_in_arbitrary_units = np.linalg.norm(arbitrary_cloud[NX - 1] - arbitrary_cloud[0])
            recovered_scale = known_length_m / edge_in_arbitrary_units
            corrected = arbitrary_cloud * recovered_scale
            scale_factors.append(recovered_scale)
            raw_lengths.append(edge_in_arbitrary_units)
            position_errors.extend(np.linalg.norm(corrected - truth, axis=1))
        scale_trials.append({
            "pixel_noise_sigma": sigma,
            "median_raw_edge_arbitrary_units": float(np.median(raw_lengths)),
            "median_scale_metres_per_arbitrary_unit": float(np.median(scale_factors)),
            "scale_p05": float(np.percentile(scale_factors, 5)),
            "scale_p95": float(np.percentile(scale_factors, 95)),
            "median_3d_error_after_reference_cm": float(100 * np.median(position_errors)),
            "p95_3d_error_after_reference_cm": float(100 * np.percentile(position_errors, 95)),
        })

    # Meaningful numerical checks: exact reconstruction and projective scale invariance.
    exact_rows = [r for r in sweep if r["pixel_noise_sigma"] == 0]
    assert max(r["p95_3d_error_cm"] for r in exact_rows) < 1e-7
    assert scale_pixel_difference < 1e-9
    assert scale_trials[0]["p95_3d_error_after_reference_cm"] < 1e-7

    results = {
        "experiment": "Synthetic calibrated stereo, supplied correspondences and camera poses",
        "seed": SEED,
        "image_size_px": [1280, 960],
        "focal_length_px": 1000,
        "points": len(truth),
        "trials_per_nonzero_noise_case": trials,
        "world_units": "metres",
        "surface_depth_range_m": [float(truth[:, 2].min()), float(truth[:, 2].max())],
        "noise_model": "Independent zero-mean Gaussian perturbation of x,y in both views; sigma in pixels",
        "assumptions": [
            "Exact camera intrinsics and relative poses are supplied.",
            "2D point correspondences are supplied, not found in images.",
            "No lens distortion, rolling shutter, motion, or mismatched features.",
            "Main baseline sweep knows physical baseline, hence metric scale.",
            "Scale experiment instead knows a 1.5 m edge; absolute scale otherwise ambiguous.",
            "Mesh connectivity is supplied from the synthetic grid; hidden surfaces are not reconstructed.",
        ],
        "sweep": sweep,
        "scale_invariance": {"world_and_baseline_scale_factor": arbitrary_factor,
                             "maximum_image_change_px": scale_pixel_difference},
        "reference_scale_recovery": {"physical_reference_length_m": known_length_m,
                                     "simulation_baseline_m": actual_baseline,
                                     "reconstruction_baseline_arbitrary_units": 1.0,
                                     "cases": scale_trials},
        "exported_example": {"baseline_m": baseline, "pixel_noise_sigma": noise,
                             **summarize(errors(estimate, truth, uv1, uv2, p1, p2))},
        "checks": {"noiseless_reconstruction": "passed", "scale_invariance": "passed",
                   "noiseless_reference_scale_recovery": "passed"},
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    with (OUT / "baseline_noise_sweep.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sweep[0]))
        writer.writeheader()
        writer.writerows(sweep)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), layout="constrained")
    for baseline in baseline_values:
        rows = [r for r in sweep if r["baseline_m"] == baseline and r["pixel_noise_sigma"] > 0]
        axes[0].plot([r["pixel_noise_sigma"] for r in rows], [r["median_3d_error_cm"] for r in rows],
                     marker="o", label=f"{100 * baseline:g} cm baseline")
        axes[1].plot([r["pixel_noise_sigma"] for r in rows], [r["median_reprojection_error_px"] for r in rows],
                     marker="o", label=f"{100 * baseline:g} cm baseline")
    axes[0].set(xlabel="Image-coordinate noise, sigma (px)", ylabel="Median 3D position error (cm)",
                title="Wider camera separation improves depth accuracy", yscale="log")
    axes[1].set(xlabel="Image-coordinate noise, sigma (px)", ylabel="Median reprojection error (px)",
                title="Small image error does not guarantee accurate depth")
    axes[0].legend(fontsize=9)
    axes[1].legend(fontsize=9)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle("Synthetic stereo at 4.2–4.8 m: exact cameras and supplied point matches", fontsize=13)
    fig.supxlabel("Source: local simulation · seed 20261205 · 100 trials × 520 points per nonzero-noise case", fontsize=9)
    fig.savefig(OUT / "baseline_noise_results.png", dpi=180)
    plt.close(fig)

    fig = plt.figure(figsize=(12, 7.5), layout="constrained")
    ax1, ax2 = fig.add_subplot(2, 2, 1), fig.add_subplot(2, 2, 2)
    for ax, uv, title in [(ax1, uv1, "Camera 1: synthetic point observations"),
                          (ax2, uv2, "Camera 2: synthetic point observations")]:
        scatter = ax.scatter(uv[:, 0], uv[:, 1], c=truth[:, 2], s=10, cmap="viridis")
        ax.set(xlim=(200, 850), ylim=(650, 300), xlabel="Image x (px)", ylabel="Image y (px)", title=title)
        ax.set_aspect("equal")
    fig.colorbar(scatter, ax=[ax1, ax2], label="True depth for illustration (m)", shrink=0.8)
    ax3 = fig.add_subplot(2, 1, 2, projection="3d")
    ax3.plot_wireframe(truth[:, 0].reshape(NY, NX), truth[:, 1].reshape(NY, NX), truth[:, 2].reshape(NY, NX),
                       color="#566b82", alpha=0.5, rstride=2, cstride=2, label="True synthetic surface")
    ax3.scatter(*estimate[::3].T, c="#c16d3c", s=6, label="Triangulated points")
    ax3.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z / depth (m)",
            title="Recovered surface: 1 m baseline, 0.5 px annotation noise")
    ax3.legend(loc="upper left", fontsize=9)
    ax3.view_init(elev=25, azim=-67)
    fig.suptitle("2D correspondences → triangulated 3D; camera calibration supplied", fontsize=14)
    fig.supxlabel("Synthetic geometry test only. Mesh topology is supplied. No real-photo feature matching tested.", fontsize=9)
    fig.savefig(OUT / "stereo_reconstruction.png", dpi=180)
    plt.close(fig)
    print(json.dumps({"exported_example": results["exported_example"],
                      "baseline_noise_0.5px": [r for r in sweep if r["pixel_noise_sigma"] == 0.5],
                      "scale_invariance": results["scale_invariance"],
                      "scale_recovery": scale_trials,
                      "checks": results["checks"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="New output folder; defaults to runs/multiview")
    main(parser.parse_args().output_dir)
