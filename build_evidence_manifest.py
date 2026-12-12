"""Combine executed results into an explicit, LLM-readable evidence contract.

Run with retained evidence by default, or --results-root runs after all experiments.
New contracts go to runs/evidence_manifest.json unless --output is specified.
This describes existing outputs; it performs no new reconstruction.
"""
from pathlib import Path
import argparse
from datetime import datetime, timezone
import json

ROOT = Path(__file__).resolve().parent


def main(results_root=ROOT / "experiments", output=ROOT / "runs" / "evidence_manifest.json"):
    results_root = Path(results_root).resolve()
    prefix = str(results_root.relative_to(ROOT)) if results_root.is_relative_to(ROOT) else "selected-results"
    multi = json.loads((results_root / "multiview/results.json").read_text())
    height = json.loads((results_root / "single_view/metrics.json").read_text())
    stereo = json.loads((results_root / "real_stereo/results.json").read_text())
    mono = json.loads((results_root / "monocular/results.json").read_text())
    noise = next(row for row in height["noise_trials"] if row["annotation_noise_sigma_px"] == 1)
    manifest = {
        "schema_version": "0.1", "purpose": "Evidence contract example for a downstream reconstruction agent",
        "created_on": datetime.now(timezone.utc).date().isoformat(), "original_protocol_date": "2026-12-05", "units": {"length": "m", "image_coordinates": "px"},
        "policy": "Do not promote an assumption or a generated hidden surface into an observed measurement.",
        "scene_relationships": "Synthetic experiments use separate scenes; real stereo and monocular experiments share the same Motorcycle benchmark scene.",
        "multiview": {
            "scene_kind": "synthetic_calibrated_triangulation",
            "observations": {"file": f"{prefix}/multiview/synthetic_observations.npz", "origin": "simulated_projection_with_seeded_noise"},
            "geometry": {"file": f"{prefix}/multiview/reconstructed_surface.obj", "units": "m", "topology": "supplied_grid", "hidden_surface_completion": False},
            "scale_reference": "provided camera baseline; separate measured-edge recovery exercise",
            "validation": multi["checks"],
            "assumptions": multi["assumptions"],
            "unknowns": ["real image feature matching", "estimated camera poses", "occluded surfaces"],
        },
        "single_view": {
            "scene_kind": "synthetic_solver_verification",
            "observations": {"file": f"{prefix}/single_view/image_annotations.json",
                             "origin": "simulated_pinhole_projection", "coordinate_origin": "top_left",
                             "x_direction": "right", "y_direction": "down"},
            "scale_reference": {"value": 2.0, "unit": "m", "provenance": "provided_synthetic_reference"},
            "measurement": {"name": "target_height", "value": height["ideal"]["recovered_height_m"],
                            "unit": "m", "method": "projective_height_transfer",
                            "status": "estimated_from_2d_and_reference"},
            "sensitivity_scenario": {
                "annotation_noise_sigma_px": 1, "trials": noise["trials"],
                "central_95_percent_simulated_height_interval_m": [noise["height_p025_m"], noise["height_p975_m"]],
                "interpretation": "Monte Carlo sensitivity under stated independent Gaussian noise; not a calibrated real-image confidence interval."
            },
            "assumptions": height["assumptions"],
            "failure_example": height["assumption_violations"]["target_base_raised_035m"],
            "unknowns": ["target surface shape", "target thickness", "hidden surfaces", "real-world annotation error"]
        },
        "real_stereo": {
            "scene_kind": "real_calibrated_benchmark",
            "source": stereo["source"], "input_provenance": stereo["inputs"],
            "camera": {"status": "provided_by_dataset", "baseline_m": stereo["baseline_mm"] / 1000,
                       "focal_px": stereo["focal_px_resized"],
                       "principal_point_px": stereo["principal_point_resized"],
                       "image_size_px": stereo["input_size_px"],
                       "axis_convention": "x right, y down, z forward; origin left camera optical centre"},
            "geometry": {"file": f"{prefix}/real_stereo/motorcycle_visible_surface.ply",
                         "type": "colored_point_cloud", "vertices": stereo["exported_vertices"],
                         "units": "m", "status": "triangulated_visible_surface_estimate",
                         "scale_provenance": "known_camera_baseline",
                         "filter": "left_right_disparity_consistency_without_ground_truth",
                         "watertight": False, "hidden_surface_completion": False},
            "validation": {"source": "independent_dataset_depth_used_only_for_scoring",
                           "population": "full_resolution_of_test_depth_map_before_point_cloud_subsampling",
                           "metric_scope": "camera_axis_depth_on_accepted_pixels",
                           **stereo["left_right_consistent"]},
            "assumptions": stereo["assumptions"],
            "unknowns": ["unmatched and rejected geometry", "unseen backsides", "per-point calibrated uncertainty", "accuracy on other objects"]
        },
        "monocular": {
            "scene_kind": "real_benchmark_one_photo",
            "model_id": mono["model_id"], "model_revision": mono["model_revision"],
            "checkpoint_sha256": mono["file_sha256"]["model.safetensors"],
            "input_image_sha256": mono["image_sha256"],
            "prediction": {"file": f"{prefix}/monocular/relative_inverse_depth.npy",
                           "status": "learned_relative_depth_estimate", "use_as": "soft_geometric_prior",
                           "units": "arbitrary_inverse_depth", "metric_scale": "unknown",
                           "direction": "larger_values_are_closer"},
            "validation": {"spearman_correlation": mono["spearman_correlation_prediction_vs_gt_disparity"],
                           "ordinal_pair_accuracy_percent": mono["ordinal_pair_accuracy_percent"],
                           "eligible_pairs": mono["ordinal_pairs_with_gt_depth_separation_gt10percent"],
                           "eligibility": "true depths differ by more than 10% of nearer depth",
                           "ground_truth_used_for_inference_or_calibration": False},
            "limitations": mono["limitations"]
        },
        "not_evaluated": ["LLM-generated model accuracy", "generative 3D baseline vs constrained generation",
                          "automatic single-view annotation", "automatic camera calibration", "monocular metric scale recovery",
                          "complete object meshing", "physical validation of real human height"],
    }
    manifest["artifact_availability"] = {
        f"{prefix}/{name}": "present in selected result tree" if (results_root / name).is_file() else "not present; regenerate with its experiment runner"
        for name in ["single_view/image_annotations.json", "multiview/synthetic_observations.npz", "multiview/reconstructed_surface.obj", "real_stereo/motorcycle_visible_surface.ply", "monocular/relative_inverse_depth.npy"]
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT / "experiments", help="Folder containing single_view, real_stereo, monocular result folders")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "evidence_manifest.json")
    args = parser.parse_args()
    main(args.results_root, args.output)
