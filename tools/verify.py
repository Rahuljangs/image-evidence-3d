#!/usr/bin/env python3
"""Reproduce the synthetic studies and check preserved evidence without a model."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(expected, actual, path="root"):
    if isinstance(expected, dict):
        assert expected.keys() == actual.keys(), f"Schema changed at {path}"
        return sum(compare(value, actual[key], f"{path}.{key}") for key, value in expected.items())
    if isinstance(expected, list):
        assert len(expected) == len(actual), f"Length changed at {path}"
        return sum(compare(a, b, f"{path}[{i}]") for i, (a, b) in enumerate(zip(expected, actual)))
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        assert math.isfinite(actual) and math.isclose(expected, actual, rel_tol=1e-6, abs_tol=1e-6), f"Numerical mismatch at {path}"
        return 1
    assert expected == actual, f"Value changed at {path}"
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "verification")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    assert not output.is_relative_to(ROOT / "experiments"), "Use a new output folder outside retained evidence"
    output.mkdir(parents=True, exist_ok=True)
    original = {p: digest(p) for p in (ROOT / "experiments").rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    environment = dict(os.environ, MPLCONFIGDIR=str(output / "matplotlib-cache"))
    checks = {}
    for name, filename in [("single_view", "metrics.json"), ("multiview", "results.json")]:
        with (output / f"{name}.log").open("w") as log:
            subprocess.run([sys.executable, str(ROOT / f"experiments/{name}/run.py"), "--output-dir", str(output / name)], check=True, stdout=log, stderr=subprocess.STDOUT, env=environment)
        expected = json.loads((ROOT / f"experiments/{name}/{filename}").read_text())
        actual = json.loads((output / name / filename).read_text())
        checks[name] = {"passed": True, "numeric_values_compared": compare(expected, actual)}
    contract = output / "evidence_manifest.json"
    subprocess.run([sys.executable, str(ROOT / "build_evidence_manifest.py"), "--output", str(contract)], check=True, stdout=subprocess.DEVNULL)
    manifest = json.loads(contract.read_text())
    assert all(name in manifest for name in ["single_view", "multiview", "real_stereo", "monocular"])
    stereo = json.loads((ROOT / "experiments/real_stereo/results.json").read_text())
    mono = json.loads((ROOT / "experiments/monocular/results.json").read_text())
    assert manifest["real_stereo"]["validation"]["median_depth_error_mm"] == stereo["left_right_consistent"]["median_depth_error_mm"]
    assert manifest["monocular"]["validation"]["ordinal_pair_accuracy_percent"] == mono["ordinal_pair_accuracy_percent"]
    assert manifest["monocular"]["prediction"]["metric_scale"] == "unknown"
    assert not manifest["real_stereo"]["geometry"]["hidden_surface_completion"]
    assert all(digest(p) == sha for p, sha in original.items()), "A retained evidence file changed"
    checks["evidence_contract"] = {"passed": True, "experiments": 4, "retained_files_unchanged": len(original)}
    receipt = {"passed": True, "scope": "Fresh seeded synthetic studies and retained real-result contract consistency; no learned model, network request or new real-scene validation.", "numeric_tolerance": {"relative": 1e-6, "absolute": 1e-6}, "checks": checks}
    (output / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
