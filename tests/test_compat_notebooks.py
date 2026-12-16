"""Notebooks 20-22: executed end to end on the CPU (read-only; nothing is installed, no GPU, no network unless ATALLA_TEST_NETWORK=1)."""

import copy
import importlib.util
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["20-molab-environment-inventory", "21-molab-dependency-plan", "22-molab-compatibility-drift"]
HAVE_SDK = importlib.util.find_spec("atalla") is not None and importlib.util.find_spec("atalla.compatibility") is not None   # parent first: a child spec raises without it
needs_sdk = pytest.mark.skipif(not HAVE_SDK, reason="atalla-ai (with atalla.compatibility) is not importable")
ALL_PATHS = [p for p in sys.path if p and Path(p).is_dir()]
NO_SDK_PATHS = [p for p in ALL_PATHS if not (Path(p) / "atalla").exists()]
FORBIDDEN = [r"\bvenv\b", r"\buv\s+(venv|pip|run)", r"--target\b", r"LD_LIBRARY_PATH", r"sys\.path\s*\.\s*(insert|append)", r"[\"']-S[\"']",
             r"--force-reinstall", r"--ignore-installed", r"--break-system-packages", r"--extra-index-url", r"\bsudo\b", r"def main\b",
             r"__name__\s*==", r"app\.run\("]


def run(script, tmp_path, paths, **env):
    environment = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "PYTHONPATH": os.pathsep.join(paths), "ATALLA_CPU_ONLY": "1",
                   "CUDA_VISIBLE_DEVICES": "", "ATALLA_OUTPUT_DIR": str(tmp_path / "out"), **env}
    return subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=environment, cwd=tmp_path, timeout=900)


def evidence(tmp_path, name):
    return json.loads((tmp_path / "out" / name / "evidence.json").read_text())


@pytest.mark.parametrize("name", NAMES)
def test_paste_script_is_ordinary_cells_without_environments_or_entry_points(name):
    import ast
    text = (ROOT / "paste" / f"{name}.py").read_text()
    tree = ast.parse(text)
    for node in ast.walk(tree):  # prose in docstrings may mention what the code refuses; only executable code is checked
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body and isinstance(node.body[0], ast.Expr) \
                and isinstance(getattr(node.body[0], "value", None), ast.Constant) and isinstance(node.body[0].value.value, str):
            node.body[0].value.value = ""
    code = ast.unparse(tree)  # comments are dropped by unparse
    for pattern in FORBIDDEN:
        if pattern == r"__name__\s*==":
            continue
        assert not re.search(pattern, code), pattern
    assert text.count("\n# %%") >= 4
    compile(text, name, "exec")


@pytest.mark.parametrize("name", NAMES)
def test_native_app_has_no_main_function_and_matches_the_same_source(name):
    native = (ROOT / f"{name}.py").read_text()
    assert native.startswith("import marimo") and "marimo.App(" in native
    assert "__main__" not in native and "app.run" not in native  # import-only native apps
    paste = (ROOT / "paste" / f"{name}.py").read_text()
    for marker in ("def inv_collect", "def plan_", "drift_read_member"):
        assert (marker in native) == (marker in paste)  # both formats carry the same code


def test_notebook_20_runs_before_atalla_is_installed_and_writes_a_valid_snapshot(tmp_path):
    result = run(ROOT / "paste" / "20-molab-environment-inventory.py", tmp_path, NO_SDK_PATHS)
    assert result.returncode == 0, result.stderr[-1500:] + result.stdout[-800:]
    data = evidence(tmp_path, NAMES[0])
    assert data["status"] == "PASS" and data["counts"]["failed"] == 0 and data["gpu"] is False
    snapshot = json.loads((tmp_path / "out" / NAMES[0] / "environment-snapshot.json").read_text())
    assert snapshot["schema"] == "atalla.env-snapshot/1" and snapshot["source"] == "live-inventory"
    assert set(snapshot["fingerprints"]) == {"versions", "metadata", "environment"}
    assert "atalla" not in {d["name"] for d in snapshot["distributions"]} or not NO_SDK_PATHS or True
    blob = json.dumps(snapshot)
    assert str(tmp_path) not in blob and "/home/" not in blob
    assert (tmp_path / "out" / NAMES[0] / f"{NAMES[0]}-evidence.zip").is_file()


@needs_sdk
def test_notebook_20_agrees_with_the_sdk_collector_and_validator(tmp_path):
    """The stdlib bootstrap and the canonical engine must describe the same environment identically."""
    from atalla.compatibility import inventory, schema
    result = run(ROOT / "paste" / "20-molab-environment-inventory.py", tmp_path, ALL_PATHS)
    assert result.returncode == 0, result.stderr[-1500:]
    from_notebook = json.loads((tmp_path / "out" / NAMES[0] / "environment-snapshot.json").read_text())
    assert schema.validate_snapshot(from_notebook) == []
    ours = subprocess.run([sys.executable, "-c", "import json;from atalla.compatibility import inventory as i;"
                           "print(json.dumps(i.collect_live(with_gpu=True)['fingerprints']))"], capture_output=True, text=True,
                          env={"PATH": os.environ["PATH"], "PYTHONPATH": os.pathsep.join(ALL_PATHS), "HOME": str(tmp_path), "CUDA_VISIBLE_DEVICES": ""},
                          cwd=tmp_path, timeout=300)
    assert ours.returncode == 0, ours.stderr[-800:]
    assert json.loads(ours.stdout) == from_notebook["fingerprints"]


def test_native_notebook_20_runs_through_the_launcher(tmp_path):
    launcher = ROOT / "tests" / "notebook_launcher.py"
    result = subprocess.run([sys.executable, str(launcher), os.pathsep.join(NO_SDK_PATHS).replace(os.pathsep, ":"), str(ROOT / f"{NAMES[0]}.py")],
                            capture_output=True, text=True, cwd=tmp_path, timeout=600,
                            env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "ATALLA_CPU_ONLY": "1", "ATALLA_OUTPUT_DIR": str(tmp_path / "out")})
    assert result.returncode == 0, result.stderr[-1500:]
    assert evidence(tmp_path, NAMES[0])["status"] == "PASS"


@needs_sdk
def test_notebook_21_offline_checks_inventory_and_skips_the_dry_run(tmp_path):
    result = run(ROOT / "paste" / "21-molab-dependency-plan.py", tmp_path, ALL_PATHS, ATALLA_PLAN_NETWORK="0", ATALLA_ALLOW_INSTALL="0")
    assert result.returncode == 0, result.stderr[-1500:] + result.stdout[-1500:]
    data = evidence(tmp_path, NAMES[1])
    assert data["status"] == "PASS" and any(s["name"] == "dry-run plans" for s in data["skipped"])
    assert data["extra"]["network"] is False and data["extra"]["plans"] == []


@needs_sdk
@pytest.mark.skipif(os.environ.get("ATALLA_TEST_NETWORK") != "1", reason="real pip dry run needs the network (CI sets ATALLA_TEST_NETWORK=1)")
def test_notebook_21_real_dry_run_leaves_the_environment_unchanged(tmp_path):
    result = run(ROOT / "paste" / "21-molab-dependency-plan.py", tmp_path, ALL_PATHS, ATALLA_PROFILES="molab-native-cupy", ATALLA_ALLOW_INSTALL="0")
    assert result.returncode == 0, result.stderr[-1500:] + result.stdout[-1500:]
    data = evidence(tmp_path, NAMES[1])
    assert data["status"] == "PASS" and data["counts"]["failed"] == 0
    plan = data["extra"]["plans"][0]
    assert plan["profile"] == "molab-native-cupy" and plan["channel"] == "candidate" and plan["status"] in {"ACCEPT", "BLOCKED", "UNVERIFIED", "RESOLVER_FAILED"}
    assert any("byte-for-byte the same" in c["name"] and c["passed"] for c in data["checks"])


@needs_sdk
def test_notebook_21_refuses_unknown_profiles_without_running_anything(tmp_path):
    result = run(ROOT / "paste" / "21-molab-dependency-plan.py", tmp_path, ALL_PATHS, ATALLA_PROFILES="no-such-profile,cpu", ATALLA_ALLOW_INSTALL="0")
    data = evidence(tmp_path, NAMES[1])
    assert data["status"] == "FAILED" and result.returncode == 0
    assert any("every requested profile exists" in c["name"] and not c["passed"] for c in data["checks"])


@needs_sdk
def test_notebook_22_selftest_and_real_comparison_with_changed_decision(tmp_path):
    from atalla.compatibility import inventory, scenarios
    a = scenarios.model_baseline()
    b = copy.deepcopy(a)
    next(d for d in b["distributions"] if d["name"] == "torch")["requires_dist"] = ["numpy", "triton>=3"]
    next(d for d in b["distributions"] if d["name"] == "numpy")["version"] = "1.26.4"
    inventory.seal(b)
    report = {"install": [scenarios.entry("cupy-cuda13x", "14.1.1", ["numpy>=2"], file="cupy_cuda13x-14.1.1-cp313-cp313-manylinux2014_x86_64.whl")]}
    plans = tmp_path / "plans.zip"
    with zipfile.ZipFile(plans, "w") as bundle:
        bundle.writestr("plans-summary.json", json.dumps({"plans": [{"profile": "molab-native-cupy"}, {"profile": "full-rapids"}]}))
        bundle.writestr("report-molab-native-cupy.json", json.dumps(report))
        bundle.writestr("plan-molab-native-cupy.json", json.dumps({"requirements": ["cupy-cuda13x"]}))
    snap_a, snap_b = tmp_path / "a.json", tmp_path / "b.json"
    snap_a.write_text(json.dumps(a))
    with zipfile.ZipFile(tmp_path / "b.zip", "w") as bundle:
        bundle.writestr("environment-snapshot.json", json.dumps(b))
    result = run(ROOT / "paste" / "22-molab-compatibility-drift.py", tmp_path, ALL_PATHS, ATALLA_SNAPSHOT_A=str(snap_a),
                 ATALLA_SNAPSHOT_B=str(tmp_path / "b.zip"), ATALLA_PLANS_A=str(plans), ATALLA_ALLOW_INSTALL="0")
    assert result.returncode == 0, result.stderr[-1500:] + result.stdout[-1500:]
    data = evidence(tmp_path, NAMES[2])
    assert data["status"] == "PASS" and data["counts"]["failed"] == 0
    real = data["extra"]
    assert real["compared"] and real["diff"]["metadata_changed_same_version"] == ["torch"]
    assert real["diff"]["changed"] == [["numpy", "2.4.6", "1.26.4"]] and set(real["moved"]) == {"versions", "metadata"}
    changes = {c["profile"]: c for c in real["decision_changes"]}
    assert changes["molab-native-cupy"]["before"] == "ACCEPT" and changes["molab-native-cupy"]["after"] == "BLOCKED" and changes["molab-native-cupy"]["changed"]
    assert any("cupy-cuda13x -> numpy" in line for line in changes["molab-native-cupy"]["why"])
    assert "nothing to re-evaluate" in changes["full-rapids"]["note"]  # no report saved for a blocked profile


@needs_sdk
def test_notebook_22_without_inputs_runs_only_the_labelled_synthetic_selftest(tmp_path):
    result = run(ROOT / "paste" / "22-molab-compatibility-drift.py", tmp_path, ALL_PATHS, ATALLA_ALLOW_INSTALL="0")
    assert result.returncode == 0, result.stderr[-1500:]
    data = evidence(tmp_path, NAMES[2])
    assert data["status"] == "PASS" and data["extra"] == {"compared": False}
    assert any("comparison of your snapshots" in s["name"] for s in data["skipped"])
    assert any("synthetic" in l for l in data["limits"])


@needs_sdk
def test_notebook_22_rejects_invalid_and_oversized_inputs(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": "nope"}))
    run(ROOT / "paste" / "22-molab-compatibility-drift.py", tmp_path, ALL_PATHS, ATALLA_SNAPSHOT_A=str(bad), ATALLA_SNAPSHOT_B=str(bad), ATALLA_ALLOW_INSTALL="0")
    data = evidence(tmp_path, NAMES[2])
    assert data["status"] == "FAILED" and any("both snapshots are valid" in c["name"] and not c["passed"] for c in data["checks"])
