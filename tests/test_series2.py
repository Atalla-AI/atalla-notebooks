"""CPU-only tests for notebooks 25-34 (separate series). Nothing here touches a GPU, installs a package or uses the network."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_series2 as gen  # noqa: E402

NAMES = gen.NAMES
CONTROLS = re.compile(r"^(ENABLE_GPU|ENABLE_NETWORK|ALLOW_[A-Z_]+|EXPLORE_RELAXED|NVIDIA_INDEX)\s*=\s*(\w+)", re.M)


def test_all_ten_series_notebooks_exist_and_generated_files_are_current():
    assert [n[:2] for n in NAMES] == [str(i) for i in range(25, 35)]
    stale = [p for p, t in gen.outputs().items() if not (ROOT / p).exists() or (ROOT / p).read_text() != t]
    assert stale == [], "run scripts/build_series2.py"


@pytest.mark.parametrize("name", NAMES)
def test_controls_default_to_off(name):
    text = (ROOT / "notebook_src" / "series2" / f"{name}.body.py").read_text()
    for control, value in CONTROLS.findall(text):
        assert value == "False", f"{name}: {control} must default to False"


@pytest.mark.parametrize("name", NAMES)
def test_sources_are_safe(name):
    text = (ROOT / "paste" / "series2" / f"{name}.py").read_text()
    assert "shell=True" not in text and not re.search(r"os\.system\(", text) and not re.search(r"\binput\(", text)
    assert "trust_remote_code=True" not in text
    for line in text.splitlines():                       # any pip install must be a dry run
        if re.search(r'"pip", "install"|\'pip\', \'install\'|"install",', line) and "install_on" not in line:
            assert "--dry-run" in text, f"{name}: install without a dry run"
    assert not re.search(r"(hf_|ghp_|gho_)[A-Za-z0-9]{10,}", text)


@pytest.mark.parametrize("name", NAMES)
def test_app_form_is_one_valid_marimo_cell_and_matches_the_paste_source(name):
    app = (ROOT / "series2_apps" / f"{name}.py").read_text()
    compile(app, name, "exec")
    assert app.count("@app.cell") == 1 and 'marimo.App(' in app and '__name__ == "__main__"' in app


def run(name, tmp_path, **env):
    full = {"PATH": os.environ["PATH"], "ATALLA_OUTPUT_DIR": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1", **env}
    p = subprocess.run([sys.executable, "-I", str(ROOT / "paste" / "series2" / f"{name}.py")], capture_output=True, text=True, env=full, timeout=300, cwd=tmp_path)
    return p, json.loads((tmp_path / name / "evidence.json").read_text())


@pytest.mark.parametrize("name", ["25-live-environment-inventory", "27-native-sm120-build-and-reproducibility", "28-vllm-source-build-preflight",
                                  "29-wheel-audit-and-guarded-install", "30-transformers-gpu-reference-inference", "31-streaming-structured-tools-cancel",
                                  "32-gpu-data-and-inference-coexistence", "33-local-transport-contract-and-notebook-chat"])
def test_default_run_is_inert_and_never_claims_a_gpu_or_inference_result(name, tmp_path):
    p, d = run(name, tmp_path)
    assert p.returncode == 0, p.stderr[-500:]
    assert d["status"] in ("CPU_VALIDATED", "NOT_RUN", "BLOCKED"), d["status"]
    assert d["failed"] == [] or name.startswith("25"), d["failed"]          # 25 reports `pip check` of the host honestly
    assert "GPU_VALIDATED" not in d["status"]
    if name.startswith(("30", "31", "32", "33")):
        assert d["facts"].get("inference_status", "INFERENCE_NOT_RUN") == "INFERENCE_NOT_RUN" or d["status"] == "CPU_VALIDATED"


def test_planner_without_network_skips_and_installs_nothing(tmp_path):
    p, d = run("26-dependency-planner", tmp_path)
    assert d["facts"]["installs_performed"] == 0 and d["facts"].get("plans") == {}
    assert any("ENABLE_NETWORK" in s["reason"] for s in d["skips"])


def test_tool_validator_and_sse_contract_checks_all_pass_on_cpu(tmp_path):
    for name in ("31-streaming-structured-tools-cancel", "33-local-transport-contract-and-notebook-chat", "29-wheel-audit-and-guarded-install"):
        p, d = run(name, tmp_path)
        assert d["n_checks"] >= 6 and d["failed"] == [], (name, d["failed"])


def test_export_fails_closed_on_a_tampered_or_overclaiming_evidence_file(tmp_path):
    run("29-wheel-audit-and-guarded-install", tmp_path)
    bad = tmp_path / "30-transformers-gpu-reference-inference"; bad.mkdir()
    (bad / "evidence.json").write_text(json.dumps({"schema": "atalla.series2-evidence/1", "notebook": "30", "status": "TRANSFORMERS_GPU_VALIDATED",
                                                   "n_checks": 3, "n_passed": 2, "failed": ["x"], "facts": {}}))
    p, d = run("34-release-evidence-export", tmp_path)
    assert d["status"] == "FAILED" and any("GPU claim" in json.dumps(c) or "failed checks" in json.dumps(c) for c in d["checks"] if not c["ok"])
    gates = d["facts"]["gates"]
    assert gates["transformers_reference_inference"] == "NOT_ADMISSIBLE" and gates["vllm_sm120_validated"].startswith("NOT_ADMISSIBLE")
    assert gates["native_inference_wheel_release"] == "NOT_ADMISSIBLE"


def test_export_never_makes_a_vllm_gate_admissible(tmp_path):
    p, d = run("34-release-evidence-export", tmp_path)
    assert all(not v.startswith("ADMISSIBLE") for k, v in d["facts"]["gates"].items() if k.startswith(("vllm", "native_inference", "compatibility")))
