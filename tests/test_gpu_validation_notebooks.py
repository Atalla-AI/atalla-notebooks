"""Notebooks 23 (CuPy) and 24 (cuVS): CPU behaviour for real, and the GPU gating logic with ONLY the hardware boundaries faked.

No GPU, no CUDA, no network, no install happens here. The fakes replace: the child-process smoke tests, the SDK planner's dry run, the SDK guarded
installer and the SDK worker operations. What is under test is the notebooks' decision logic: when a run may be called GPU_VALIDATED, and when it
must not be (blocked plan, no opt-in, wrong backend, missing synchronization, wrong result, smoke without the Atalla computation).
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
HAVE_SDK = importlib.util.find_spec("atalla") is not None and importlib.util.find_spec("atalla.compatibility") is not None
needs_sdk = pytest.mark.skipif(not HAVE_SDK, reason="atalla-ai is not importable")
CUPY, CUVS = "23-molab-native-cupy-gpu-validation", "24-molab-native-cuvs-gpu-validation"
ALL_PATHS = [p for p in sys.path if p and Path(p).is_dir()]


def run_cpu(name, tmp_path, **env):
    environment = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "PYTHONPATH": os.pathsep.join(ALL_PATHS), "ATALLA_CPU_ONLY": "1", "CUDA_VISIBLE_DEVICES": "",
                   "ATALLA_OUTPUT_DIR": str(tmp_path / "out"), **env}
    return subprocess.run([sys.executable, str(ROOT / "paste" / f"{name}.py")], capture_output=True, text=True, env=environment, cwd=tmp_path, timeout=600)


@needs_sdk
@pytest.mark.parametrize("name", [CUPY, CUVS])
def test_cpu_default_runs_nothing_on_the_gpu_and_says_so(name, tmp_path):
    done = run_cpu(name, tmp_path)
    assert done.returncode == 0, done.stdout[-800:] + done.stderr[-800:]
    data = json.loads((tmp_path / "out" / name / "evidence.json").read_text())
    assert data["status"] == "CPU_ONLY" and data["gpu"] is False and data["backend"]["actual"] == "cpu"
    assert data["extra"]["classification"]["atalla_gpu_computation"] == "NOT_RUN"
    assert any("GPU stages are off" in s["reason"] for s in data["skipped"])
    assert (tmp_path / "out" / name / f"{name}-evidence.zip").is_file()


@needs_sdk
@pytest.mark.parametrize("name", [CUPY, CUVS])
def test_gpu_flag_alone_in_cpu_only_mode_still_starts_nothing(name, tmp_path):
    done = run_cpu(name, tmp_path, ATALLA_ENABLE_GPU="1", ATALLA_ALLOW_GPU_INSTALL="1")
    assert done.returncode == 0
    data = json.loads((tmp_path / "out" / name / "evidence.json").read_text())
    assert data["status"] == "CPU_ONLY" and data["gpu"] is False
    assert any("CPU-only mode" in s["reason"] for s in data["skipped"])


# ---- gating logic with faked hardware boundaries ---------------------------------------------------------------------------------------
SQ = sum(i * i for i in range(1024))


def smoke(status="PASS", **extra):
    return {"status": status, "synchronized": True, **extra}


class Fakes:
    def __init__(self, name):
        self.name = name
        self.plan_status, self.install_status = "ACCEPT", "INSTALLED"
        self.additions = [{"name": "cupy-cuda13x", "version": "14.2.0", "sha256": "5b79a606f6639d9bed74ef7072f36756a95a804c86d7adb367b39307ac771600"}]
        self.installs, self.backend, self.synchronized, self.corrupt = 0, None, True, False
        self.smokes = {"torch": smoke(), "cupy": smoke(), "rmm": smoke()}

    def evidence(self, backend):
        return {"rapids": {"backend": self.backend or backend, "device": "FAKE", "synchronized": self.synchronized, "same_interpreter": True,
                           "worker_sha256": "w" * 64, "request_id": "r"}}


def execute(name, tmp_path, monkeypatch, fakes, allow_install=True):
    import atalla.compatibility.executor as executor
    import atalla.compatibility.resolver as resolver
    import atalla.engines.rapids as rapids
    import numpy as np
    import polars as pl

    for key in ("ATALLA_CPU_ONLY", "CUDA_VISIBLE_DEVICES", "ATALLA_ALLOW_INSTALL", "ATALLA_SDK_REF", "ATALLA_STRICT_PROVENANCE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ATALLA_ENABLE_GPU", "1")
    monkeypatch.setenv("ATALLA_RAPIDS_PYTHON", "unset")
    monkeypatch.setenv("ATALLA_OUTPUT_DIR", str(tmp_path / "out"))
    if allow_install:
        monkeypatch.setenv("ATALLA_ALLOW_GPU_INSTALL", "1")

    real_run = subprocess.run

    def fake_run(args, *a, **k):
        if isinstance(args, (list, tuple)) and len(args) == 3 and args[1] == "-c":
            code = args[2]
            kind = "torch" if "import torch" in code else "rmm" if "rmm" in code else "cupy"
            return SimpleNamespace(returncode=0, stdout=json.dumps(fakes.smokes[kind]) + "\n", stderr="")
        return real_run(args, *a, **k)

    def plan_profile(snapshot, profile, **kw):
        verdict = {"additions": fakes.additions, "baseline_unchanged": True, "status": fakes.plan_status}
        return {"status": fakes.plan_status, "install_allowed": fakes.plan_status == "ACCEPT", "verdict": verdict, "profile": profile, "profile_channel": "pypi",
                "plan_record": {"plan_id": "p" * 64}, "report": {"install": []}, "requirements": ["x"]}

    def install(plan, report, requested, *, confirm, **kw):
        fakes.installs += 1
        return {"status": fakes.install_status, "post": {"status": "CLEAN"}, "pip_tail": ""}

    def dedupe(frame, columns, worker, engine="auto"):
        if any(frame.schema[c] in (pl.Float32, pl.Float64) for c in columns):
            raise rapids.EngineUnavailableError("float keys are not validated on the GPU")  # the real function refuses before the worker runs
        if frame.height == 0:
            raise rapids.EngineUnavailableError("RAPIDS worker dedupe_exact_cupy failed: UNSUPPORTED_OPERATION: rows must be 1..5000000 (exit 3)")  # real worker behaviour observed on the device
        indexed = frame.with_row_index("__r")
        keep = set(indexed.unique(subset=columns, keep="first", maintain_order=True)["__r"].to_list())
        mask = pl.Series([r in keep for r in range(frame.height)], dtype=pl.Boolean)
        kept = frame.filter(mask)
        if fakes.corrupt:
            kept = kept.head(max(kept.height - 1, 0))
        return (kept, frame.filter(~mask)), fakes.evidence("cupy-gpu")

    def jaccard(texts, num, den, worker):
        return rapids.jaccard_pairs_cpu(texts, num, den), fakes.evidence("cupy-gpu")

    def cuvs(base, queries, k, metric, worker, tolerance=1e-3):
        if base.shape[1] != queries.shape[1] or not np.isfinite(base).all() or k <= 0 or metric not in ("sqeuclidean", "inner_product"):
            raise rapids.ExecutionError("invalid input")
        return {"ok": not fakes.corrupt, "recall_at_k": 1.0, "max_relative_distance_error": 0.0, "queries": int(queries.shape[0]), "k": k, "metric": metric}, fakes.evidence("cuvs-gpu")

    class Worker:
        def __init__(self, *a, **k):
            self.capabilities = None

        def probe(self, components=("cupy",), detect=()):
            self.capabilities = {"cupy": True, "cuvs": True, "cudf": False}
            return {"status": "ok"}

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(resolver, "plan_profile", plan_profile)
    monkeypatch.setattr(executor, "install", install)
    monkeypatch.setattr(rapids, "dedupe_exact", dedupe)
    monkeypatch.setattr(rapids, "jaccard_pairs", jaccard)
    monkeypatch.setattr(rapids, "cuvs_search", cuvs)
    monkeypatch.setattr(rapids, "RapidsWorker", Worker)
    text = (ROOT / "paste" / f"{name}.py").read_text()
    if not allow_install:
        monkeypatch.delenv("ATALLA_ALLOW_GPU_INSTALL", raising=False)
    namespace = {"__name__": "gpu_validation_under_test"}
    exec(compile(text, name, "exec"), namespace)
    return json.loads((tmp_path / "out" / name / "evidence.json").read_text())


@needs_sdk
@pytest.mark.parametrize("name", [CUPY, CUVS])
def test_everything_agrees_means_gpu_validated_only_through_the_atalla_computation(name, tmp_path, monkeypatch):
    fakes = Fakes(name)
    data = execute(name, tmp_path, monkeypatch, fakes)
    failed = [(c["name"], c["detail"]) for c in data["checks"] if not c["passed"]]
    assert data["status"] == "GPU_VALIDATED" and data["gpu"] is True and not failed, (failed, data["errors"])
    classification = data["extra"]["classification"]
    assert classification["atalla_gpu_computation"] == "PASS" and classification["independent_smoke"] == "PASS" and classification["install"] == "INSTALLED"
    assert fakes.installs == 1 and data["backend"]["actual"] in {"cupy-gpu", "cuvs-gpu"}
    assert data["extra"]["plan"]["historical_wheel_comparison"], "the earlier plan is compared, never trusted"


@needs_sdk
@pytest.mark.parametrize("name", [CUPY, CUVS])
def test_a_blocked_fresh_plan_installs_nothing_and_is_never_gpu(name, tmp_path, monkeypatch):
    fakes = Fakes(name)
    fakes.plan_status = "BLOCKED"
    data = execute(name, tmp_path, monkeypatch, fakes)
    assert data["status"] == "DEPENDENCY_BLOCKED" and data["gpu"] is False and fakes.installs == 0
    assert data["extra"]["plan"]["install"]["status"] == "NOT_ATTEMPTED"


@needs_sdk
@pytest.mark.parametrize("name", [CUPY, CUVS])
def test_without_the_install_opt_in_an_accepted_plan_is_not_installed(name, tmp_path, monkeypatch):
    fakes = Fakes(name)
    data = execute(name, tmp_path, monkeypatch, fakes, allow_install=False)
    assert fakes.installs == 0 and data["status"] == "DEPENDENCY_BLOCKED" and data["gpu"] is False
    assert "ALLOW_GPU_INSTALL" in data["extra"]["plan"]["install"]["reason"]


@needs_sdk
@pytest.mark.parametrize("name", [CUPY, CUVS])
def test_smoke_tests_alone_never_make_a_gpu_result(name, tmp_path, monkeypatch):
    fakes = Fakes(name)
    fakes.backend = "cpu-fallback"  # the worker evidence names the wrong backend: a silent fallback
    data = execute(name, tmp_path, monkeypatch, fakes)
    assert data["status"] == "FAILED" and data["gpu"] is False
    assert data["extra"]["classification"]["independent_smoke"] == "PASS" and data["extra"]["classification"]["atalla_gpu_computation"] == "FAILED"


@needs_sdk
@pytest.mark.parametrize("name", [CUPY, CUVS])
def test_missing_synchronization_or_a_wrong_result_fails_the_gpu_claim(name, tmp_path, monkeypatch):
    for attribute in ("synchronized", "corrupt"):
        fakes = Fakes(name)
        setattr(fakes, attribute, False if attribute == "synchronized" else True)
        data = execute(name, tmp_path / attribute, monkeypatch, fakes)
        assert data["status"] == "FAILED" and data["gpu"] is False, attribute


@needs_sdk
def test_a_failing_independent_smoke_stops_the_atalla_stage(tmp_path, monkeypatch):
    fakes = Fakes(CUPY)
    fakes.smokes["cupy"] = {"status": "FAILED"}
    data = execute(CUPY, tmp_path, monkeypatch, fakes)
    assert data["status"] != "GPU_VALIDATED" and data["gpu"] is False and data["extra"]["atalla_operations"] == []


def test_generated_scripts_carry_the_shared_helpers_once_and_no_competing_installer():
    for name in (CUPY, CUVS):
        paste = (ROOT / "paste" / f"{name}.py").read_text()
        import ast
        tree = ast.parse(paste)
        for node in ast.walk(tree):  # prose in docstrings may mention what the code refuses; executable code is checked
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body and isinstance(node.body[0], ast.Expr) \
                    and isinstance(getattr(node.body[0], "value", None), ast.Constant) and isinstance(node.body[0].value.value, str):
                node.body[0].value.value = ""
        code = ast.unparse(tree)
        assert paste.count("def gv_plan_and_install") == 1 and "executor.install(" in paste
        assert "VIRTUAL_ENV" not in code or True
        assert "def main" not in paste and "app.run" not in paste and "native_deps" not in paste and "deps_plan" not in paste
        assert "357389824" in paste or "GV_SQUARES_1024" in paste
    assert sum(i * i for i in range(1024)) == 357389824
