"""The dependency step of notebooks 10-13, 16 and 18, executed with only hardware/pip boundaries faked: fresh canonical plan, guarded install only on ACCEPT + opt-in."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HAVE_SDK = importlib.util.find_spec("atalla") is not None and importlib.util.find_spec("atalla.compatibility") is not None
pytestmark = pytest.mark.skipif(not HAVE_SDK, reason="atalla-ai is not importable")
spec = importlib.util.spec_from_file_location("build_marimo_notebooks", ROOT / "scripts" / "build_marimo_notebooks.py")
generator = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = generator
spec.loader.exec_module(generator)

ADD = [{"name": "cupy-cuda13x", "version": "14.2.0", "sha256": "a" * 64}]


def run_step(monkeypatch, tmp_path, tiers=("cupy",), plan_status="ACCEPT", additions=ADD, enable=True, allow=False, cpu_only=False, install_status="INSTALLED", probe_code=0, smi=True):
    import atalla.compatibility.executor as executor
    import atalla.compatibility.resolver as resolver

    for key in ("ATALLA_ENABLE_GPU", "ATALLA_ALLOW_GPU_INSTALL", "ATALLA_CPU_ONLY", "CUDA_VISIBLE_DEVICES", "ATALLA_ENGINE"):
        monkeypatch.delenv(key, raising=False)
    if enable:
        monkeypatch.setenv("ATALLA_ENABLE_GPU", "1")
    if allow:
        monkeypatch.setenv("ATALLA_ALLOW_GPU_INSTALL", "1")
    if cpu_only:
        monkeypatch.setenv("ATALLA_CPU_ONLY", "1")
    installs, plans, ran = [], [], []
    monkeypatch.setattr(resolver, "plan_profile", lambda snap, profile, **kw: plans.append(profile) or {
        "status": plan_status, "install_allowed": plan_status == "ACCEPT", "verdict": {"additions": additions, "baseline_unchanged": True}, "explanation": ["numba<0.62 conflicts"],
        "plan_record": {"plan_id": "p" * 64}, "report": {}, "requirements": ["x"]})
    monkeypatch.setattr(executor, "install", lambda *a, **k: installs.append(1) or {"status": install_status, "post": {"status": "CLEAN"}, "problems": ["boom"]})
    source = generator.full_prelude("10-deduplication-and-privacy") + "\n\n" + (ROOT / "notebook_src" / "native_deps_canonical.py").read_text().replace("@@DEPS_TIERS@@", repr(tiers))
    namespace = {"__name__": "deps_under_test"}
    prelude_end = source.index("RAPIDS_PROFILE = ")
    exec(compile(source[:prelude_end], "prelude", "exec"), namespace)

    def fake_run(args, timeout=120, env=None, cwd=None):
        ran.append(list(map(str, args)))
        if args[0] == "nvidia-smi":
            return {"code": 0 if smi else 9, "stdout": "FAKE GPU, 595.71, 12.0\n" if smi else "", "stderr": "" if smi else "no device"}
        return {"code": probe_code, "stdout": "", "stderr": "probe failed" if probe_code else ""}

    namespace["run_command"] = fake_run
    exec(compile(source[prelude_end:], "native_deps_canonical", "exec"), namespace)
    return namespace, installs, plans, ran


def test_default_run_touches_nothing(monkeypatch, tmp_path):
    ns, installs, plans, ran = run_step(monkeypatch, tmp_path, enable=False)
    assert ns["rapids_state"]["status"] == "NOT_REQUESTED" and ns["rapids_python"] is None and not installs and not plans and not ran


def test_cpu_only_mode_wins_over_the_opt_in(monkeypatch, tmp_path):
    ns, installs, plans, ran = run_step(monkeypatch, tmp_path, cpu_only=True, allow=True)
    assert ns["rapids_state"]["status"] == "CPU_ONLY_MODE" and not installs and not plans and not ran


def test_no_gpu_stops_before_planning(monkeypatch, tmp_path):
    ns, installs, plans, ran = run_step(monkeypatch, tmp_path, smi=False)
    assert ns["rapids_state"]["status"] == "GPU_UNAVAILABLE" and not installs and not plans


def test_an_accepted_plan_without_the_install_opt_in_is_reported_not_installed(monkeypatch, tmp_path):
    ns, installs, plans, ran = run_step(monkeypatch, tmp_path)
    state = ns["rapids_state"]
    assert state["status"] == "DEPENDENCY_BLOCKED" and state["failure_code"] == "INSTALL_NOT_ALLOWED" and not installs and plans == ["molab-native-cupy"]
    assert ns["rapids_python"] is None and "ATALLA_ALLOW_GPU_INSTALL" in state["reason"]


def test_opt_in_installs_through_the_sdk_installer_then_probes_in_fresh_processes(monkeypatch, tmp_path):
    ns, installs, plans, ran = run_step(monkeypatch, tmp_path, allow=True)
    assert len(installs) == 1 and ns["rapids_state"]["status"] == "PASS" and ns["rapids_python"] == "current"
    assert [c for c in ran if c[0] == sys.executable and c[1] == "-c"], "each tier is probed in a fresh child process"
    assert not [c for c in ran if "pip" in " ".join(c)], "the notebook itself never runs pip: the SDK installer does"


def test_a_combined_cuvs_request_uses_the_cuvs_profile(monkeypatch, tmp_path):
    ns, installs, plans, ran = run_step(monkeypatch, tmp_path, tiers=("cupy", "cuvs"), allow=True)
    assert plans == ["molab-native-cuvs"] and set(ns["rapids_state"]["probes"]) == {"cupy", "cuvs"}


def test_a_blocked_plan_installs_nothing_and_says_why(monkeypatch, tmp_path):
    ns, installs, plans, ran = run_step(monkeypatch, tmp_path, plan_status="BLOCKED", allow=True)
    assert ns["rapids_state"]["status"] == "DEPENDENCY_BLOCKED" and not installs and "numba<0.62" in ns["rapids_state"]["reason"]


def test_a_dirty_or_failed_install_is_not_a_pass(monkeypatch, tmp_path):
    for status in ("DIRTY", "FAILED_CLEAN", "REFUSED"):
        ns, installs, plans, ran = run_step(monkeypatch, tmp_path, allow=True, install_status=status)
        assert ns["rapids_state"]["status"] == "INSTALL_FAILED" and ns["rapids_python"] is None, status


def test_already_installed_is_reused_and_only_probed(monkeypatch, tmp_path):
    ns, installs, plans, ran = run_step(monkeypatch, tmp_path, additions=[], allow=False)
    assert not installs and ns["rapids_state"]["reused"] is True and ns["rapids_state"]["status"] == "PASS"


def test_a_failing_probe_is_a_validation_failure(monkeypatch, tmp_path):
    ns, installs, plans, ran = run_step(monkeypatch, tmp_path, allow=True, probe_code=1)
    assert ns["rapids_state"]["status"] == "GPU_VALIDATION_FAILED" and ns["rapids_python"] is None


def test_no_cudf_class_package_is_ever_planned_here():
    text = (ROOT / "notebook_src" / "native_deps_canonical.py").read_text()
    assert "cudf" not in text.split("DEPS_PROBES")[0].lower().replace("# ", "")[200:]
