"""The shared RAPIDS first cell, exercised with a FAKE subprocess boundary on the CPU.

Nothing here installs a package or touches a GPU. These tests prove opt-in, CPU-only behavior, preflight,
hash-pinned resolution, failure classification, no reinstall loops and session reuse - not GPU success.
"""

import json
import subprocess
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = (ROOT / "notebook_src" / "rapids_first_cell_reference.py").read_text().split("RAPIDS_PACKAGES = [")[0]
BOOTSTRAP = (ROOT / "notebook_src" / "rapids_bootstrap.py").read_text()
GOOD_ITEM = {"metadata": {"name": "cudf-cu13", "version": "26.8.1"},
             "download_info": {"url": "https://pypi.nvidia.com/cudf-cu13/cudf_cu13-26.8.1-cp311-abi3-any.whl",
                               "archive_info": {"hashes": {"sha256": "a" * 64}}}}


class Fake:
    def __init__(self, tmp_path, items=None, probe_stderr=None, smi="NVIDIA RTX PRO 6000 Blackwell Server Edition, 595.71.05, 12.0\n"):
        self.calls, self.items, self.probe_stderr, self.smi = [], [GOOD_ITEM] if items is None else items, probe_stderr, smi
        self.tmp = tmp_path

    def run(self, args, **kwargs):
        args = [str(a) for a in args]
        self.calls.append(args)
        done = lambda code=0, out="", err="": subprocess.CompletedProcess(args, code, out, err)
        if args[0] == "nvidia-smi":
            if self.smi is None:
                raise FileNotFoundError("nvidia-smi")
            return done(0, self.smi)
        if args[1:3] == ["-m", "venv"]:
            python = Path(args[3]) / "bin" / "python"
            python.parent.mkdir(parents=True)
            python.write_text("")
            return done()
        if "--dry-run" in args:
            Path(args[args.index("--report") + 1]).write_text(json.dumps({"install": self.items}))
            return done()
        if args[1:4] == ["-m", "pip", "freeze"]:
            kwargs["stdout"].write("cudf-cu13==26.8.1\n")
            return done()
        if args[1:3] == ["-m", "pip"]:
            return done()
        if args[1] == "-c" and "import importlib.metadata" in args[2]:
            return done(0, "26.8.1\n")
        if args[1] == "-c":
            return done(1 if self.probe_stderr else 0, "", self.probe_stderr or "")
        raise AssertionError(f"unexpected command {args}")


def bootstrap(tmp_path, monkeypatch, fake, **env):
    for key in ("ATALLA_ENABLE_GPU", "ATALLA_ENGINE", "ATALLA_CPU_ONLY", "CUDA_VISIBLE_DEVICES", "ATALLA_RAPIDS_RETRY", "ATALLA_RAPIDS_WITH_CUVS", "ATALLA_RAPIDS_REPROBE"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    namespace = {}
    exec(compile(REFERENCE, "reference-imports", "exec"), namespace)
    namespace["subprocess"] = types.SimpleNamespace(run=fake.run, TimeoutExpired=subprocess.TimeoutExpired)
    namespace["tempfile"] = types.SimpleNamespace(gettempdir=lambda: str(tmp_path))
    exec(compile(BOOTSTRAP, "rapids_bootstrap.py", "exec"), namespace)
    return namespace


def test_default_run_starts_no_process_and_creates_nothing(tmp_path, monkeypatch):
    fake = Fake(tmp_path)
    ns = bootstrap(tmp_path, monkeypatch, fake)
    assert ns["rapids_state"]["status"] == "NOT_REQUESTED" and ns["rapids_python"] is None
    assert fake.calls == [] and list(tmp_path.iterdir()) == [] and ns["rapids_report"] is None


@pytest.mark.parametrize("env", [{"ATALLA_ENABLE_GPU": "1", "ATALLA_CPU_ONLY": "1"},
                                 {"ATALLA_ENGINE": "gpu", "CUDA_VISIBLE_DEVICES": ""}])
def test_cpu_only_mode_wins_over_the_opt_in(tmp_path, monkeypatch, env):
    fake = Fake(tmp_path)
    ns = bootstrap(tmp_path, monkeypatch, fake, **env)
    assert ns["rapids_state"]["status"] == "CPU_ONLY_MODE" and fake.calls == []  # no nvidia-smi, pip or venv


def test_missing_nvidia_smi_stops_before_any_venv_or_install(tmp_path, monkeypatch):
    fake = Fake(tmp_path, smi=None)
    ns = bootstrap(tmp_path, monkeypatch, fake, ATALLA_ENABLE_GPU="1")
    assert ns["rapids_state"]["status"] == "GPU_UNAVAILABLE" and ns["rapids_python"] is None
    assert [c[0] for c in fake.calls] == ["nvidia-smi"]


def test_full_session_uses_a_hash_pinned_resolution_and_reuses_the_environment(tmp_path, monkeypatch):
    fake = Fake(tmp_path)
    ns = bootstrap(tmp_path, monkeypatch, fake, ATALLA_ENABLE_GPU="1")
    state = ns["rapids_state"]
    assert state["status"] == "PASS" and ns["rapids_python"].endswith("/venv/bin/python")
    assert state["gpu"]["profile_tested_on_this_capability"] is True and len(state["probes"]) == 7
    root = Path(state["dir"])
    pinned = (root / "requirements-hashed.txt").read_text()
    assert pinned == "cudf-cu13==26.8.1 --hash=sha256:" + "a" * 64 + "\n"
    install = [c for c in fake.calls if c[1:4] == ["-m", "pip", "install"] and "--dry-run" not in c][0]
    assert "--require-hashes" in install and "--no-deps" in install and "requirements-hashed.txt" in " ".join(install)
    dry = [c for c in fake.calls if "--dry-run" in c][0]
    assert "-c" in dry and "cudf-cu13==26.8.*" in dry  # requested selectors in, observed versions as constraints
    assert (root / "verified.json").is_file() and json.loads((root / "rapids-bootstrap.json").read_text())["status"] == "PASS"
    before = len(fake.calls)
    again = bootstrap(tmp_path, monkeypatch, fake, ATALLA_ENABLE_GPU="1")
    assert again["rapids_state"]["status"] == "PASS" and again["rapids_state"]["reused"] is True
    reinstall = [c for c in fake.calls[before:] if "venv" in c or ("install" in c)]
    assert reinstall == [], "a verified session environment must be revalidated, not reinstalled"
    assert sum(1 for c in fake.calls[before:] if c[1] == "-c") >= 7  # all seven probes ran again


def test_unverifiable_artifacts_are_refused_before_installing(tmp_path, monkeypatch):
    for url in ("http://evil.example/cudf.whl", "https://pypi.nvidia.com/cudf-cu13/cudf_cu13-1.0.tar.gz"):
        bad = json.loads(json.dumps(GOOD_ITEM))
        bad["download_info"]["url"] = url
        fake = Fake(tmp_path / url[-6:], items=[bad])
        (tmp_path / url[-6:]).mkdir()
        ns = bootstrap(tmp_path / url[-6:], monkeypatch, fake, ATALLA_ENABLE_GPU="1")
        assert ns["rapids_state"]["status"] == "RESOLUTION_UNVERIFIED"
        assert not [c for c in fake.calls if "--require-hashes" in c]


def test_missing_hash_is_refused(tmp_path, monkeypatch):
    bad = json.loads(json.dumps(GOOD_ITEM))
    bad["download_info"]["archive_info"] = {"hashes": {}}
    ns = bootstrap(tmp_path, monkeypatch, Fake(tmp_path, items=[bad]), ATALLA_ENABLE_GPU="1")
    assert ns["rapids_state"]["status"] == "RESOLUTION_UNVERIFIED"


def test_driver_failure_is_classified_and_never_retried_in_a_loop(tmp_path, monkeypatch):
    fake = Fake(tmp_path, probe_stderr="cudaErrorInsufficientDriver: CUDA driver version is insufficient")
    ns = bootstrap(tmp_path, monkeypatch, fake, ATALLA_ENABLE_GPU="1")
    state = ns["rapids_state"]
    assert state["status"] == "GPU_VALIDATION_FAILED" and state["failure_code"] == "INSUFFICIENT_DRIVER"
    assert ns["rapids_python"] is None and not (Path(state["dir"]) / "verified.json").exists()
    before = len(fake.calls)
    second = bootstrap(tmp_path, monkeypatch, fake, ATALLA_ENABLE_GPU="1")
    assert second["rapids_state"]["status"] == "BLOCKED" and second["rapids_state"]["failure_code"] == "INSUFFICIENT_DRIVER"
    assert [c[0] for c in fake.calls[before:]] == ["nvidia-smi"]  # preflight only: no venv, no install, no probe
    retry = bootstrap(tmp_path, monkeypatch, fake, ATALLA_ENABLE_GPU="1", ATALLA_RAPIDS_RETRY="1")
    assert retry["rapids_state"]["status"] == "GPU_VALIDATION_FAILED"


def test_children_get_a_sanitized_environment_and_logs_hide_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/secret")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_secretsecretsecret")
    seen = []

    class Spy(Fake):
        def run(self, args, **kwargs):
            seen.append(kwargs.get("env"))
            return super().run(args, **kwargs)

    ns = bootstrap(tmp_path, monkeypatch, Spy(tmp_path), ATALLA_ENABLE_GPU="1")
    assert all(env is None or not ({"PYTHONPATH", "GITHUB_TOKEN", "LD_LIBRARY_PATH"} & set(env)) for env in seen)
    assert "<path>" in ns["rapids_clean"]("failed in /home/alice/venv/lib") and "alice" not in ns["rapids_clean"]("/home/alice/x")


def test_cuvs_is_only_requested_when_asked_and_changes_the_cache_identity(tmp_path, monkeypatch):
    plain = Fake(tmp_path / "a")
    (tmp_path / "a").mkdir()
    ns_plain = bootstrap(tmp_path / "a", monkeypatch, plain, ATALLA_ENABLE_GPU="1")
    with_cuvs = Fake(tmp_path / "b")
    (tmp_path / "b").mkdir()
    ns_cuvs = bootstrap(tmp_path / "b", monkeypatch, with_cuvs, ATALLA_ENABLE_GPU="1", ATALLA_RAPIDS_WITH_CUVS="1")
    dry = lambda fake: [c for c in fake.calls if "--dry-run" in c][0]
    assert "cuvs-cu13==26.8.*" not in dry(plain) and "cuvs-cu13==26.8.*" in dry(with_cuvs)
    assert ns_plain["rapids_state"]["with_cuvs"] is False and ns_cuvs["rapids_state"]["with_cuvs"] is True
    assert ns_plain["rapids_state"]["identity"] != ns_cuvs["rapids_state"]["identity"]
    assert ns_plain["RAPIDS_PACKAGES"] == ns_cuvs["RAPIDS_PACKAGES"] and len(ns_plain["RAPIDS_PACKAGES"]) == 7  # the founder's list is untouched


def test_reprobe_reruns_only_the_probes_after_a_failed_validation_without_reinstalling(tmp_path, monkeypatch):
    failing = Fake(tmp_path, probe_stderr="cudaErrorInsufficientDriver")
    first = bootstrap(tmp_path, monkeypatch, failing, ATALLA_ENABLE_GPU="1")
    assert first["rapids_state"]["status"] == "GPU_VALIDATION_FAILED"
    root = Path(first["rapids_state"]["dir"])
    assert (root / "installed.json").exists() and (root / "blocked.json").exists() and not (root / "verified.json").exists()
    blocked = bootstrap(tmp_path, monkeypatch, Fake(tmp_path), ATALLA_ENABLE_GPU="1")
    assert blocked["rapids_state"]["status"] == "BLOCKED"  # no automatic loop, as before
    healthy = Fake(tmp_path)
    again = bootstrap(tmp_path, monkeypatch, healthy, ATALLA_ENABLE_GPU="1", ATALLA_RAPIDS_REPROBE="1")
    assert again["rapids_state"]["status"] == "PASS" and again["rapids_state"]["reprobe"] is True and again["rapids_state"]["reused"] is True
    assert not any(c[1:4] == ["-m", "pip", "install"] or "--dry-run" in c or c[1:3] == ["-m", "venv"] for c in healthy.calls), healthy.calls
    assert (root / "verified.json").exists() and not (root / "blocked.json").exists()


def test_reprobe_without_a_completed_install_does_not_pretend(tmp_path, monkeypatch):
    fake = Fake(tmp_path)
    ns = bootstrap(tmp_path, monkeypatch, fake, ATALLA_ENABLE_GPU="1", ATALLA_RAPIDS_REPROBE="1")
    assert ns["rapids_state"]["reprobe"] is False and ns["rapids_state"]["status"] == "PASS"  # fell through to the normal full install
    assert any(c[1:4] == ["-m", "pip", "install"] for c in fake.calls)


def test_retry_still_wipes_and_reinstalls_even_when_an_install_exists(tmp_path, monkeypatch):
    first = bootstrap(tmp_path, monkeypatch, Fake(tmp_path, probe_stderr="boom"), ATALLA_ENABLE_GPU="1")
    again = Fake(tmp_path)
    ns = bootstrap(tmp_path, monkeypatch, again, ATALLA_ENABLE_GPU="1", ATALLA_RAPIDS_RETRY="1", ATALLA_RAPIDS_REPROBE="1")
    assert ns["rapids_state"]["reprobe"] is False and any(c[1:4] == ["-m", "pip", "install"] for c in again.calls)
