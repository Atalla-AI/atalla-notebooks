"""The molab-native dependency cell (notebook_src/native_deps.py), exercised with a FAKE subprocess and a FAKE installed-package set.

Nothing here installs a package, starts pip or touches a GPU. These tests prove opt-in, CPU-only behavior, reuse of preinstalled packages,
the verification of a resolver plan against what stays installed (including pins that arrive through extras), blocking without installing,
hash-pinned in-place installation and failure classification - not GPU success.
"""

import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CELL = (ROOT / "notebook_src" / "native_deps.py").read_text()
REFERENCE = (ROOT / "notebook_src" / "rapids_first_cell_reference.py").read_text().split("RAPIDS_PACKAGES = [")[0]

PREINSTALLED = {
    "numpy": ("2.4.6", []), "polars": ("2.0.0", []), "pyarrow": ("26.0.0", []), "pandas": ("3.0.6", []), "numba": ("0.68.0", ["llvmlite>=0.50,<0.51"]),
    "llvmlite": ("0.50.0", []), "torch": ("2.11.0", ["cuda-toolkit[cudart,nvjitlink]==13.0.2; platform_system == 'Linux'"]),
    "cuda-toolkit": ("13.0.2", ["nvidia-nvjitlink==13.0.88.*; extra == 'nvjitlink'", "nvidia-cuda-runtime==13.0.96.*; extra == 'cudart'"]),
    "nvidia-nvjitlink": ("13.0.88", []), "nvidia-cuda-runtime": ("13.0.96", []),
}
CUPY_ITEM = {"metadata": {"name": "cupy-cuda13x", "version": "14.2.0", "requires_dist": ["numpy>=2.0"]},
             "download_info": {"url": "https://files.pythonhosted.org/packages/x/cupy_cuda13x-14.2.0-cp313-cp313-manylinux_2_27_x86_64.whl",
                               "archive_info": {"hashes": {"sha256": "b" * 64}}}}
UPGRADES_JITLINK = {"metadata": {"name": "nvidia-nvjitlink", "version": "13.5.79"},
                    "download_info": {"url": "https://files.pythonhosted.org/packages/x/nvjit-13.5.79-py3-none-manylinux.whl",
                                      "archive_info": {"hashes": {"sha256": "c" * 64}}}}


class Meta(dict):
    def get_all(self, key):
        return []


def fake_distribution(name, version, requires):
    dist = types.SimpleNamespace(version=version, requires=requires, metadata=Meta(Name=name))
    return dist


class Fake:
    def __init__(self, items=(), smi="NVIDIA RTX PRO 6000 Blackwell, 595.71.05, 12.0\n", dry_error=None, probe_error=None, check_after=None):
        self.calls, self.items, self.smi = [], list(items), smi
        self.dry_error, self.probe_error, self.check_after = dry_error, probe_error, check_after
        self.installed = dict(PREINSTALLED)
        self.installed_now = False

    def distributions(self, path=None):
        return [fake_distribution(n, v, r) for n, (v, r) in self.installed.items()]

    def run(self, args, **kwargs):
        args = [str(a) for a in args]
        self.calls.append(args)
        done = lambda code=0, out="", err="": subprocess.CompletedProcess(args, code, out, err)
        if args[0] == "nvidia-smi":
            if self.smi is None:
                raise FileNotFoundError("nvidia-smi")
            return done(0, self.smi)
        if args[1:3] == ["-m", "pip"]:
            sub = args[3]
            if sub == "check":
                return done(0, "No broken requirements found.\n") if not (self.installed_now and self.check_after) else done(1, self.check_after)
            if sub == "freeze":
                return done(0, "numpy==2.4.6\n")
            if "--dry-run" in args:
                if self.dry_error:
                    return done(1, "", self.dry_error)
                Path(args[args.index("--report") + 1]).write_text(json.dumps({"install": self.items}))
                return done()
            if sub == "install":
                self.installed_now = True
                for item in self.items:
                    self.installed[item["metadata"]["name"]] = (item["metadata"]["version"], item["metadata"].get("requires_dist", []))
                return done()
        if args[1] == "-c":
            return done(1, "", self.probe_error) if self.probe_error else done()
        raise AssertionError(f"unexpected command {args}")


def run_cell(monkeypatch, fake, tiers=("cupy",), **env):
    for key in ("ATALLA_ENABLE_GPU", "ATALLA_ENGINE", "ATALLA_CPU_ONLY", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    namespace = {}
    exec(compile(REFERENCE, "reference-imports", "exec"), namespace)
    namespace["subprocess"] = types.SimpleNamespace(run=fake.run, TimeoutExpired=subprocess.TimeoutExpired)
    namespace["importlib"] = types.SimpleNamespace(metadata=types.SimpleNamespace(distributions=fake.distributions), invalidate_caches=lambda: None)
    exec(compile(CELL.replace("@@DEPS_TIERS@@", repr(tuple(tiers))), "native_deps.py", "exec"), namespace)
    return namespace


def test_default_run_starts_no_process(monkeypatch):
    fake = Fake()
    ns = run_cell(monkeypatch, fake)
    assert ns["rapids_state"]["status"] == "NOT_REQUESTED" and ns["rapids_python"] is None and fake.calls == [] and ns["rapids_report"] is None


@pytest.mark.parametrize("env", [{"ATALLA_ENABLE_GPU": "1", "ATALLA_CPU_ONLY": "1"}, {"ATALLA_ENGINE": "gpu", "CUDA_VISIBLE_DEVICES": ""}])
def test_cpu_only_mode_wins_over_the_opt_in(monkeypatch, env):
    fake = Fake()
    ns = run_cell(monkeypatch, fake, **env)
    assert ns["rapids_state"]["status"] == "CPU_ONLY_MODE" and fake.calls == []


def test_no_gpu_stops_before_pip(monkeypatch):
    fake = Fake(smi=None)
    ns = run_cell(monkeypatch, fake, ATALLA_ENABLE_GPU="1")
    assert ns["rapids_state"]["status"] == "GPU_UNAVAILABLE" and [c[0] for c in fake.calls] == ["nvidia-smi"]


def test_install_is_in_place_hash_pinned_verified_and_changes_no_preinstalled_package(monkeypatch):
    fake = Fake(items=[CUPY_ITEM])
    ns = run_cell(monkeypatch, fake, ATALLA_ENABLE_GPU="1")
    state = ns["rapids_state"]
    assert state["status"] == "PASS" and ns["rapids_python"] == "current" and state["same_environment"] is True
    assert state["plan"]["added"] == ["cupy-cuda13x==14.2.0"] and state["plan"]["changed"] == []
    install = [c for c in fake.calls if c[3:4] == ["install"] and "--dry-run" not in c]
    assert len(install) == 1
    for flag in ("--no-deps", "--require-hashes", "--only-binary=:all:"):
        assert flag in install[0]
    assert not any(c[1:3] == ["-m", "venv"] or "--target" in c or "uv" in c[0] for c in fake.calls)
    assert (Path(state["dir"]) / "requirements-hashed.txt").read_text() == f"cupy-cuda13x==14.2.0 --hash=sha256:{'b' * 64}\n"
    assert json.loads(Path(ns["rapids_report"]).read_text())["schema"] == "atalla.rapids-bootstrap/2"
    assert state["baseline_pip_check"]["sha256"] == state["after_pip_check"]["sha256"]
    assert state["versions"]["torch"] == "2.11.0" and state["versions"]["nvidia-nvjitlink"] == "13.0.88"


def test_second_run_reuses_the_installed_package_and_only_probes(monkeypatch):
    fake = Fake(items=[CUPY_ITEM])
    run_cell(monkeypatch, fake, ATALLA_ENABLE_GPU="1")
    before = len(fake.calls)
    ns = run_cell(monkeypatch, fake, ATALLA_ENABLE_GPU="1")
    assert ns["rapids_state"]["status"] == "PASS" and ns["rapids_state"]["reused"] is True
    later = fake.calls[before:]
    assert not any("--dry-run" in c or c[3:4] == ["install"] for c in later) and any(c[1] == "-c" for c in later)


def test_a_plan_that_would_break_a_kept_package_through_an_extras_pin_is_blocked_and_nothing_is_installed(monkeypatch):
    # pip's own resolver accepts this plan; torch -> cuda-toolkit[nvjitlink]==13.0.2 -> nvidia-nvjitlink==13.0.88.* would be violated.
    fake = Fake(items=[CUPY_ITEM, UPGRADES_JITLINK], dry_error=None)
    ns = run_cell(monkeypatch, fake, ATALLA_ENABLE_GPU="1")
    state = ns["rapids_state"]
    assert state["rounds"][0]["violations"] and state["rounds"][0]["violations"][0]["via"] == ["cuda-toolkit[nvjitlink]"]
    assert state["status"] == "DEPENDENCY_BLOCKED" and ns["rapids_python"] is None
    assert not any(c[3:4] == ["install"] and "--dry-run" not in c for c in fake.calls), "a blocked plan must install nothing"
    assert any("-c" in c and "--dry-run" in c for c in fake.calls), "the second round gives the kept requirement to pip as a constraint"


def test_a_resolver_conflict_is_reported_with_its_message_and_installs_nothing(monkeypatch):
    fake = Fake(items=[CUPY_ITEM], dry_error="ERROR: ResolutionImpossible: numba 0.68 depends on llvmlite")
    ns = run_cell(monkeypatch, fake, ATALLA_ENABLE_GPU="1")
    assert ns["rapids_state"]["status"] == "DEPENDENCY_BLOCKED" and "ResolutionImpossible" in ns["rapids_state"]["reason"]
    assert ns["rapids_state"]["failure_code"] == "RESOLVER_FAILURE"
    assert not any(c[3:4] == ["install"] and "--dry-run" not in c for c in fake.calls)


def test_an_artifact_from_an_unlisted_host_or_without_a_hash_is_refused(monkeypatch):
    bad = json.loads(json.dumps(CUPY_ITEM))
    bad["download_info"]["url"] = "https://evil.example/cupy.whl"
    fake = Fake(items=[bad])
    ns = run_cell(monkeypatch, fake, ATALLA_ENABLE_GPU="1")
    assert ns["rapids_state"]["status"] == "RESOLUTION_UNVERIFIED" and not any(c[3:4] == ["install"] and "--dry-run" not in c for c in fake.calls)
    missing = json.loads(json.dumps(CUPY_ITEM))
    missing["download_info"]["archive_info"]["hashes"] = {}
    assert run_cell(monkeypatch, Fake(items=[missing]), ATALLA_ENABLE_GPU="1")["rapids_state"]["status"] == "RESOLUTION_UNVERIFIED"


def test_new_pip_check_problems_after_the_install_fail_the_cell(monkeypatch):
    fake = Fake(items=[CUPY_ITEM], check_after="torch 2.11.0 has requirement x, but you have x 1.\n")
    ns = run_cell(monkeypatch, fake, ATALLA_ENABLE_GPU="1")
    assert ns["rapids_state"]["status"] == "INSTALL_FAILED" and ns["rapids_state"]["failure_code"] == "ABI_CONFLICT" and ns["rapids_python"] is None


def test_a_failing_probe_is_a_validation_failure_with_a_classified_code(monkeypatch):
    fake = Fake(items=[CUPY_ITEM], probe_error="cudaErrorInsufficientDriver: CUDA driver version is insufficient")
    ns = run_cell(monkeypatch, fake, ATALLA_ENABLE_GPU="1")
    assert ns["rapids_state"]["status"] == "GPU_VALIDATION_FAILED" and ns["rapids_state"]["failure_code"] == "INSUFFICIENT_DRIVER"
    assert ns["rapids_python"] is None


def test_child_processes_never_get_import_or_library_path_edits(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/somewhere")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/lib")
    ns = run_cell(monkeypatch, Fake(), ATALLA_ENABLE_GPU="1")
    env = ns["deps_env"]()
    assert "PYTHONPATH" not in env and "LD_LIBRARY_PATH" not in env and env["PIP_DISABLE_PIP_VERSION_CHECK"] == "1"


def test_cudf_class_packages_are_not_installable_tiers(monkeypatch):
    ns = run_cell(monkeypatch, Fake())
    assert set(ns["DEPS_TIER_PACKAGES"]) == {"cupy", "cuvs"}
    assert not any("cudf" in r or "cuml" in r or "cugraph" in r for reqs in ns["DEPS_TIER_PACKAGES"].values() for r in reqs)
