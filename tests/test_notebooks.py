"""Notebook contract tests.

* 00-08: immutable historical copies, checked byte-for-byte against NOTEBOOK_MANIFEST.json.
* 09-15: marimo apps (imports cell, RAPIDS install cell, Atalla cell, evidence cell, gate cell), checked
  statically and (when atalla-ai is importable) by running every cell except the RAPIDS install cell and
  the marimo UI cells in fresh interpreters (tests/notebook_launcher.py). Nothing here executes a GPU
  operation or installs a package.
"""

import ast
import hashlib
import importlib.util
import json
import os
import py_compile
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted(ROOT.glob("[0-9][0-9]-*.py"))
LEGACY = [p for p in FILES if int(p.name[:2]) <= 8]
DASHBOARD = ROOT / "25-molab-gpu-dashboard.py"   # hand-written interactive marimo app with its own invariants
PLAIN = [p for p in FILES if 9 <= int(p.name[:2]) < 25]
MANIFEST = json.loads((ROOT / "NOTEBOOK_MANIFEST.json").read_text())
HAVE_SDK = importlib.util.find_spec("atalla") is not None
# CI sets ATALLA_REQUIRE_SDK=1: a missing SDK then makes the positive tests FAIL instead of skipping silently.
REQUIRE_SDK = os.environ.get("ATALLA_REQUIRE_SDK") == "1"
needs_sdk = pytest.mark.skipif(not HAVE_SDK and not REQUIRE_SDK,
                               reason="atalla-ai is not importable in this interpreter")
PINNED_SDK = json.loads((ROOT / "notebook_src" / "pins.json").read_text())["SDK_PIN"]
REAL_PATHS = os.pathsep.join(p for p in sys.path if p and Path(p).is_dir())  # what this interpreter can import


def test_sdk_is_present_when_the_positive_suite_is_required():
    assert HAVE_SDK or not REQUIRE_SDK, "ATALLA_REQUIRE_SDK=1 but atalla-ai is not importable"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_prelude(tmp_path, monkeypatch, **env):
    monkeypatch.setenv("ATALLA_OUTPUT_DIR", str(tmp_path / "out"))
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    source = (ROOT / "notebook_src" / "prelude.py").read_text().replace("@@SDK_PIN@@", "0" * 40)
    namespace = {"__name__": "prelude_under_test"}
    exec(compile(source, "prelude.py", "exec"), namespace)  # definitions only; nothing runs
    return namespace


# --- layout and immutability --------------------------------------------------------------------
def test_exactly_thirty_two_numbered_notebooks():
    assert [p.name[:2] for p in FILES] == [f"{i:02}" for i in range(32)]


@pytest.mark.parametrize("path", LEGACY, ids=lambda p: p.stem)
def test_legacy_notebook_is_byte_identical_to_the_recorded_snapshot(path):
    entry = next(n for n in MANIFEST["notebooks"] if n["file"] == path.name)
    assert entry["immutable"] is True
    assert sha(path) == entry["sha256"], f"{path.name} was modified; 00-08 are immutable copies"


def test_manifest_matches_current_marimo_notebooks():
    for path in PLAIN:
        entry = next(n for n in MANIFEST["notebooks"] if n["file"] == path.name)
        assert sha(path) == entry["sha256"], "run scripts/update_manifest.py"
    pasted = [n for n in MANIFEST["notebooks"] if n["format"] == "cell-paste-script"]
    assert len(MANIFEST["notebooks"]) - len(pasted) == 28 and len(pasted) == 9
    for entry in pasted:
        assert sha(ROOT / entry["file"]) == entry["sha256"], "run scripts/update_manifest.py"


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_every_notebook_compiles(path, tmp_path):
    py_compile.compile(str(path), cfile=str(tmp_path / "x.pyc"), doraise=True)


def test_legacy_format_discrepancy_is_documented():
    formats = {n["file"][:2]: n["format"] for n in MANIFEST["notebooks"]}
    assert formats["00"] == formats["07"] == "native-marimo-wrapper"
    for key in ("01", "02", "03", "04", "05", "06", "08"):
        assert formats[key] == "plain-script"
    for path in LEGACY:
        has_marimo = "marimo.App" in path.read_text()
        assert has_marimo == (path.name[:2] in {"00", "07"})


# --- marimo contract for 09-15 ---------------------------------------------------------------
REFERENCE = (ROOT / "notebook_src" / "rapids_first_cell_reference.py").read_text()
NATIVE_TIERS = {"09-data-profiling-and-quality": ("cupy",), "10-deduplication-and-privacy": ("cupy",), "11-embedding-similarity-and-cuvs": ("cupy", "cuvs"), "12-ai-training-dataset-preparation": ("cupy",),
                "13-atalla-sdk-end-to-end": ("cupy",), "16-rapids-preflight": ("cupy", "cuvs"), "18-gpu-benchmark": ("cupy",)}
GPU_NOTEBOOKS = {"09-data-profiling-and-quality": 7, "10-deduplication-and-privacy": 7, "11-embedding-similarity-and-cuvs": 7,
                 "12-ai-training-dataset-preparation": 7, "13-atalla-sdk-end-to-end": 6, "16-rapids-preflight": 7, "18-gpu-benchmark": 7}  # name -> number of cells


def cells_of(path):
    tree = ast.parse(path.read_text())
    return [n for n in tree.body if isinstance(n, ast.FunctionDef)
            and any(ast.unparse(d).startswith("app.cell") for d in n.decorator_list)]


def test_the_founder_reference_cell_is_immutable():
    """notebook_src/rapids_first_cell_reference.py is the baseline script, byte for byte (hash pinned here)."""
    assert hashlib.sha256(REFERENCE.encode()).hexdigest() == (
        "553e6ff27ca353a200d7136ccba36a7f946f30d497adec3b9cf1f87382e895d5"), "rapids_first_cell_reference.py must never be edited"
    assert REFERENCE.count("'cudf-cu13==26.8.*'") == 1 and "pypi.nvidia.com" in REFERENCE


@pytest.mark.parametrize("path", PLAIN, ids=lambda p: p.stem)
def test_marimo_notebook_layout_and_gpu_first_cell_wiring(path):
    text = path.read_text()
    assert text.startswith("import marimo\n") and 'marimo.App(width="medium", auto_download=["html"])' in text
    if int(path.name[:2]) >= 20:  # the compatibility notebooks are import-only native apps
        assert "__main__" not in text and "app.run" not in text
    else:
        assert text.rstrip().endswith('if __name__ == "__main__":\n    app.run()')
    cells = cells_of(path)
    sources = [ast.get_source_segment(text, c) for c in cells]
    imports_src = sources[1]
    for statement in [l for l in REFERENCE.split("RAPIDS_PACKAGES = [")[0].splitlines() if l.strip()]:
        assert statement in imports_src.replace("\n    ", "\n"), statement  # founder's imports, verbatim
    has_bootstrap = any("def rapids_bootstrap" in s for s in sources)
    has_native = any("def deps_block" in s and "plan_profile" in s for s in sources)
    assert not has_bootstrap, "no notebook keeps the retired isolated-environment first cell (09 migrated 2026-12-15)"
    assert has_native == (path.stem in NATIVE_TIERS), "09-13, 16 and 18 carry the molab-native dependency cell"
    assert not (has_bootstrap and has_native)
    split = "_read_evidence_zip" in text  # notebooks that call require_sdk get a setup cell and an always-available download cell
    native_has_no_bootstrap_cell = 1 if path.stem in NATIVE_TIERS else 0  # the canonical dependency step lives in the body cell, after the SDK step
    assert len(cells) == GPU_NOTEBOOKS.get(path.stem, 6 if path.stem == "17-duckdb-marimo-sql" else 5) + (2 if split else 0) - native_has_no_bootstrap_cell  # 17 has the marimo SQL preview cell
    if split:
        early = next(c for c in cells if "_read_evidence_zip" in (ast.get_source_segment(text, c) or ""))
        assert sorted(a.arg for a in early.args.args) == ["NOTEBOOK", "OUT", "mo"], "the early download must depend only on the setup cell"
        setup = next(s for s in sources if "def require_sdk(" in s and "class Evidence" in s)
        assert "atalla = require_sdk(" not in setup, "the SDK step must not be in the setup cell"
        body = next(s for s in sources if s.lstrip().split("\n", 1)[1].lstrip().startswith("atalla = require_sdk("))
    if has_native:
        boot = next(src for src in sources if "def deps_block" in src)
        assert "atalla = require_sdk(" in boot and boot.index("atalla = require_sdk(") < boot.index("def deps_block"), "the dependency step runs after the SDK is verified"
        code_only = "\n".join(line.split(" # ")[0] for line in boot.splitlines() if not line.strip().startswith("#"))
        for forbidden in ("venv", "virtualenv", "uv ", "--target", "PYTHONPATH", "LD_LIBRARY_PATH", "ctypes", "dlopen", "def main", "__main__", "pip install", "deps_plan(", "deps_hashed_lines"):
            assert forbidden not in code_only, forbidden
        for required in ("plan_profile", "executor.install", "ATALLA_ENABLE_GPU", "ATALLA_ALLOW_GPU_INSTALL", "DEPENDENCY_BLOCKED", "molab-native-cupy", "molab-native-cuvs"):
            assert required in boot, required
        for tier in NATIVE_TIERS[path.stem]:
            assert repr(tier) in boot
        assert "cudf-cu13" not in boot.split("DEPS_PROBES")[0] and "def deps_plan" not in boot  # no cuDF tier, no second policy engine
    elif has_bootstrap:
        assert "def rapids_bootstrap" in sources[2] and "NotebookExit" in sources[3]  # bootstrap precedes every other cell
        boot = sources[2]
        for probe in ("import cupy as c; assert int(c.arange(10).sum()) == 45", "import cudf,cugraph;", "GPUEngine(raise_on_fail=True)"):
            assert probe in boot  # the seven original probes
        for selector in ("'cudf-cu13==26.8.*'", "'cupy-cuda13x==14.1.1'"):
            assert selector in boot
        assert "--require-hashes" in boot and "ATALLA_ENABLE_GPU" in boot and "LD_LIBRARY_PATH" not in boot.replace("no LD_LIBRARY_PATH edits", "")
    else:
        assert "pypi.nvidia.com" not in text


@pytest.mark.parametrize("path", PLAIN, ids=lambda p: p.stem)
def test_marimo_notebook_static_invariants(path):
    text = path.read_text()
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            callee = ast.unparse(node.func)
            assert callee not in {"input", "os.system", "os.popen", "exec", "eval"}
            for keyword in node.keywords:
                assert not (keyword.arg == "shell" and getattr(keyword.value, "value", False) is True)
        if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
            assert ast.unparse(node.exc.func) != "SystemExit", "SystemExit is unsafe inside a marimo cell"
    assert "google.colab" not in text and "mo.ui" not in text
    for number, line in enumerate(text.splitlines(), 1):
        assert not re.match(r"^\s*[!%]", line), f"{path.name}:{number} looks like a shell escape or magic"


@pytest.mark.parametrize("path", PLAIN, ids=lambda p: p.stem)
def test_no_two_cells_define_the_same_public_name(path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_marimo_notebooks as generator
    seen = {}
    for cell in cells_of(path):
        scope = generator.Scope()
        for statement in cell.body:
            scope.visit(statement)
        for name in generator.public(scope.bound):
            assert name not in seen, f"{name} defined by two cells"
            seen[name] = cell.lineno


@pytest.mark.parametrize("path", PLAIN, ids=lambda p: p.stem)
def test_body_cell_has_no_import_time_install_or_top_level_gpu_import(path):
    atalla_cell = cells_of(path)[3]
    top_level_gpu = [n for n in atalla_cell.body if isinstance(n, (ast.Import, ast.ImportFrom))
                     and any(a.name.split(".")[0] in {"cudf", "cuvs", "cupy", "rmm"} for a in n.names)]
    assert not top_level_gpu


def test_checked_in_marimo_notebooks_are_current():
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_marimo_notebooks.py"), "--check"],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stdout


def test_retired_generator_refuses_to_run():
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_notebooks.py")], capture_output=True, text=True)
    assert done.returncode != 0 and "RETIRED" in done.stderr


# --- prelude unit tests ---------------------------------------------------------------------------------
def test_sanitizer_removes_secrets_urls_ids_and_paths(tmp_path, monkeypatch):
    p = load_prelude(tmp_path, monkeypatch)
    raw = ("token ghp_abcdefghijklmnop1234 and Bearer abcdef123456 fetched https://example.org/a/b?x=1 "
           "by jane@example.org id 123e4567-e89b-12d3-a456-426614174000 at /home/alice/project/run.py "
           "from 192.168.1.20 in /media/user/disk/data sk-ABCDEFGHIJKLMNOP")
    clean = p["sanitize"](raw)
    for leaked in ("ghp_", "abcdef123456", "example.org", "jane", "123e4567", "alice", "192.168", "/media/user", "sk-ABC"):
        assert leaked not in clean, (leaked, clean)
    assert p["sanitize"]({"api_key": "x", "nested": ["/tmp/a"]}) == {"api_key": "<redacted>", "nested": ["<path>"]}
    assert p["sanitize"]("version 13.4.92 driver 595.71.05 sha " + "a" * 64).count("13.4.92") == 1
    assert "a" * 64 in p["sanitize"]("sha " + "a" * 64)


def test_output_directory_confinement(tmp_path, monkeypatch):
    p = load_prelude(tmp_path, monkeypatch)
    assert p["resolve_output_root"]().is_dir()
    for bad in ("../escape", "/etc/atalla", "/usr/share/x", "/"):
        monkeypatch.setenv("ATALLA_OUTPUT_DIR", bad)
        with pytest.raises(SystemExit):
            p["resolve_output_root"]()
    monkeypatch.setenv("ATALLA_OUTPUT_DIR", str(tmp_path / "out"))
    root = p["resolve_output_root"]()
    with pytest.raises(ValueError):
        p["safe_join"](root, "..", "outside")
    (tmp_path / "elsewhere").mkdir()
    (root / "link").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError):
        p["safe_join"](root, "link", "file")
    with pytest.raises(SystemExit):
        p["prepare_output"]("link", root)


def test_artifact_registration_refuses_unsafe_or_ambiguous_files(tmp_path, monkeypatch):
    p = load_prelude(tmp_path, monkeypatch)
    out = tmp_path / "ev"
    (out / "a").mkdir(parents=True)
    (out / "b").mkdir()
    ev = p["Evidence"]("t", "scope", out)
    (out / "a" / "data.csv").write_text("x")
    (out / "b" / "data.csv").write_text("y")
    ev.artifact(out / "a" / "data.csv", "data")
    ev.artifact(out / "a" / "data.csv", "data")  # the same file twice is harmless
    with pytest.raises(ValueError, match="overwrite"):  # a different file with the same ZIP entry name
        ev.artifact(out / "b" / "data.csv", "data")
    (out / "evidence.json").write_text("{}")
    with pytest.raises(ValueError, match="reserved"):
        ev.artifact(out / "evidence.json", "report")
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    with pytest.raises(ValueError, match="inside the notebook output folder"):
        ev.artifact(outside, "data")
    (out / "a" / "link.txt").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        ev.artifact(out / "a" / "link.txt", "data")
    ev.check("c", True)
    ev.finalize()
    ev.write()
    with zipfile.ZipFile(out / "t-evidence.zip") as bundle:
        names = bundle.namelist()
    assert sorted(names) == ["data.csv", "evidence.json"] and len(names) == len(set(names))
    assert b"secret" not in (out / "t-evidence.zip").read_bytes()


def test_evidence_status_rules_and_integrity(tmp_path, monkeypatch):
    p = load_prelude(tmp_path, monkeypatch)
    out = tmp_path / "ev"
    ev = p["Evidence"]("t", "scope", out)
    assert ev.finalize() == "NOT_RUN"  # no checks is not a pass
    ev.check("fine", True)
    ev.check("broken", False, why="because")
    assert ev.finalize("PASS") == "FAILED"  # one failure beats the success label
    with pytest.raises(ValueError):
        ev.finalize(status="GPU_COMPLETE")
    body = ev.write()
    assert body["integrity"]["evidence_body_sha256"] == hashlib.sha256(
        p["canonical_json"]({k: v for k, v in body.items() if k != "integrity"})).hexdigest()
    with zipfile.ZipFile(out / "t-evidence.zip") as bundle:
        assert bundle.namelist() == ["evidence.json"]


def test_evidence_errors_keep_traceback_private(tmp_path, monkeypatch):
    p = load_prelude(tmp_path, monkeypatch)
    out = tmp_path / "ev"
    (out / "private").mkdir(parents=True)
    ev = p["Evidence"]("t", "scope", out)
    try:
        raise RuntimeError("failed reading /home/alice/secret.csv with token ghp_abcdefghijklmnop1234")
    except RuntimeError as error:
        ev.error("step", error)
    ev.write()
    public = (out / "evidence.json").read_text()
    assert "alice" not in public and "ghp_" not in public and "RuntimeError" in public
    private = (out / "private" / "t-private.log").read_text()
    assert "Traceback" in private and "alice" in private  # full detail stays local


def test_sdk_identity_reports_a_missing_package(tmp_path, monkeypatch):
    p = load_prelude(tmp_path, monkeypatch)
    monkeypatch.setattr(p["importlib"].machinery.PathFinder, "find_spec", lambda name, *a, **k: None)
    result = p["sdk_identity"]()
    assert result["ok"] is False and result["code"] == "SDK_NOT_IMPORTABLE" and "not importable" in result["problem"]


# --- the original notebook-09 failure must not come back --------------------------------------------------
def run_notebook(name, tmp_path, extra_env=None, pythonpath=None, timeout=600):
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path), "CUDA_VISIBLE_DEVICES": "",
           "ATALLA_OUTPUT_DIR": str(tmp_path / "out"), **(extra_env or {})}
    launcher = ROOT / "tests" / "notebook_launcher.py"
    return subprocess.run([sys.executable, str(launcher), pythonpath or "", str(ROOT / f"{name}.py")],
                          capture_output=True, text=True, env=env, timeout=timeout, cwd=tmp_path)


def run_isolated(name, tmp_path, paths, extra_env=None, timeout=600):
    """Run a notebook under `python -S` so ONLY `paths` are importable (no ambient site-packages)."""
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path), "CUDA_VISIBLE_DEVICES": "",
           "ATALLA_OUTPUT_DIR": str(tmp_path / "out"), **(extra_env or {})}
    launcher = ROOT / "tests" / "notebook_launcher.py"
    return subprocess.run([sys.executable, "-S", str(launcher), paths, str(ROOT / f"{name}.py")],
                          capture_output=True, text=True, env=env, timeout=timeout, cwd=tmp_path)


def blocked_evidence(name, tmp_path):
    return json.loads((tmp_path / "out" / name / "evidence.json").read_text())


SDK_NOTEBOOKS = ["16-rapids-preflight", "17-duckdb-marimo-sql", "18-gpu-benchmark", "09-data-profiling-and-quality", "10-deduplication-and-privacy",
                 "12-ai-training-dataset-preparation", "13-atalla-sdk-end-to-end"]


@pytest.mark.parametrize("name", SDK_NOTEBOOKS)
def test_truly_absent_sdk_is_dependency_blocked_with_a_reproducible_command(name, tmp_path):
    done = run_isolated(name, tmp_path, "")
    assert done.returncode == 2, done.stdout + done.stderr
    assert "DEPENDENCY_BLOCKED [SDK_NOT_INSTALLED]" in done.stdout or "DEPENDENCY_BLOCKED [PACKAGING_MISSING]" in done.stdout
    assert "NEXT ACTION" in done.stdout and "--target" not in done.stdout and "evidence ZIP was written" in done.stdout
    evidence = blocked_evidence(name, tmp_path)
    assert evidence["status"] == "DEPENDENCY_BLOCKED" and evidence["errors"][0]["type"] == "DependencyBlocked"
    assert evidence["errors"][0]["code"] in ("SDK_NOT_INSTALLED", "PACKAGING_MISSING") and evidence["sdk"]["verified"] is False
    assert evidence["errors"][0]["install_attempted"] is False and evidence["errors"][0]["install_exit_code"] is None
    assert "--no-deps" in " ".join(evidence["errors"][0]["command"]) and "--require-hashes" in " ".join(evidence["errors"][0]["command"])
    assert not (tmp_path / "out" / "_sdk").exists(), "nothing may be installed without ATALLA_ALLOW_INSTALL=1"


@pytest.mark.parametrize("name", SDK_NOTEBOOKS)
def test_unrelated_empty_package_without_metadata_is_blocked(name, tmp_path):
    """Earlier failure mode: an `atalla` that is not the SDK and has no atalla-ai metadata."""
    blocker = tmp_path / "blocker"
    (blocker / "atalla").mkdir(parents=True)
    (blocker / "atalla" / "__init__.py").write_text("")
    done = run_isolated(name, tmp_path, str(blocker))
    assert done.returncode == 2 and "DEPENDENCY_BLOCKED" in done.stdout
    evidence = blocked_evidence(name, tmp_path)
    assert evidence["errors"][0]["code"] in ("SDK_NOT_INSTALLED", "PACKAGING_MISSING")
    assert not (tmp_path / "out" / "_sdk").exists()


@needs_sdk
@pytest.mark.parametrize("name", SDK_NOTEBOOKS)
def test_fake_package_shadowing_the_installed_sdk_is_blocked_not_imported(name, tmp_path):
    """The CI failure: the genuine distribution is installed, but an empty `atalla` comes first on the path."""
    blocker, sentinel = tmp_path / "blocker", tmp_path / "shadow-ran"
    (blocker / "atalla").mkdir(parents=True)
    (blocker / "atalla" / "__init__.py").write_text(f"open({str(sentinel)!r}, 'w').write('x')\n")
    done = run_isolated(name, tmp_path, os.pathsep.join([str(blocker), REAL_PATHS]))
    assert done.returncode == 2, done.stdout + done.stderr
    evidence = blocked_evidence(name, tmp_path)
    assert evidence["status"] == "DEPENDENCY_BLOCKED" and evidence["errors"][0]["code"] == "IMPORT_ORIGIN_OUTSIDE_DISTRIBUTION"
    assert not sentinel.exists(), "the shadow module's code must never run"
    assert not (tmp_path / "out" / "_sdk").exists()


@pytest.mark.parametrize("sdk_visible", [False, True])
@pytest.mark.parametrize("ref", ["main", "abc1234", "", "v0.1.0"])
def test_install_requires_a_full_commit_sha(tmp_path, ref, sdk_visible):
    """Validation happens before the SDK is accepted and before any install, with or without an installed SDK."""
    if sdk_visible and not (HAVE_SDK or REQUIRE_SDK):
        pytest.skip("atalla-ai is not importable in this interpreter")
    done = run_isolated("09-data-profiling-and-quality", tmp_path, REAL_PATHS if sdk_visible else "",
                        extra_env={"ATALLA_ALLOW_INSTALL": "1", "ATALLA_SDK_REF": ref, "ATALLA_DEVELOPER_MODE": "1"})
    assert done.returncode == 2 and "40-character" in done.stdout, done.stdout + done.stderr
    assert blocked_evidence("09-data-profiling-and-quality", tmp_path)["errors"][0]["code"] == "SDK_REF_INVALID"
    assert not (tmp_path / "out" / "_sdk").exists()


# --- execution of 09-15 (needs an importable atalla-ai) ---------------------------------------------------
@needs_sdk
def test_marimo_notebooks_run_in_fresh_interpreters_and_chain(tmp_path):
    expected = {"09-data-profiling-and-quality": {"PASS"}, "10-deduplication-and-privacy": {"PASS"},
                "11-embedding-similarity-and-cuvs": {"CPU_ONLY"}, "12-ai-training-dataset-preparation": {"PASS"},
                "13-atalla-sdk-end-to-end": {"CPU_ONLY"}, "14-firebase-artifact-integration": {"PAYLOAD_READY"},
                "16-rapids-preflight": {"CPU_ONLY"}, "17-duckdb-marimo-sql": {"PASS"}, "18-gpu-benchmark": {"CPU_ONLY"},
                "15-release-evidence-export": {"PASS"}}
    pythonpath = os.pathsep.join(sys.path[1:])
    evidence_sdk_commit_verified = None
    for name, allowed in expected.items():
        done = run_notebook(name, tmp_path, pythonpath=pythonpath)
        assert done.returncode == 0, f"{name}\n{done.stdout[-1500:]}\n{done.stderr[-1500:]}"
        evidence = json.loads((tmp_path / "out" / name / "evidence.json").read_text())
        assert evidence["status"] in allowed, (name, evidence["status"])
        assert evidence["counts"]["failed"] == 0 and evidence["counts"]["checks"] >= {"16": 5, "18": 3}.get(name[:2], 10)
        assert evidence["gpu"] is False
        if name[:2] in {"09", "10", "11", "12", "13", "16", "17", "18"}:  # 14 (real hand-off) and 15 never import the SDK
            sdk = evidence["sdk"]
            pin = json.loads((ROOT / "notebook_src" / "release_descriptor.json").read_text())["descriptor"]
            assert sdk["verified"] is True and sdk["mode"] == "release-wheel" and sdk["release_verified"] is True
            assert sdk["artifact_verified"] is True and sdk["commit_verified"] is True
            assert sdk["tag"] == pin["tag"] and sdk["expected_commit"] == pin["commit"] and sdk["wheel_sha256"] == pin["wheel"]["sha256"]
            assert sdk["install_attempted"] is False and "pinned release mapping" in sdk["commit_source"]
            assert evidence["extra"]["sdk_release"]["build_attestation_checked"] is False  # the hashes are not a signature; say so
            evidence_sdk_commit_verified = sdk["commit_verified"]
        else:
            assert evidence["sdk"] is None
        with zipfile.ZipFile(tmp_path / "out" / name / f"{name}-evidence.zip") as bundle:
            assert "evidence.json" in bundle.namelist()
            assert not any(n.endswith((".parquet", ".csv")) or n.startswith("sft-") for n in bundle.namelist())
    release = json.loads((tmp_path / "out" / "15-release-evidence-export" / "evidence.json").read_text())
    commit_verified = evidence_sdk_commit_verified
    provenance = "SDK_PROVENANCE_VERIFIED" if commit_verified else "SDK_PROVENANCE_UNVERIFIED"
    assert release["extra"]["release_statuses"] == ["CPU_ALPHA_READY", provenance, "GPU_VALIDATION_INCOMPLETE"]
    assert release["extra"]["gates"]["cpu_sdk"] is True and release["extra"]["gates"]["gpu_benchmark"] is False
    published = "".join((tmp_path / "out" / n / "evidence.json").read_text() for n in expected)
    for leak in (str(tmp_path), "@example.org", "http://", "https://"):
        assert leak not in published


@needs_sdk
def test_gpu_request_without_a_gpu_never_claims_gpu(tmp_path):
    pythonpath = os.pathsep.join(sys.path[1:])
    one = run_notebook("13-atalla-sdk-end-to-end", tmp_path, pythonpath=pythonpath, extra_env={"ATALLA_ENGINE": "gpu"})
    assert one.returncode == 0, one.stdout[-1000:]
    data = json.loads((tmp_path / "out" / "13-atalla-sdk-end-to-end" / "evidence.json").read_text())
    assert data["status"] == "GPU_UNAVAILABLE" and data["gpu"] is False
    two = run_notebook("11-embedding-similarity-and-cuvs", tmp_path, pythonpath=pythonpath, extra_env={"ATALLA_ENABLE_GPU": "1"})
    data = json.loads((tmp_path / "out" / "11-embedding-similarity-and-cuvs" / "evidence.json").read_text())
    assert two.returncode == 0 and data["status"] == "CPU_ONLY" and data["gpu"] is False
    stage = json.loads((tmp_path / "out" / "11-embedding-similarity-and-cuvs" / "rapids-integration" / "rapids-integration.json").read_text())
    assert stage["schema"] == "atalla.rapids-integration/2" and stage["status"] == "GPU_NOT_RUN" and stage["operations"] == []


@needs_sdk
def test_runner_script_executes_and_reports_exit_status(tmp_path):
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_notebooks.py"), "--output-dir",
                           str(tmp_path / "o"), "--only", "09", "10"],
                          capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, timeout=600)
    assert done.returncode == 0, done.stdout[-800:] + done.stderr[-800:]
    summary = json.loads((tmp_path / "o" / "run-summary.json").read_text())
    assert [s["exit_code"] for s in summary] == [0, 0]


# --- 19: same-binary verdict (no SDK, no GPU) -------------------------------------------------------------------
def run_19(tmp_path, env_extra):
    return run_notebook("19-sm120-same-binary", tmp_path, pythonpath="", extra_env=env_extra)


def test_19_without_evidence_is_not_run_and_claims_nothing(tmp_path):
    done = run_19(tmp_path, {})
    assert done.returncode == 0, done.stdout + done.stderr
    data = json.loads((tmp_path / "out" / "19-sm120-same-binary" / "evidence.json").read_text())
    assert data["status"] == "NOT_RUN" and data["extra"]["same_binary"]["verdict"] == "NOT_RUN" and data["gpu"] is False


@pytest.mark.parametrize("second,verdict,status", [("a" * 64, "SAME_BINARY", "PASS"), ("b" * 64, "DIFFERENT_BINARIES", "FAILED")])
def test_19_compares_the_recorded_library_hashes(tmp_path, second, verdict, status):
    for label, library in (("06", "a" * 64), ("07", second)):
        (tmp_path / f"{label}.json").write_text(json.dumps({"status": "PASS", "library_sha256": library, "commit": "c" * 40}))
    done = run_19(tmp_path, {"ATALLA_NATIVE_06": str(tmp_path / "06.json"), "ATALLA_NATIVE_07": str(tmp_path / "07.json")})
    data = json.loads((tmp_path / "out" / "19-sm120-same-binary" / "evidence.json").read_text())
    assert data["extra"]["same_binary"]["verdict"] == verdict and data["status"] == status, done.stdout


def test_19_rejects_malformed_and_oversized_records(tmp_path):
    (tmp_path / "06.json").write_text(json.dumps({"library_sha256": "xyz", "commit": "c" * 40}))
    (tmp_path / "07.json").write_text("x" * (5 * 1024 * 1024))
    done = run_19(tmp_path, {"ATALLA_NATIVE_06": str(tmp_path / "06.json"), "ATALLA_NATIVE_07": str(tmp_path / "07.json")})
    data = json.loads((tmp_path / "out" / "19-sm120-same-binary" / "evidence.json").read_text())
    assert data["extra"]["same_binary"]["verdict"] == "NOT_RUN" and data["status"] != "PASS"


def test_dashboard_notebook_installs_only_on_request_and_uses_the_canonical_suite():
    text = DASHBOARD.read_text()
    compile(text, str(DASHBOARD), "exec")
    assert text.startswith("import marimo\n")
    assert "gpu_suite.run_suite" in text and "rapids.RapidsWorker" in text
    assert "not (run_gpu.value or autorun)" in text and "install_sdk.value or autorun" in text   # nothing runs until asked
    assert "hashlib.sha256(_wheel.read_bytes()).hexdigest() != SDK_SHA256" in text and '"--no-deps"' in text
    assert "molab_setup.start()" in text and 'disabled=get_state() != "READY"' in text           # one installer, gated run button
    assert '_setup["state"] != "READY"' in text                                                  # and checked again at run time
    assert "by_region" in text and "revenue_cents" not in text                                   # the report contract's field names
    for forbidden in ("shell=True", "os.system", "LD_LIBRARY_PATH", "hf_", "HF_TOKEN", "input("):
        assert forbidden not in text, forbidden
    assert "IMPORTED_NOTEBOOK_EVIDENCE" in text and "LIVE_GPU_JOB" not in text


def test_persistent_notebook_matches_its_cell_source_and_unloads_only_on_request():
    source = (ROOT / "notebook_src" / "persistent_workspace_cells.py").read_text()
    notebook = (ROOT / "27-persistent-gpu-data-engineering-assistant.py").read_text()
    lines = [line.strip() for line in notebook.splitlines()]
    missing = [line for line in source.splitlines() if line.strip() and line.strip() not in lines]
    assert not missing, f"run scripts/build_persistent_notebook.py: {missing[:3]}"
    for number, line in enumerate(source.splitlines()):
        if "session.shutdown(" in line or "unload_model(" in line:
            assert "stop_button" in source or "mo.ui.run_button" in source, f"line {number + 1} unloads without a button"


def test_notebook_31_default_evidence_has_no_rows_answer_names_or_paths(tmp_path):
    """The default export is counts, ids, versions and hashes: sentinel content must never reach the file."""
    source = (ROOT / "31-atalla-studio-workflow-run.py").read_text()
    cell = source[source.index("# %% 09"):]
    secret_row, secret_answer, secret_name = "SENTINEL_REGION_ZQ", "SENTINEL_ANSWER_QX", "customers_private_file.csv"
    scope = {
        "hashlib": hashlib, "json": json, "installed": lambda name: "0.0.0", "status": {"state": "READY", "model_loads": 1}, "model": "m", "EVIDENCE": tmp_path,
        "measured": {"rows": [{"region": secret_row, "revenue_cents_sum": 1}]}, "answer": {"text": secret_answer},
        "view": {"execution_id": "e", "run_id": "r", "workflow_id": "w", "state": "done", "objects": [{"id": "o1", "version": 2, "name": secret_name}],
                 "steps": [{"node": "n", "op": "aggregate", "state": "done", "seconds": 0.1, "error": secret_answer}]},
    }
    exec(compile(cell, "nb31-cell09", "exec"), scope)
    written = (tmp_path / "nb31-evidence.json").read_text()
    assert not any(token in written for token in (secret_row, secret_answer, secret_name))
    record = json.loads(written)
    assert record["measured"]["row_count"] == 1 and record["answer"]["chars"] == len(secret_answer) and record["content_included"] is False
