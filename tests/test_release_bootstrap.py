"""The notebooks' release bootstrap (the SDK's own verifier, inlined) against a fake release: no network, no real SDK, nothing installed system-wide.

Each scenario builds a tiny pure wheel, pins its descriptor in the executed prelude, and replaces the two boundaries (download and the pip
subprocess). The pip boundary performs a REAL `pip install --target <tmp>` of the verified file so that the installed-file verification is real.
"""

import base64
import hashlib
import importlib.util
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("packaging")
spec = importlib.util.spec_from_file_location("build_marimo_notebooks", ROOT / "scripts" / "build_marimo_notebooks.py")
generator = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = generator
spec.loader.exec_module(generator)

VERSION, TAG = "9.9.9a1", "v9.9.9-alpha.1"


def digest(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def make_wheel(folder: Path, requires=(), version=VERSION, extra=None) -> Path:
    files = {"atalla/__init__.py": f'__version__ = "{version}"\n'.encode(), **(extra or {})}
    info = f"atalla_ai-{version}.dist-info"
    meta = ["Metadata-Version: 2.4", "Name: atalla-ai", f"Version: {version}", "Requires-Python: >=3.13,<3.14", *[f"Requires-Dist: {r}" for r in requires]]
    files[f"{info}/METADATA"] = ("\n".join(meta) + "\n\n").encode()
    files[f"{info}/WHEEL"] = b"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    rows = [f"{n},{digest(d)},{len(d)}" for n, d in sorted(files.items())] + [f"{info}/RECORD,,"]
    files[f"{info}/RECORD"] = ("\n".join(rows) + "\n").encode()
    path = folder / f"atalla_ai-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return path


@pytest.fixture(autouse=True)
def _forget_fake_sdk_modules():
    yield
    for name in [m for m in sys.modules if m == "atalla" or m.startswith("atalla.")]:
        if not getattr(sys.modules[name], "__file__", "") or "/pytest-of-" in str(getattr(sys.modules[name], "__file__", "")):
            del sys.modules[name]
    importlib.invalidate_caches()


@pytest.fixture
def release(tmp_path, monkeypatch):
    """(namespace, wheel path, helpers) with the prelude executed and its pin replaced by a test release."""
    monkeypatch.setenv("ATALLA_OUTPUT_DIR", str(tmp_path / "out"))
    for key in ("ATALLA_ALLOW_INSTALL", "ATALLA_SDK_REF", "ATALLA_STRICT_PROVENANCE"):
        monkeypatch.delenv(key, raising=False)
    # the real SDK (when the test interpreter has one) must not be visible: each scenario controls exactly which atalla-ai exists
    monkeypatch.setattr(sys, "path", [p for p in sys.path if not list(Path(p or ".").glob("atalla_ai-*.dist-info"))])
    for name in [m for m in sys.modules if m == "atalla" or m.startswith("atalla.")]:
        monkeypatch.delitem(sys.modules, name)
    source = generator.full_prelude("21-molab-dependency-plan")
    namespace = {"__name__": "prelude_under_test"}
    exec(compile(source, "prelude+release", "exec"), namespace)
    wheel_dir = tmp_path / "served"
    wheel_dir.mkdir()

    def pin(wheel: Path, manifest_override=None, **descriptor_override):
        info = namespace["rel_inspect_wheel"](wheel)
        base = f"https://github.com/Atalla-AI/atalla/releases/download/{TAG}/"
        manifest = {"schema": "atalla.release-manifest/1", "repository": "Atalla-AI/atalla", "package": "atalla-ai", "version": info["version"], "tag": TAG,
                    "commit": "c" * 40, "assets": [{"filename": info["filename"], "sha256": info["sha256"], "size": info["size"]}],
                    "scope": {"gpu_validated": False}, **(manifest_override or {})}
        text = json.dumps(manifest, sort_keys=True)
        descriptor = {"schema": "atalla.release-descriptor/1", "repository": "Atalla-AI/atalla", "package": "atalla-ai", "tag": TAG, "commit": "c" * 40,
                      "version": info["version"], "wheel": {"filename": info["filename"], "url": base + info["filename"], "sha256": info["sha256"],
                                                            "size": info["size"], "record_sha256": info["record_sha256"], "rows_sha256": info["rows_sha256"]},
                      "manifest": {"filename": "release-manifest.json", "url": base + "release-manifest.json",
                                   "sha256": hashlib.sha256(text.encode()).hexdigest()}, **descriptor_override}
        namespace["RELEASE_PIN"] = {"descriptor": descriptor, "manifest_text": text}
        served = {descriptor["wheel"]["url"]: wheel.read_bytes(), descriptor["manifest"]["url"]: text.encode()}
        namespace["rel_fetch_bytes"] = lambda url, limit, opener=None, timeout=60: served[url]
        return descriptor

    return namespace, tmp_path, pin


def fresh_evidence(namespace, tmp_path):
    out = tmp_path / "out"
    OUT, _ = namespace["prepare_output"]("21-molab-dependency-plan", out)
    return namespace["Evidence"]("21-molab-dependency-plan", "scope", OUT), out


def install_runner(namespace, tmp_path, monkeypatch, record, fail=False, extra_dist=False):
    site = tmp_path / "site"

    def runner(args, timeout=120, env=None, cwd=None):
        record.append([str(a) for a in args])
        if fail:
            return {"code": 1, "stdout": "", "stderr": "network down token=ghp_" + "a" * 36}
        req = Path(str(args[args.index("-r") + 1]))
        if not req.is_absolute():
            req = tmp_path / "out" / "21-molab-dependency-plan" / "sdk-release" / req
        wheel = req.read_text().split()[0].removeprefix("file://")
        done = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", "--disable-pip-version-check", "--target", str(site), wheel],
                              capture_output=True, text=True)
        if extra_dist:
            (site / "intruder-1.0.dist-info").mkdir()
            (site / "intruder-1.0.dist-info" / "METADATA").write_text("Metadata-Version: 2.1\nName: intruder\nVersion: 1.0\n")
        monkeypatch.syspath_prepend(str(site))
        return {"code": done.returncode, "stdout": done.stdout, "stderr": done.stderr}

    namespace["run_command"] = runner
    return site


def blocked(evidence):
    return evidence.data["errors"][0]


def test_not_installed_and_no_opt_in_installs_nothing_and_still_writes_the_zip(release, capsys):
    namespace, tmp_path, pin = release
    wheel = make_wheel(tmp_path / "served")
    descriptor = pin(wheel)
    calls = []
    namespace["run_command"] = lambda *a, **k: calls.append(a) or {"code": 0, "stdout": "", "stderr": ""}
    namespace["rel_fetch_bytes"] = lambda *a, **k: pytest.fail("no download without the opt-in")
    ev, out = fresh_evidence(namespace, tmp_path)
    with pytest.raises(SystemExit) as stop:
        namespace["require_sdk"](ev, out, False)
    assert stop.value.code == 2 and not calls
    error = blocked(ev)
    assert error["code"] == "SDK_NOT_INSTALLED" and error["install_attempted"] is False and error["install_exit_code"] is None
    shown = capsys.readouterr().out  # the person sees the full URL and hash; the published evidence keeps URLs out by design
    assert "ALLOW_SDK_INSTALL" in error["next_action"] and descriptor["wheel"]["url"] in shown and descriptor["wheel"]["sha256"] in shown
    assert error["release"] == {"tag": TAG, "wheel": descriptor["wheel"]["filename"], "wheel_sha256": descriptor["wheel"]["sha256"]}
    assert ev.data["status"] == "DEPENDENCY_BLOCKED" and ev.archive_path.is_file() and (ev.out / "evidence.json").is_file()
    assert "--require-hashes" in " ".join(error["command"]) and "--target" not in " ".join(error["command"])
    assert ev.data["sdk"]["verified"] is False and ev.data["sdk"]["install_attempted"] is False
    assert error["requirement_line"].endswith("--hash=sha256:" + descriptor["wheel"]["sha256"])


def test_opt_in_downloads_verifies_installs_only_the_sdk_and_reverifies(release, monkeypatch):
    namespace, tmp_path, pin = release
    wheel = make_wheel(tmp_path / "served")
    descriptor = pin(wheel)
    calls = []
    install_runner(namespace, tmp_path, monkeypatch, calls)
    ev, out = fresh_evidence(namespace, tmp_path)
    monkeypatch.delitem(sys.modules, "atalla", raising=False)
    module = namespace["require_sdk"](ev, out, True)
    assert module.__version__ == VERSION and len(calls) == 1
    command = " ".join(calls[0])
    assert all(flag in command for flag in ("--no-deps", "--require-hashes", "--only-binary=:all:")) and "--target" not in command and "--user" not in command
    sdk = ev.data["sdk"]
    assert sdk["verified"] and sdk["artifact_verified"] and sdk["commit_verified"] and sdk["mode"] == "release-wheel" and sdk["install_attempted"] is True
    assert sdk["expected_commit"] == descriptor["commit"] and sdk["tag"] == TAG and sdk["wheel_sha256"] == descriptor["wheel"]["sha256"]
    record = ev.data["extra"]["sdk_release"]
    assert record["build_attestation_checked"] is False and record["install"]["added"] == ["atalla-ai"] and record["install"]["changed"] == []
    assert not ev.data["errors"]
    # idempotent: a second call with the SDK present installs nothing
    again = namespace["require_sdk"](fresh_evidence(namespace, tmp_path)[0], out, True)
    assert again is module and len(calls) == 1


def test_a_download_that_does_not_match_the_pin_is_refused_before_pip(release):
    namespace, tmp_path, pin = release
    wheel = make_wheel(tmp_path / "served")
    descriptor = pin(wheel)
    other = make_wheel(tmp_path / "other", extra={"atalla/evil.py": b"x = 1\n"} if (tmp_path / "other").mkdir() is None else None)
    namespace["rel_fetch_bytes"] = lambda url, limit, opener=None, timeout=60: other.read_bytes() if url == descriptor["wheel"]["url"] else namespace["RELEASE_PIN"]["manifest_text"].encode()
    namespace["run_command"] = lambda *a, **k: pytest.fail("pip must not run")
    ev, out = fresh_evidence(namespace, tmp_path)
    with pytest.raises(SystemExit):
        namespace["require_sdk"](ev, out, True)
    assert blocked(ev)["code"] == "SDK_DOWNLOAD_OR_VERIFY_FAILED" and "WHEEL_HASH" in blocked(ev)["message"] and blocked(ev)["install_attempted"] is False


def test_unmet_requirements_block_without_installing_or_upgrading_anything(release):
    namespace, tmp_path, pin = release
    pin(make_wheel(tmp_path / "served", requires=["definitely-not-installed-package>=1"]))
    namespace["run_command"] = lambda *a, **k: pytest.fail("pip must not run")
    ev, out = fresh_evidence(namespace, tmp_path)
    with pytest.raises(SystemExit):
        namespace["require_sdk"](ev, out, True)
    error = blocked(ev)
    assert error["code"] == "SDK_REQUIREMENTS_UNMET" and "definitely-not-installed-package" in error["message"] and error["install_attempted"] is False
    assert ev.data["extra"]["sdk_release"]["install"]["requirements"]["missing"]


def test_pip_failure_is_recorded_sanitized_and_nothing_is_called_dirty(release, monkeypatch):
    namespace, tmp_path, pin = release
    pin(make_wheel(tmp_path / "served"))
    calls = []
    install_runner(namespace, tmp_path, monkeypatch, calls, fail=True)
    ev, out = fresh_evidence(namespace, tmp_path)
    with pytest.raises(SystemExit):
        namespace["require_sdk"](ev, out, True)
    error = blocked(ev)
    assert error["code"] == "SDK_INSTALL_FAILED" and error["install_attempted"] is True and error["install_exit_code"] == 1
    assert "ghp_" not in json.dumps(ev.data) and ev.archive_path.is_file()


def test_an_install_that_changes_anything_else_is_reported_dirty_and_not_rolled_back(release, monkeypatch):
    namespace, tmp_path, pin = release
    pin(make_wheel(tmp_path / "served"))
    install_runner(namespace, tmp_path, monkeypatch, [], extra_dist=True)
    ev, out = fresh_evidence(namespace, tmp_path)
    monkeypatch.delitem(sys.modules, "atalla", raising=False)
    with pytest.raises(SystemExit):
        namespace["require_sdk"](ev, out, True)
    assert blocked(ev)["code"] == "SDK_INSTALL_DIRTY" and ev.data["sdk"]["verified"] is False
    assert (tmp_path / "site" / "atalla" / "__init__.py").is_file(), "nothing is deleted or rolled back"


def test_a_loaded_atalla_blocks_the_install_and_asks_for_a_restart(release, monkeypatch):
    namespace, tmp_path, pin = release
    pin(make_wheel(tmp_path / "served"))
    namespace["run_command"] = lambda *a, **k: pytest.fail("pip must not run")
    import types
    monkeypatch.setitem(sys.modules, "atalla", types.ModuleType("atalla"))
    ev, out = fresh_evidence(namespace, tmp_path)
    with pytest.raises(SystemExit):
        namespace["require_sdk"](ev, out, True)
    assert blocked(ev)["code"] == "SDK_LOADED_STALE" and "Restart" in blocked(ev)["next_action"]


def test_a_different_installed_version_is_never_replaced(release, monkeypatch):
    namespace, tmp_path, pin = release
    old = make_wheel(tmp_path / "old", version="9.9.8a1") if (tmp_path / "old").mkdir() is None else None
    site = tmp_path / "oldsite"
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", "--disable-pip-version-check", "--target", str(site), str(old)], check=True, capture_output=True)
    monkeypatch.syspath_prepend(str(site))
    pin(make_wheel(tmp_path / "served"))
    namespace["run_command"] = lambda *a, **k: pytest.fail("an installed SDK must never be replaced by this notebook")
    ev, out = fresh_evidence(namespace, tmp_path)
    with pytest.raises(SystemExit):
        namespace["require_sdk"](ev, out, True)
    error = blocked(ev)
    assert error["code"] == "SDK_VERSION_MISMATCH" and "never replaces" in error["next_action"] and error["install_attempted"] is False


def test_an_altered_installed_file_is_blocked_before_import(release, monkeypatch):
    namespace, tmp_path, pin = release
    wheel = make_wheel(tmp_path / "served")
    pin(wheel)
    site = tmp_path / "site2"
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", "--disable-pip-version-check", "--target", str(site), str(wheel)], check=True, capture_output=True)
    sentinel = tmp_path / "ran"
    (site / "atalla" / "__init__.py").write_text(f"open({str(sentinel)!r}, 'w').write('x')\n")
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.delitem(sys.modules, "atalla", raising=False)
    ev, out = fresh_evidence(namespace, tmp_path)
    with pytest.raises(SystemExit):
        namespace["require_sdk"](ev, out, False)
    assert blocked(ev)["code"].startswith("INSTALLED_FILES_ALTERED") and not sentinel.exists(), "altered code must never be imported"


def test_the_pinned_descriptor_itself_is_checked(release):
    namespace, tmp_path, pin = release
    pin(make_wheel(tmp_path / "served"), manifest_override={"commit": "d" * 40})   # manifest disagrees with the descriptor's commit
    namespace["run_command"] = lambda *a, **k: pytest.fail("never install from an inconsistent pin")
    ev, out = fresh_evidence(namespace, tmp_path)
    with pytest.raises(SystemExit):
        namespace["require_sdk"](ev, out, True)
    assert blocked(ev)["code"] == "RELEASE_DESCRIPTOR_INVALID" and "MANIFEST_MISMATCH" in blocked(ev)["message"]


def test_developer_mode_keeps_the_strict_vcs_path(release, monkeypatch):
    namespace, tmp_path, pin = release
    pin(make_wheel(tmp_path / "served"))
    monkeypatch.setenv("ATALLA_SDK_REF", "main")
    monkeypatch.setenv("ATALLA_DEVELOPER_MODE", "1")
    ev, out = fresh_evidence(namespace, tmp_path)
    with pytest.raises(SystemExit):
        namespace["require_sdk"](ev, out, True)
    assert blocked(ev)["code"] == "SDK_REF_INVALID"


def test_overrides_without_developer_mode_fail_closed_with_an_action(release, monkeypatch):
    namespace, tmp_path, pin = release
    pin(make_wheel(tmp_path / "served"))
    namespace["run_command"] = lambda *a, **k: pytest.fail("nothing may run for a rejected override")
    namespace["rel_fetch_bytes"] = lambda *a, **k: pytest.fail("nothing may be downloaded for a rejected override")
    for variable, value, code in (("ATALLA_SDK_REF", "a" * 40, "SDK_OVERRIDE_REJECTED"), ("ATALLA_STRICT_PROVENANCE", "1", "SDK_OVERRIDE_REJECTED"),
                                  ("ATALLA_EXPECTED_SDK_COMMIT", "b" * 40, "SDK_OVERRIDE_INCOMPATIBLE")):
        monkeypatch.setenv(variable, value)
        ev, out = fresh_evidence(namespace, tmp_path / variable)
        with pytest.raises(SystemExit):
            namespace["require_sdk"](ev, out, True)
        error = blocked(ev)
        assert error["code"] == code and "Unset" in error["next_action"] and error["install_attempted"] is False and ev.archive_path.is_file()
        monkeypatch.delenv(variable)


def test_notebook_20_has_no_release_bootstrap_and_needs_no_packaging():
    assert "rel_verify_installed" not in generator.full_prelude("20-molab-environment-inventory")
    assert "rel_verify_installed" in generator.full_prelude("21-molab-dependency-plan")


def test_inlined_verifier_is_the_sdk_file_with_only_prefixes_and_no_main():
    original = (ROOT / "notebook_src" / "release_verifier.py").read_text()
    imports, code = generator.release_verifier_parts()
    assert "def main" not in code and "__main__" not in code and "argparse" not in code
    assert "def rel_inspect_wheel" in code and "class RelReleaseError" in code and "REL_DESCRIPTOR_SCHEMA" in code
    for needed in ("hashlib.sha256", "zipfile.ZipFile", "importlib.metadata.distributions"):
        assert needed in code
    if importlib.util.find_spec("atalla") and importlib.util.find_spec("atalla.compatibility.release"):
        installed = Path(importlib.util.find_spec("atalla.compatibility.release").origin).read_text()
        assert installed == original, "notebook_src/release_verifier.py must be the SDK's release.py byte for byte"


# ---- source identity (atalla.source-normalization/2) --------------------------------------------------------------------------------------
def _identity(source):
    import ast

    namespace = {"__name__": "prelude_under_test"}
    exec(compile(generator.full_prelude("21-molab-dependency-plan"), "p", "exec"), namespace)
    tree = ast.parse(source)
    return namespace["source_normalized_v2"](tree), namespace["source_normalized_v1"](tree)


APP = '''import marimo
app = marimo.App(width="medium")

@app.cell(hide_code=True)
def _(mo):
    x = 1
    return (x,)

@app.function
def execute_repair(value):
    return value + 1

OPTION = "a"
'''


def test_reformatting_and_hide_code_do_not_change_the_normalized_identity():
    reformatted = APP.replace("(hide_code=True)", "").replace("return (x,)", "return x,").replace("def _(mo):", "def _(\n    mo,\n    extra,\n):")
    reformatted = reformatted.replace("x = 1", "x = 1  # a comment")
    assert _identity(APP)[0] == _identity(reformatted)[0]


def test_changing_an_app_function_or_configuration_changes_it_but_not_the_v1_hash():
    base_v2, base_v1 = _identity(APP)
    changed_function_v2, changed_function_v1 = _identity(APP.replace("value + 1", "value + 2"))
    assert changed_function_v2 != base_v2 and changed_function_v1 == base_v1, "v1 never saw @app.function; v2 must"
    assert _identity(APP.replace('OPTION = "a"', 'OPTION = "b"'))[0] != base_v2
    assert _identity(APP.replace("@app.function\n", "@app.function(hide_code=False, extra=1)\n"))[0] != base_v2
    assert _identity(APP.replace("x = 1", "x = 2"))[0] != base_v2


def test_missing_source_gives_none_not_a_made_up_hash():
    namespace = {"__name__": "prelude_under_test", "__file__": "/nonexistent/nb.py"}
    exec(compile(generator.full_prelude("21-molab-dependency-plan"), "p", "exec"), namespace)
    assert namespace["own_source_normalized_sha256"]() is None and namespace["own_source_normalized_sha256"](1) is None
