"""SDK identity, provenance and install-gate tests. Hermetic: every case runs in `python -S` with only
explicitly listed import paths, using synthetic distributions (tests/fakesdk.py). No network, no real pip."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import fakesdk

ROOT = Path(__file__).resolve().parents[1]
HARNESS = Path(__file__).with_name("sdk_harness.py")
PIN = "a" * 40
OTHER = "b" * 40


def run(tmp_path, paths, call="identity", **spec):
    spec = {"paths": [str(p) for p in paths], "prelude": str(ROOT / "notebook_src" / "prelude.py"), "pin": PIN,
            "out": str(tmp_path / "out"), "call": call, **spec}
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path), "CUDA_VISIBLE_DEVICES": "",
           "ATALLA_OUTPUT_DIR": str(tmp_path / "out"), **spec.pop("env", {})}
    done = subprocess.run([sys.executable, "-S", str(HARNESS), json.dumps(spec)], capture_output=True, text=True,
                          env=env, cwd=tmp_path, timeout=120)
    lines = [x for x in done.stdout.splitlines() if x.startswith("HARNESS_RESULT:")]
    assert done.returncode == 0 and lines, done.stdout[-1500:] + done.stderr[-1500:]
    return json.loads(lines[0].removeprefix("HARNESS_RESULT:"))


def identity(tmp_path, paths, **kw):
    return run(tmp_path, paths, **kw)["identity"]


# --- identity: what is and is not accepted ------------------------------------------------------------
def test_absent_sdk(tmp_path):
    got = identity(tmp_path, [])
    assert (got["ok"], got["code"]) == (False, "SDK_NOT_IMPORTABLE")


def test_unrelated_empty_package_has_no_distribution_metadata(tmp_path):
    shadow = tmp_path / "shadow"
    (shadow / "atalla").mkdir(parents=True)
    (shadow / "atalla" / "__init__.py").write_text("")
    assert identity(tmp_path, [shadow])["code"] == "SDK_METADATA_MISSING"


def test_pure_namespace_directory_is_shadowing_not_the_sdk(tmp_path):
    (tmp_path / "ns" / "atalla").mkdir(parents=True)
    assert identity(tmp_path, [tmp_path / "ns"])["code"] == "SDK_SHADOWED"


def test_a_fake_package_in_front_of_a_real_distribution_is_never_executed(tmp_path):
    """The CI failure: an empty fake `atalla` ahead of the installed distribution."""
    real, sentinel = fakesdk.make_dist(tmp_path / "real"), tmp_path / "ran-shadow"
    shadow = tmp_path / "shadow"
    (shadow / "atalla").mkdir(parents=True)
    (shadow / "atalla" / "__init__.py").write_text(f"open({str(sentinel)!r}, 'w').write('x')\n")
    got = identity(tmp_path, [shadow, real])
    assert got["code"] == "SDK_SHADOWED" and not sentinel.exists()


def test_a_lookalike_with_matching_version_and_api_but_wrong_origin_is_rejected_unexecuted(tmp_path):
    real = fakesdk.make_dist(tmp_path / "real", version="0.1.0a1")
    sentinel = tmp_path / "ran-lookalike"
    lookalike = fakesdk.make_dist(tmp_path / "look", version="0.1.0a1", sentinel=sentinel)
    # drop the lookalike's own metadata so only the genuine distribution's record exists
    for item in lookalike.glob("*.dist-info"):
        for child in item.iterdir():
            child.unlink()
        item.rmdir()
    got = identity(tmp_path, [lookalike, real])
    assert got["code"] == "SDK_SHADOWED" and not sentinel.exists()


def test_stale_module_already_imported_from_elsewhere_is_shadowing(tmp_path):
    real = fakesdk.make_dist(tmp_path / "real")
    got = identity(tmp_path, [real], preload_fake_module=True)
    assert got["code"] == "SDK_SHADOWED"


def test_files_changed_after_install_fail_the_record_check_before_import(tmp_path):
    sentinel = tmp_path / "ran-tampered"
    root = fakesdk.make_dist(tmp_path / "real", tamper=f"\nopen({str(sentinel)!r}, 'w').write('x')\n")
    got = identity(tmp_path, [root])
    assert got["code"] == "SDK_PROVENANCE_MISMATCH" and not sentinel.exists()


def test_editable_installs_are_rejected_explicitly(tmp_path):
    got = identity(tmp_path, [fakesdk.make_dist(tmp_path / "real", editable=True)])
    assert got["code"] == "SDK_PROVENANCE_UNKNOWN" and "editable" in got["problem"]


def test_conflicting_duplicate_metadata_is_rejected(tmp_path):
    first = fakesdk.make_dist(tmp_path / "one", version="0.1.0a1")
    second = fakesdk.make_dist(tmp_path / "two", version="0.1.0a2")
    assert identity(tmp_path, [first, second])["code"] == "SDK_PROVENANCE_MISMATCH"


def test_wheel_without_vcs_record_runs_in_compatibility_mode_but_is_not_commit_verified(tmp_path):
    root = fakesdk.make_dist(tmp_path / "real")
    got = identity(tmp_path, [root], expected=PIN)
    assert got["ok"] is True and got["code"] is None
    levels = got["provenance"]
    assert levels["api_compatible"] and levels["version_verified"] and levels["origin_verified"]
    assert levels["record_verified"] and not levels["commit_verified"] and not levels["artifact_verified"]
    assert levels["mode"] == "compatibility" and got["commit"] is None


def test_wheel_without_vcs_record_fails_strict_mode_as_unknown(tmp_path):
    got = identity(tmp_path, [fakesdk.make_dist(tmp_path / "real")], expected=PIN, strict=True)
    assert (got["ok"], got["code"]) == (False, "SDK_PROVENANCE_UNKNOWN")


def test_matching_vcs_commit_and_origin_is_commit_verified(tmp_path):
    got = identity(tmp_path, [fakesdk.make_dist(tmp_path / "real", commit=PIN)], expected=PIN, strict=True)
    assert got["ok"] and got["provenance"]["commit_verified"] is True and got["commit"] == PIN
    assert got["provenance"]["artifact_verified"] is False  # no approved build record exists


def test_different_commit_is_a_mismatch_in_strict_mode_and_flagged_otherwise(tmp_path):
    root = fakesdk.make_dist(tmp_path / "real", commit=OTHER)
    strict = identity(tmp_path, [root], expected=PIN, strict=True)
    assert (strict["ok"], strict["code"]) == (False, "SDK_PROVENANCE_MISMATCH")
    relaxed = identity(tmp_path, [root], expected=PIN, strict=False)
    assert relaxed["ok"] and relaxed["provenance"]["commit_verified"] is False and relaxed["pin_matches"] is False
    # a valid *different* pin selects that commit instead
    assert identity(tmp_path, [root], expected=OTHER, strict=True)["ok"]


def test_vcs_install_from_another_repository_is_rejected_in_strict_mode(tmp_path):
    root = fakesdk.make_dist(tmp_path / "real", commit=PIN, url="git+https://github.com/someone-else/atalla")
    got = identity(tmp_path, [root], expected=PIN, strict=True)
    assert got["code"] == "SDK_PROVENANCE_MISMATCH"


@pytest.mark.parametrize("api, kwargs, code", [
    ("no-quality", {}, "SDK_IMPORT_FAILED"),
    ("bad-signature", {}, "SDK_API_MISMATCH"),
    ("ok", {"module_version": "9.9.9"}, "SDK_VERSION_MISMATCH"),
    ("ok", {"version": "0.0.1", "module_version": "0.0.1"}, "SDK_VERSION_MISMATCH"),
])
def test_real_api_and_version_are_checked_after_origin(tmp_path, api, kwargs, code):
    assert identity(tmp_path, [fakesdk.make_dist(tmp_path / "real", api=api, **kwargs)])["code"] == code


# --- the requested reference is validated before anything else -----------------------------------------
BAD_REFS = ["main", "v0.1.0", "abc1234", "", " " + PIN, PIN + " ", PIN[:39], PIN + "0", "../" + PIN[:37], "g" * 40]


@pytest.mark.parametrize("ref", BAD_REFS)
@pytest.mark.parametrize("opt_in", ["1", "0"])
@pytest.mark.parametrize("sdk_installed", [True, False])
def test_invalid_reference_blocks_and_never_installs_or_falls_back(tmp_path, ref, opt_in, sdk_installed):
    paths = [fakesdk.make_dist(tmp_path / "real", commit=PIN)] if sdk_installed else []
    got = run(tmp_path, paths, call="require", env={"ATALLA_SDK_REF": ref, "ATALLA_ALLOW_INSTALL": opt_in})
    assert got["exit"] == 2 and got["status"] == "DEPENDENCY_BLOCKED"
    assert got["errors"][0]["code"] == "SDK_REF_INVALID" and got["sdk"]["verified"] is False
    assert got["calls"] == [] and not any("_sdk" in item for item in got["tree"])


def test_without_opt_in_nothing_is_installed(tmp_path):
    got = run(tmp_path, [], call="require", pip={"mode": "ok", "commit": PIN})
    assert got["exit"] == 2 and got["errors"][0]["code"] == "SDK_NOT_IMPORTABLE"
    assert got["calls"] == [] and not any("_sdk" in item for item in got["tree"])


# --- opt-in install, with only the pip boundary faked ----------------------------------------------------
INSTALL_ENV = {"ATALLA_ALLOW_INSTALL": "1"}


def test_authorized_install_stages_swaps_and_verifies_the_commit(tmp_path):
    got = run(tmp_path, [], call="require", env=INSTALL_ENV, pip={"mode": "ok", "commit": PIN})
    assert got["exit"] is None and got["sdk"]["verified"] and got["sdk"]["release_verified"]
    assert got["sdk"]["provenance"]["commit_verified"] is True
    (command,) = got["calls"]
    assert "--target" in command and f"git+https://github.com/Atalla-AI/atalla@{PIN}" in command[-1]
    assert f"_sdk/{PIN}/atalla/__init__.py" in got["tree"]  # the full commit names the folder
    assert not any(".staging" in item for item in got["tree"])


def test_a_valid_override_selects_that_commit_and_uppercase_is_normalized(tmp_path):
    got = run(tmp_path, [], call="require", env={**INSTALL_ENV, "ATALLA_SDK_REF": OTHER.upper()},
              pip={"mode": "ok", "commit": OTHER})
    assert got["exit"] is None and got["calls"][0][-1].endswith(f"@{OTHER}")


def test_failed_install_is_reported_sanitized_and_leaves_nothing_behind(tmp_path):
    got = run(tmp_path, [], call="require", env=INSTALL_ENV, pip={"mode": "fail"})
    assert got["exit"] == 2 and got["errors"][0]["code"] == "SDK_INSTALL_FAILED"
    assert got["errors"][0]["install_exit_code"] == 1 and "ghp_" not in json.dumps(got["errors"])
    assert not any(item.startswith("_sdk/") and item.count("/") > 0 for item in got["tree"])


def test_install_of_the_wrong_commit_is_not_accepted(tmp_path):
    got = run(tmp_path, [], call="require", env=INSTALL_ENV, pip={"mode": "ok", "commit": OTHER})
    assert got["exit"] == 2 and got["errors"][0]["code"] == "SDK_PROVENANCE_MISMATCH"
    assert got["sdk"]["verified"] is False and got["sdk"]["release_verified"] is False


def test_an_unverifiable_installed_wheel_is_not_a_fallback_for_a_requested_pin(tmp_path):
    wheel = fakesdk.make_dist(tmp_path / "wheel")  # API-compatible but no VCS record
    got = run(tmp_path, [wheel], call="require", env={"ATALLA_SDK_REF": PIN}, pip=None)
    assert got["exit"] == 2 and got["errors"][0]["code"] == "SDK_PROVENANCE_UNKNOWN" and got["calls"] == []
    failed = run(tmp_path, [wheel], call="require", env={**INSTALL_ENV, "ATALLA_SDK_REF": PIN}, pip={"mode": "fail"})
    assert failed["exit"] == 2 and failed["errors"][0]["code"] == "SDK_INSTALL_FAILED"


def test_stale_target_is_replaced_and_a_symlink_is_never_followed(tmp_path):
    out = tmp_path / "out"
    stale = out / "_sdk" / PIN
    stale.mkdir(parents=True)
    (stale / "junk.txt").write_text("old")
    got = run(tmp_path, [], call="require", env=INSTALL_ENV, pip={"mode": "ok", "commit": PIN})
    assert got["exit"] is None and f"_sdk/{PIN}/junk.txt" not in got["tree"]
    # a symlink in the target position must be unlinked, and what it points to left intact
    keep = tmp_path / "keep"
    keep.mkdir()
    (keep / "precious.txt").write_text("data")
    link = out / "_sdk" / OTHER
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(keep, target_is_directory=True)
    again = run(tmp_path, [], call="require", env={**INSTALL_ENV, "ATALLA_SDK_REF": OTHER},
                pip={"mode": "ok", "commit": OTHER})
    assert again["exit"] is None and (keep / "precious.txt").read_text() == "data"
