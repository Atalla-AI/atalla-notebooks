# %% [markdown]
# ## Release bootstrap (generated; shared by every notebook that needs the SDK)
#
# Definitions only. The `rel_*` functions are the SDK's own release verifier (`atalla.compatibility.release`), copied verbatim by the
# generator, so they run BEFORE any SDK code is imported. Nothing here installs anything until `require_sdk` is called with the visible opt-in.

# %%
@@RELEASE_IMPORTS@@

@@RELEASE_VERIFIER@@

# The release this notebook set is pinned to: descriptor (tag, commit, wheel sha256, RECORD digests, manifest sha256) and the manifest text it
# pins. Both were produced by the release workflow; neither is read from the network or from the installed package.
RELEASE_PIN = json.loads(r'''@@RELEASE_PIN@@''')


def release_pin_problems() -> list:
    """Problems with the pinned descriptor/manifest pair itself (an empty list means they agree with each other; it is not authentication)."""
    descriptor = RELEASE_PIN["descriptor"]
    problems = list(rel_validate_descriptor(descriptor))
    if not problems:
        try:
            rel_verify_manifest(RELEASE_PIN["manifest_text"].encode("utf-8"), descriptor)
        except RelReleaseError as error:
            problems.append(error.code)
    return problems


def sdk_release_command(descriptor: dict) -> list:
    """The exact, hash-pinned install command for the pinned wheel (shown to the user; run only with the opt-in)."""
    return [sys.executable, "-m", "pip", "install", "--no-deps", "--require-hashes", "--only-binary=:all:", "-r", "requirements-atalla-sdk.txt"]


def sdk_release_requirement(descriptor: dict) -> str:
    return f"{descriptor['wheel']['url']} --hash=sha256:{descriptor['wheel']['sha256']}"


def _blocked(code: str, reason: str, next_action: str, **extra) -> dict:
    return {"ok": False, "code": code, "problem": sanitize(reason), "next_action": next_action, **extra}


def sdk_release_identity() -> dict:
    """Is the installed ``atalla-ai`` exactly the pinned release? Reads files only; imports nothing from the SDK."""
    descriptor = RELEASE_PIN["descriptor"]
    if not REL_PACKAGING_OK:
        return _blocked("PACKAGING_MISSING", "the 'packaging' library is not importable in this interpreter, so the release cannot be verified",
                        "Use molab's managed Python 3.13 environment (it ships 'packaging'); nothing was installed.")
    problems = release_pin_problems()
    if problems:
        return _blocked("RELEASE_DESCRIPTOR_INVALID", "the pinned release descriptor is invalid: " + ", ".join(problems),
                        "Re-download the notebook; this copy has a broken release pin.")
    checked = rel_verify_installed(descriptor, manifest_verified=True)
    base = {"mode": "release-wheel", "tag": descriptor["tag"], "expected_commit": descriptor["commit"], "version": descriptor["version"],
            "wheel_sha256": descriptor["wheel"]["sha256"], "installed_version": checked.get("installed_version")}
    if checked["verified"]:
        return {**base, "ok": True, "code": None, "problem": None, "artifact_verified": True, "commit_verified": True,
                "commit_source": "pinned release mapping (descriptor + manifest), not the wheel", "build_attestation_checked": False}
    first = checked["problems"][0] if checked["problems"] else "UNKNOWN"
    return {**base, "ok": False, "code": first.split(":")[0], "problem": ", ".join(checked["problems"]), "checked": checked}


def install_release_sdk(output_root: Path, allow_install: bool) -> dict:
    """Install ONLY the pinned, verified release wheel into this interpreter, in place and without dependencies.

    Order: verify descriptor -> download wheel (official host, size capped) -> verify sha256/size/RECORD/members against the pin -> check every
    requirement of the wheel against what is ALREADY installed (nothing is resolved or upgraded) -> pip install --no-deps --require-hashes of
    the verified local file -> check that exactly one distribution was added and no other changed. Nothing here edits sys.path, creates an
    environment, uses --target or deletes anything from sys.modules."""
    descriptor = RELEASE_PIN["descriptor"]
    record = {"attempted": False, "ok": False, "code": None, "reason": None, "exit_code": None, "stderr": "", "command": None,
              "added": [], "changed": [], "requirements": None}
    if not allow_install:
        return {**record, "code": "INSTALL_NOT_ALLOWED", "reason": "installation was not requested"}
    work = Path(output_root) / "sdk-release"
    work.mkdir(parents=True, exist_ok=True)
    try:
        wheel_path, wheel, _ = rel_download_and_verify(descriptor, work, fetch=rel_fetch_bytes)
    except RelReleaseError as error:
        return {**record, "code": "SDK_DOWNLOAD_OR_VERIFY_FAILED", "reason": f"{error.code}: {error.message}"}
    before = rel_installed_versions()
    requirements = rel_check_requirements(wheel["requires_dist"], before)
    record["requirements"] = requirements
    if not requirements["ok"]:
        return {**record, "code": "SDK_REQUIREMENTS_UNMET",
                "reason": "the wheel's requirements are not all met by this environment, and nothing is changed to meet them: "
                          + "; ".join((requirements["missing"] + requirements["conflicts"] + requirements["unknown"])[:4])}
    requirements_file = work / "requirements-atalla-sdk.txt"
    command = rel_install_command(wheel_path, wheel["sha256"], requirements_file)
    record.update({"attempted": True, "command": ["python", "-m", "pip", "install", "--no-deps", "--require-hashes", "--only-binary=:all:",
                                                  "-r", "requirements-atalla-sdk.txt"]})
    done = run_command(command, timeout=600)
    record.update({"exit_code": done["code"], "stderr": sanitize(done["stderr"][-600:])})
    importlib.invalidate_caches()
    after = rel_installed_versions()
    added = sorted(set(after) - set(before))
    changed = sorted(name for name in before if after.get(name) != before[name])
    record.update({"added": added, "changed": changed})
    if done["code"] != 0:
        return {**record, "code": "SDK_INSTALL_FAILED", "reason": "pip did not install the verified wheel (exit code recorded)",
                "dirty": bool(added or changed)}
    if added != ["atalla-ai"] or changed:
        return {**record, "code": "SDK_INSTALL_DIRTY", "dirty": True,
                "reason": f"expected exactly atalla-ai to be added; added {added}, changed {changed}. Nothing was rolled back."}
    return {**record, "ok": True}


def require_sdk(ev: "Evidence", output_root: Path, allow_install=None):
    """Return the verified ``atalla`` module, or record WHY it is unavailable and raise ``SystemExit(2)`` AFTER the evidence ZIP exists.

    ``allow_install`` is the visible opt-in from the notebook's setup cell (``ALLOW_SDK_INSTALL``); ``ATALLA_ALLOW_INSTALL=1`` also counts. Without it
    nothing is installed and the result says exactly what to do next. A developer who sets ``ATALLA_SDK_REF`` or ``ATALLA_STRICT_PROVENANCE=1`` gets
    the older strict VCS-commit verification instead.
    """
    descriptor = RELEASE_PIN["descriptor"]
    override = "ATALLA_SDK_REF" in os.environ or os.environ.get("ATALLA_STRICT_PROVENANCE") == "1"
    if override and os.environ.get("ATALLA_DEVELOPER_MODE") == "1":
        return require_sdk_vcs(ev, output_root)  # developer/CI only: strict VCS-commit verification, never part of a molab run
    expected = os.environ.get("ATALLA_EXPECTED_SDK_COMMIT")
    allowed = bool(allow_install) or os.environ.get("ATALLA_ALLOW_INSTALL") == "1"
    install = None
    if override:
        identity = _blocked("SDK_OVERRIDE_REJECTED", "ATALLA_SDK_REF / ATALLA_STRICT_PROVENANCE select the developer VCS mode, which a molab run does not use",
                            "Unset ATALLA_SDK_REF and ATALLA_STRICT_PROVENANCE and run again. Nothing was installed or changed.", expected_commit=descriptor["commit"], mode="release-wheel")
    elif expected and expected.strip().lower() != descriptor["commit"]:
        identity = _blocked("SDK_OVERRIDE_INCOMPATIBLE", "ATALLA_EXPECTED_SDK_COMMIT names a different commit than this notebook set's pinned release",
                            "Unset ATALLA_EXPECTED_SDK_COMMIT, or use the notebook set that pins that commit. Nothing was installed or changed.", expected_commit=descriptor["commit"], mode="release-wheel")
    else:
        identity = sdk_release_identity()
    if not identity["ok"]:
        stale = "atalla" in sys.modules
        if identity["code"] in ("PACKAGING_MISSING", "RELEASE_DESCRIPTOR_INVALID", "SDK_OVERRIDE_REJECTED", "SDK_OVERRIDE_INCOMPATIBLE"):
            pass  # cannot verify anything: never install
        elif identity["code"] == "SDK_NOT_INSTALLED":
            if not allowed:
                identity = {**identity, "next_action": ("Set ALLOW_SDK_INSTALL = True in the setup cell (or ATALLA_ALLOW_INSTALL=1) and run again. It "
                                                         "adds ONLY atalla-ai (no dependencies) after verifying the wheel against the pinned hash. "
                                                         "Or add this URL in molab's Packages panel: " + descriptor["wheel"]["url"]
                                                         + " , then run again; the notebook verifies the sha256 " + descriptor["wheel"]["sha256"] + " itself.")}
            elif stale:
                identity = {**identity, "code": "SDK_LOADED_STALE", "next_action": "A module named atalla is already loaded in this session. Restart the session and run again."}
            else:
                install = install_release_sdk(output_root, True)
                if install["ok"]:
                    identity = sdk_release_identity()
                else:
                    identity = _blocked(install["code"], install["reason"], "Read the reason above. Nothing was forced.", expected_commit=descriptor["commit"],
                                        mode="release-wheel")
        else:
            identity = {**identity, "next_action": ("A different or altered atalla-ai is installed. This notebook never replaces an installed SDK. "
                                                     "Start a fresh managed session, or upgrade deliberately through the Packages panel to " + descriptor["wheel"]["url"]
                                                     + " and run again.")}
    module = None
    if identity["ok"]:
        try:
            module = importlib.import_module("atalla")
            if getattr(module, "__version__", None) != descriptor["version"]:
                identity = _blocked("SDK_VERSION_MISMATCH", f"module version {getattr(module, '__version__', None)!r} != {descriptor['version']!r}",
                                    "Restart the session.", expected_commit=descriptor["commit"], mode="release-wheel")
                module = None
        except Exception as exc:  # operation boundary: report, do not hide
            identity = _blocked("SDK_IMPORT_FAILED", f"import failed: {type(exc).__name__}: {exc}", "Restart the session; if it persists, report the evidence ZIP.",
                                expected_commit=descriptor["commit"], mode="release-wheel")
            module = None
    keep = {k: v for k, v in identity.items() if k not in ("ok", "checked", "next_action")}
    ev.set_sdk(keep | {"verified": identity["ok"], "release_verified": bool(identity["ok"]), "install_attempted": bool(install and install["attempted"])})
    ev.data["extra"]["sdk_release"] = rel_provenance_record(descriptor, None, identity["ok"], identity.get("checked"), (install or {}).get("requirements"),
                                                            install)
    ev.data["extra"]["sdk_release"]["wheel_download"] = ({"status": "DONE" if install and install.get("ok") else "FAILED", "reason": None} if install and install.get("attempted")
                                                         else {"status": "NOT_RUN", "reason": "an installed artifact was verified (or no install was requested); no wheel was downloaded"})
    ev.data["extra"]["sdk_release"]["installed_artifact_verified"] = bool(identity["ok"])
    if module is not None:
        return module
    ev.data["errors"].append({"where": "sdk-bootstrap", "type": "DependencyBlocked", "code": identity["code"], "message": sanitize(identity["problem"] or "unknown"),
                              "next_action": sanitize(identity.get("next_action", "")), "release": {"tag": descriptor["tag"], "wheel": descriptor["wheel"]["filename"],
                                                                                                        "wheel_sha256": descriptor["wheel"]["sha256"]},
                              "install_attempted": bool(install and install["attempted"]),
                              "install_exit_code": (install or {}).get("exit_code"), "install_stderr": (install or {}).get("stderr", ""),
                              "command": (install or {}).get("command") or sdk_release_command(descriptor)[:1] + ["-m", "pip", "install", "--no-deps",
                                                                                                                    "--require-hashes", "--only-binary=:all:",
                                                                                                                    "-r", "requirements-atalla-sdk.txt"],
                              "requirement_line": sdk_release_requirement(descriptor)})
    ev.check("atalla-ai SDK is importable and verified", False, problem=identity["problem"], code=identity["code"])
    ev.finalize(status="DEPENDENCY_BLOCKED")
    ev.write()
    print(ev.summary())
    print(f"DEPENDENCY_BLOCKED [{identity['code']}]: {identity['problem']}")
    print("NEXT ACTION:", identity.get("next_action", "see the evidence"))
    print("The evidence ZIP was written and can be downloaded:", ev.archive_path)
    raise SystemExit(2)
