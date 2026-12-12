import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell(hide_code=True)
def _():
    import marimo as mo

    mo.md(
        r"""
        # 10 - Deduplication and privacy (CPU checks, marimo notebook on Python 3.13)

        * Exact duplicates: the SDK's first-occurrence rule is compared with an independent pure-Python
          reference that uses full-value equality (never a hash), including NaN, -0.0, null and Unicode.
        * Near duplicates: the SDK's MinHash/LSH finder is **lexical** (word shingles), not semantic.
          Its pairs are verified against an exact all-pairs Jaccard reference.
        * PII: pattern-based candidates only. Positive, negative and *documented-limitation* cases are
          checked. Nothing here anonymizes data. Sensitive-looking values are synthetic and never printed.

        > **CPU only.** This notebook installs nothing and starts no GPU process. Everything is lost when the session
        > ends: download the evidence ZIP from the last cell before closing it.
        """
    )
    return (mo,)


@app.cell
def _():
    import importlib.metadata
    import json
    import os
    import platform
    import re
    import shutil
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    import zipfile
    import textwrap
    import base64
    import datetime
    import hashlib
    import inspect
    import traceback
    return (Path, base64, datetime, hashlib, importlib, inspect, json, os, platform, re, shutil, subprocess, sys, traceback, zipfile)


@app.cell
def _(Path, base64, datetime, hashlib, importlib, inspect, json, os, platform, re, shutil, subprocess, sys, traceback, zipfile):
    class NotebookExit(RuntimeError):
        """marimo-safe replacement for SystemExit; an int first argument is the intended exit code."""


    NOTEBOOK = "10-deduplication-and-privacy"

    # ## Shared prelude (identical in notebooks 09-15)
    #
    # Definitions only. Importing or pasting this block installs nothing and touches no GPU.
    # It provides: output-directory confinement, a sanitizer, an evidence writer, and the
    # `atalla-ai` bootstrap that fails with `DEPENDENCY_BLOCKED` instead of a bare ImportError.

    pass  # provided by the imports cell
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    import importlib.machinery as _importlib_machinery
    import importlib.metadata as _importlib_metadata
    import importlib.util as _importlib_util
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    pass  # provided by the imports cell

    EVIDENCE_SCHEMA = "atalla.notebook-evidence/1"
    SDK_DISTRIBUTION = "atalla-ai"
    SDK_REPOSITORY_URL = "https://github.com/Atalla-AI/atalla"
    SDK_PIN = "26f7e9172844ff5e0d1cfe4764f0f7772b4d5ac7"  # immutable commit this notebook set was validated against
    SDK_MIN_VERSION = "0.1.0a1"
    STATUSES = (
        "PASS", "CPU_ONLY", "GPU_VALIDATED", "DEPENDENCY_BLOCKED", "GPU_UNAVAILABLE", "FAILED",
        "INCOMPATIBLE", "PLATFORM_BLOCKED", "NOT_RUN", "PAYLOAD_READY", "EMULATOR_VALIDATED",
        "PAYLOAD_FIXTURE_ONLY",
    )
    MAX_EVIDENCE_ENTRY_BYTES = 8 * 1024 * 1024

    _FORBIDDEN_ROOTS = ("/etc", "/usr", "/bin", "/sbin", "/lib", "/lib64", "/boot", "/proc", "/sys",
                        "/dev", "/root")


    def utc_now() -> str:
        return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


    def sha256_bytes(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()


    def sha256_file(path) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()


    def canonical_json(value) -> bytes:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                          default=str).encode()


    # --- sanitizer: applied to everything that is written into published evidence ----------------
    _SANITIZERS = [
        (re.compile(r"(?i)\b(?:bearer|authorization|api[_-]?key|token|secret|password)\b[\s:=\"']+"
                    r"[A-Za-z0-9._~+/=-]{6,}"), "<credential>"),
        (re.compile(r"\b(?:gh[pousr]_|github_pat_|hf_|sk-|pk_|AKIA|AIza|xox[abp]-)[A-Za-z0-9_-]{8,}"),
         "<token>"),
        (re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s\"'<>)]+"), "<url>"),
        (re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"),
         "<uuid>"),
        (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "<email>"),
        (re.compile(r"(?<![\w.])(?:/home|/Users|/media|/mnt|/root|/marimo|/tmp|/var|/opt|/workspace"
                    r"|/content)(?:/[^\s\"':,;)\]]*)*"), "<path>"),
        (re.compile(r"(?<![\w.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)"
                    r"(?![\w.])"), "<ip>"),
    ]
    _SECRET_KEYS = re.compile(r"(?i)(token|secret|password|passwd|credential|api[_-]?key|authorization)")


    def sanitize(value):
        """Return ``value`` with tokens, URLs, UUIDs, e-mails, home paths and IPs removed."""
        if isinstance(value, str):
            for pattern, replacement in _SANITIZERS:
                value = pattern.sub(replacement, value)
            return value
        if isinstance(value, dict):
            return {str(k): ("<redacted>" if _SECRET_KEYS.search(str(k)) and isinstance(v, str)
                             else sanitize(v)) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [sanitize(v) for v in value]
        return value


    # --- output directory --------------------------------------------------------------------------
    def resolve_output_root() -> Path:
        """Honor ATALLA_OUTPUT_DIR (default ./atalla-output); refuse traversal and system folders."""
        raw = os.environ.get("ATALLA_OUTPUT_DIR", "atalla-output")
        if ".." in Path(raw).parts:
            raise NotebookExit("ATALLA_OUTPUT_DIR must not contain '..'")
        root = Path(raw).expanduser().resolve()
        if root == Path("/") or any(root == Path(f) or Path(f) in root.parents for f in _FORBIDDEN_ROOTS):
            raise NotebookExit(f"refusing to write evidence under system folder {root}")
        root.mkdir(parents=True, exist_ok=True)
        return root


    def safe_join(base: Path, *parts: str) -> Path:
        """``base/parts`` resolved; it must stay inside ``base`` (symlinks followed)."""
        base = Path(base).resolve()
        target = base.joinpath(*parts).resolve()
        if target != base and base not in target.parents:
            raise ValueError(f"path escapes {base.name}: {'/'.join(parts)}")
        return target


    def prepare_output(notebook: str, root: Path | None = None) -> tuple[Path, Path]:
        """Return ``(out_dir, work_dir)``; ``work`` is recreated, final evidence files are overwritten."""
        root = root or resolve_output_root()
        out = root / notebook
        if out.is_symlink():
            raise NotebookExit(f"{out.name} is a symlink; refusing to use it")
        out.mkdir(parents=True, exist_ok=True)
        out = safe_join(root, notebook)
        work = safe_join(out, "work")
        if work.exists():
            shutil.rmtree(work)
        work.mkdir()
        (out / "private").mkdir(exist_ok=True)
        return out, work


    # --- environment ------------------------------------------------------------------------------
    def package_versions(names) -> dict:
        found = {}
        for name in names:
            try:
                found[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                found[name] = None
        return found


    def environment_info() -> dict:
        return {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "interpreter": Path(sys.executable).name,
            "platform": platform.system(),
            "machine": platform.machine(),
            "libc": " ".join(platform.libc_ver()),
            "cuda_visible_devices_set": "CUDA_VISIBLE_DEVICES" in os.environ,
        }


    def run_command(args, timeout=120, env=None, cwd=None) -> dict:
        """Run a child process without a shell. Never raises for a non-zero exit."""
        try:
            done = subprocess.run([str(a) for a in args], capture_output=True, text=True,
                                  timeout=timeout, env=env, cwd=cwd, check=False)
            return {"code": done.returncode, "stdout": done.stdout, "stderr": done.stderr}
        except subprocess.TimeoutExpired as error:
            return {"code": None, "stdout": error.stdout or "", "stderr": f"timeout after {timeout}s"}
        except OSError as error:
            return {"code": None, "stdout": "", "stderr": f"{type(error).__name__}: {error}"}


    def gpu_info() -> dict:
        """Describe the GPU through nvidia-smi. Does not initialize CUDA in this process."""
        done = run_command(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total",
                            "--format=csv,noheader"], timeout=15)
        if done["code"] != 0 or not done["stdout"].strip():
            return {"available": False, "reason": sanitize((done["stderr"] or "no output").strip()[:200])}
        name, driver, capability, memory = [p.strip() for p in done["stdout"].splitlines()[0].split(",")]
        return {"available": True, "name": name, "driver": driver, "compute_capability": capability,
                "memory": memory}


    def own_source_sha256():
        try:
            return sha256_file(__file__)  # absent when a notebook is pasted into molab cells
        except (NameError, OSError):
            return None


    # --- evidence -----------------------------------------------------------------------------------
    class Evidence:
        """Collects checks and artifacts, then writes a sanitized evidence.json and ZIP."""

        def __init__(self, notebook: str, scope: str, out: Path):
            self.notebook, self.out = notebook, out
            self.data = {
                "schema": EVIDENCE_SCHEMA, "notebook": notebook, "scope": scope,
                "started_utc": utc_now(), "ended_utc": None, "environment": environment_info(),
                "notebook_source_sha256": own_source_sha256(), "sdk": None,
                "backend": {"requested": "cpu", "actual": "cpu"}, "gpu": False, "status": "NOT_RUN",
                "checks": [], "skipped": [], "artifacts": [], "inputs": [], "errors": [], "notes": [],
                "limits": [], "extra": {},
            }
            self._private: list[str] = []
            self._zip_files: dict[str, Path] = {}
            self._names: dict[str, Path] = {}

        # recording -------------------------------------------------------------------------------
        def check(self, name: str, condition, **detail) -> bool:
            passed = bool(condition)
            text = json.dumps(detail, default=str, sort_keys=True)[:400] if detail else ""
            self.data["checks"].append({"name": name, "passed": passed, "detail": sanitize(text)})
            return passed

        def skip(self, name: str, reason: str) -> None:
            self.data["skipped"].append({"name": name, "reason": sanitize(reason)})

        def note(self, text: str) -> None:
            self.data["notes"].append(sanitize(text))

        def limit(self, text: str) -> None:
            self.data["limits"].append(sanitize(text))

        def error(self, where: str, exc: BaseException) -> None:
            """Public: type + sanitized message. Private log: the full traceback."""
            self.data["errors"].append({"where": where, "type": type(exc).__name__,
                                        "message": sanitize(str(exc))[:400]})
            self._private.append(f"[{utc_now()}] {where}\n" + "".join(
                traceback.format_exception(type(exc), exc, exc.__traceback__)))

        def guarded(self, where: str, function, *args, **kwargs):
            """Operation boundary: run ``function``; record failure and return None on exception."""
            try:
                return function(*args, **kwargs)
            except Exception as exc:
                self.error(where, exc)
                self.check(f"{where} completes", False, error=type(exc).__name__)
                return None

        def artifact(self, path, kind: str, rows=None, ship: bool = True) -> dict:
            path = Path(path)
            resolved = path.resolve()
            if path.is_symlink() or not resolved.is_file() or self.out.resolve() not in resolved.parents:
                raise ValueError(f"artifact {path.name!r} must be a regular file (not a symlink) inside the notebook output folder")
            if path.name in {"evidence.json", f"{self.notebook}-evidence.zip"}:
                raise ValueError(f"artifact name {path.name!r} is reserved for the evidence bundle")
            if self._names.setdefault(path.name, resolved) != resolved:
                raise ValueError(f"two different artifacts are both named {path.name!r}; they would overwrite each other")
            entry = {"name": path.name, "kind": kind, "bytes": path.stat().st_size,
                     "sha256": sha256_file(path), "rows": rows}
            self.data["artifacts"].append(entry)
            if ship and entry["bytes"] <= MAX_EVIDENCE_ENTRY_BYTES:
                self._zip_files[path.name] = path
            return entry

        def input(self, name: str, path, rows=None) -> dict:
            entry = {"name": name, "bytes": Path(path).stat().st_size, "sha256": sha256_file(path),
                     "rows": rows}
            self.data["inputs"].append(entry)
            return entry

        def set_sdk(self, sdk: dict) -> None:
            self.data["sdk"] = sdk

        def set_backend(self, requested: str, actual: str, gpu: bool = False) -> None:
            self.data["backend"] = {"requested": requested, "actual": actual}
            self.data["gpu"] = bool(gpu)

        # finishing -------------------------------------------------------------------------------
        def failed_checks(self) -> list[str]:
            return [c["name"] for c in self.data["checks"] if not c["passed"]]

        def finalize(self, success_status: str = "PASS", status: str | None = None) -> str:
            """Pick the status. Any failed check beats ``success_status``; no checks means NOT_RUN."""
            if status is None:
                if self.failed_checks():
                    status = "FAILED"
                elif not self.data["checks"]:
                    status = "NOT_RUN"
                else:
                    status = success_status
            if status not in STATUSES:
                raise ValueError(f"unknown status {status!r}")
            self.data["status"] = status
            return status

        def write(self) -> dict:
            data = self.data
            data["ended_utc"] = utc_now()
            data["counts"] = {"checks": len(data["checks"]),
                              "passed": sum(c["passed"] for c in data["checks"]),
                              "failed": len(self.failed_checks()), "skipped": len(data["skipped"])}
            body = sanitize(data)
            body["integrity"] = {
                "algorithm": "sha256 over canonical JSON of this document without 'integrity'",
                "evidence_body_sha256": sha256_bytes(canonical_json(body)),
                "note": "Detects corruption only. It is not a signature.",
            }
            self.out.mkdir(parents=True, exist_ok=True)
            evidence_path = safe_join(self.out, "evidence.json")
            evidence_path.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n")
            archive = safe_join(self.out, f"{self.notebook}-evidence.zip")
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
                for name, path in [("evidence.json", evidence_path), *sorted(self._zip_files.items())]:
                    info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
                    info.compress_type = zipfile.ZIP_DEFLATED
                    bundle.writestr(info, Path(path).read_bytes())
            if self._private:
                (safe_join(self.out, "private") / f"{self.notebook}-private.log").write_text(
                    "\n".join(self._private))
            self.evidence_path, self.archive_path = evidence_path, archive
            return body

        def summary(self) -> str:
            counts = self.data.get("counts") or {}
            lines = [f"{self.notebook}: {self.data['status']}  (scope: {self.data['scope']})",
                     f"  checks passed {counts.get('passed')}/{counts.get('checks')}, "
                     f"skipped {counts.get('skipped')}"]
            lines += [f"  FAILED: {name}" for name in self.failed_checks()]
            lines += [f"  skipped: {s['name']} ({s['reason']})" for s in self.data["skipped"]]
            lines += [f"  evidence: {self.evidence_path.name} / {self.archive_path.name}"]
            return "\n".join(lines)


    # --- artifact integrity ----------------------------------------------------------------------
    def independent_verify(manifest_file: Path, root: Path, recorded: dict | None = None) -> list[str]:
        problems = []
        manifest = json.loads(Path(manifest_file).read_text())
        listed = set()
        for item in manifest.get("artifacts", []):
            relative = item.get("path")
            if not isinstance(relative, str) or relative.startswith("/") or ".." in Path(relative).parts:
                problems.append("unsafe artifact path")
                continue
            try:
                file = safe_join(root, relative)
            except ValueError:
                problems.append("artifact path escapes the root")
                continue
            listed.add(relative)
            if not file.is_file():
                problems.append(f"missing: {relative}")
                continue
            digest = sha256_file(file)
            if digest != item.get("sha256"):
                problems.append(f"manifest hash mismatch: {relative}")
            if file.stat().st_size != item.get("bytes"):
                problems.append(f"size mismatch: {relative}")
            if recorded is not None and relative in recorded and recorded[relative] != digest:
                problems.append(f"recorded hash mismatch: {relative}")
        if recorded is not None:
            problems += [f"not in manifest: {name}" for name in recorded if name not in listed]
        return problems


    # --- atalla-ai bootstrap -------------------------------------------------------------------------
    def _version_tuple(text: str):
        match = re.match(r"(\d+)\.(\d+)\.(\d+)(?:(a|b|rc)(\d+))?", text)
        if not match:
            return (0, 0, 0, 0, 0)
        major, minor, micro, tag, number = match.groups()
        rank = {"a": 1, "b": 2, "rc": 3, None: 4}[tag]
        return (int(major), int(minor), int(micro), rank, int(number or 0))


    # Stable diagnostic codes for the SDK bootstrap (machine-readable; the text is for humans).
    SDK_CODES = ("PYTHON_UNSUPPORTED", "SDK_NOT_IMPORTABLE", "SDK_METADATA_MISSING", "SDK_SHADOWED",
                 "SDK_IMPORT_FAILED", "SDK_API_MISMATCH", "SDK_VERSION_MISMATCH", "SDK_REF_INVALID",
                 "SDK_PROVENANCE_MISMATCH", "SDK_PROVENANCE_UNKNOWN", "SDK_INSTALL_FAILED")
    SDK_REPO_ID = "github.com/atalla-ai/atalla"


    def requested_ref() -> tuple:
        """(reference, code, problem). An absent override selects the built-in pin; a bad one is never ignored."""
        if "ATALLA_SDK_REF" not in os.environ:
            return SDK_PIN, None, None
        raw = os.environ["ATALLA_SDK_REF"]
        if re.fullmatch(r"[0-9a-fA-F]{40}", raw):
            return raw.lower(), None, None
        return None, "SDK_REF_INVALID", ("ATALLA_SDK_REF must be exactly a full 40-character hexadecimal commit "
                                         "SHA (not a branch, tag, short SHA, blank value or path)")


    def _fail(code: str, problem: str, **extra) -> dict:
        return {"ok": False, "code": code, "problem": sanitize(problem), **extra}


    def _record_problems(distribution) -> tuple:
        """Compare installed ``atalla/`` files with the hashes in the wheel's RECORD (corruption/tamper check)."""
        problems, checked = [], 0
        for entry in distribution.files or []:
            parts = entry.parts
            if entry.hash is None or not parts or parts[0] != "atalla" or entry.suffix == ".pyc":
                continue
            try:
                data = Path(distribution.locate_file(entry)).read_bytes()
                digest = hashlib.new(entry.hash.mode, data).digest()
            except (OSError, ValueError):
                problems.append(f"unreadable or unhashable: {entry}")
                continue
            if base64.urlsafe_b64encode(digest).rstrip(b"=").decode() != entry.hash.value:
                problems.append(f"differs from RECORD: {entry}")
            checked += 1
        return problems, checked


    def _direct_url(distribution) -> dict:
        try:
            parsed = json.loads(distribution.read_text("direct_url.json") or "{}")
        except ValueError:
            return {"malformed": True}
        return parsed if isinstance(parsed, dict) else {"malformed": True}


    def _vcs_origin_ok(url: str) -> bool:
        text = str(url or "").lower().removeprefix("git+").removeprefix("https://").removesuffix(".git").rstrip("/")
        return text == SDK_REPO_ID


    def sdk_identity(expected: str | None = None, require_commit: bool = False) -> dict:
        """Decide whether the importable ``atalla`` is the ``atalla-ai`` distribution, WITHOUT running its code first.

        Order matters: (1) locate the package without importing it, (2) match that file against the installed
        distribution's RECORD and hashes, (3) only then import it and check the real API.
        Levels reported under ``provenance``: api_compatible, version_verified, origin_verified, record_verified,
        commit_verified. ``artifact_verified`` is always False: there is no approved build record to check against.
        ``require_commit`` (strict mode, or an explicit ATALLA_SDK_REF) also demands a matching VCS commit.
        Hashes and metadata are local evidence of consistency, not authentication.
        """
        expected = expected or SDK_PIN
        base = {"expected_commit": expected}
        if sys.version_info[:2] != (3, 13):
            return _fail("PYTHON_UNSUPPORTED", f"Python 3.13 is required, found {platform.python_version()}", **base)
        try:
            spec = importlib.machinery.PathFinder.find_spec("atalla", sys.path)
        except (ImportError, ValueError):
            spec = None
        if spec is None:
            return _fail("SDK_NOT_IMPORTABLE", "the 'atalla' package is not importable", **base)
        if not spec.origin or spec.origin in ("namespace", "built-in") or spec.has_location is False:
            return _fail("SDK_SHADOWED", "'atalla' resolves to a namespace package without __init__.py "
                                         "(not the atalla-ai distribution)", **base)
        origin = Path(spec.origin).resolve()
        loaded = sys.modules.get("atalla")
        if loaded is not None and Path(getattr(loaded, "__file__", None) or "/nonexistent").resolve() != origin:
            return _fail("SDK_SHADOWED", "a different 'atalla' module is already imported in this process", **base)
        candidates = list(importlib.metadata.distributions(name=SDK_DISTRIBUTION))
        if not candidates:
            return _fail("SDK_METADATA_MISSING", f"an 'atalla' package is importable but no '{SDK_DISTRIBUTION}' "
                                                 f"distribution metadata exists (possibly an unrelated project)", **base)
        if len({c.version for c in candidates}) > 1:
            return _fail("SDK_PROVENANCE_MISMATCH", "conflicting duplicate atalla-ai metadata "
                         f"({sorted({c.version for c in candidates})})", **base)
        owner = None
        for candidate in candidates:
            recorded = [e for e in (candidate.files or []) if e.parts == ("atalla", "__init__.py")]
            if recorded and Path(candidate.locate_file(recorded[0])).resolve() == origin:
                owner = candidate
                break
        if owner is None:
            has_record = any(c.files for c in candidates)
            if has_record and not any((e.parts == ("atalla", "__init__.py")) for c in candidates for e in (c.files or [])):
                return _fail("SDK_PROVENANCE_UNKNOWN", "metadata does not list atalla/__init__.py "
                             "(unsupported layout, for example an editable install)", **base)
            return _fail("SDK_SHADOWED", "the importable 'atalla' is not the file recorded by the installed "
                                         f"'{SDK_DISTRIBUTION}' metadata; it was not imported", **base)
        direct = _direct_url(owner)
        if direct.get("malformed") or (direct.get("dir_info") or {}).get("editable"):
            return _fail("SDK_PROVENANCE_UNKNOWN", "editable or malformed installation records are not supported",
                         **base)
        record_problems, record_checked = _record_problems(owner)
        if record_problems or record_checked == 0:
            return _fail("SDK_PROVENANCE_MISMATCH", "installed files do not match the distribution RECORD: "
                         + ("; ".join(record_problems[:3]) or "nothing could be checked"), **base)
        vcs = direct.get("vcs_info") or {}
        commit = vcs.get("commit_id") if isinstance(vcs.get("commit_id"), str) else None
        origin_ok = _vcs_origin_ok(direct.get("url")) if direct.get("url") and vcs.get("vcs") == "git" else None
        commit_ok = bool(commit) and commit.lower() == expected and origin_ok is True
        provenance = {"api_compatible": False, "version_verified": False, "origin_verified": True,
                      "record_verified": True, "commit_verified": commit_ok, "artifact_verified": False,
                      "record_files_checked": record_checked, "vcs_origin_ok": origin_ok,
                      "mode": "strict" if require_commit else "compatibility"}
        version = owner.version
        result = {**base, "distribution": SDK_DISTRIBUTION, "version": version, "commit": commit,
                  "pin": SDK_PIN, "pin_matches": (commit == SDK_PIN) if commit else None,
                  "install_kind": "pinned-vcs-install" if commit else "wheel-or-other",
                  "provenance": provenance}
        if require_commit and not commit_ok:
            known = commit is not None or origin_ok is False
            return {**result, "ok": False, "code": "SDK_PROVENANCE_MISMATCH" if known else "SDK_PROVENANCE_UNKNOWN",
                    "problem": ("installed SDK commit/origin does not match the requested immutable commit"
                                if known else "the installed SDK has no verifiable VCS commit record; "
                                              "a requested or strict pin cannot be confirmed")}
        try:
            atalla = importlib.import_module("atalla")  # safe now: this file is the verified distribution's own
            from atalla.quality.assess import assess  # noqa: PLC0415 (verifies the real API)
        except Exception as exc:  # operation boundary: report, do not hide
            return {**result, "ok": False, "code": "SDK_IMPORT_FAILED",
                    "problem": sanitize(f"import failed: {type(exc).__name__}: {exc}")}
        if Path(atalla.__file__).resolve() != origin:
            return {**result, "ok": False, "code": "SDK_SHADOWED", "problem": "imported module is not the verified file"}
        parameters = list(inspect.signature(assess).parameters) if callable(assess) else None
        provenance["api_compatible"] = parameters == ["path", "label_column", "text_column"]
        if not provenance["api_compatible"]:
            return {**result, "ok": False, "code": "SDK_API_MISMATCH", "problem": f"assess() signature is {parameters}"}
        module_version = getattr(atalla, "__version__", None)
        if module_version != version:
            return {**result, "ok": False, "code": "SDK_VERSION_MISMATCH",
                    "problem": f"module version {module_version!r} != metadata {version!r}"}
        if _version_tuple(version) < _version_tuple(SDK_MIN_VERSION):
            return {**result, "ok": False, "code": "SDK_VERSION_MISMATCH",
                    "problem": f"version {version} is older than {SDK_MIN_VERSION}"}
        provenance["version_verified"] = True
        return {**result, "ok": True, "code": None, "problem": None, "assess_parameters": parameters,
                "package_dir": origin.parent.name}


    def _blocked_message(reason: str, code: str, command: list[str] | None = None, reference: str = "") -> str:
        lines = [f"DEPENDENCY_BLOCKED [{code}]: {reason}"]
        if command:
            lines.append("Reproduce / fix with:  " + " ".join(command))
        lines.append("Or set ATALLA_ALLOW_INSTALL=1 (optionally ATALLA_SDK_REF=<40-hex commit>) to let "
                     "this notebook install the pinned SDK into an isolated folder; no global install is made.")
        return "\n".join(lines)


    def _remove_tree(path: Path, root: Path) -> None:
        """Delete a directory this module created, never through a symlink and never outside ``root``."""
        if path.is_symlink() or not path.exists():
            if path.is_symlink():
                path.unlink()
            return
        if root.resolve() not in path.resolve().parents:
            raise ValueError("refusing to delete outside the output folder")
        shutil.rmtree(path)


    def install_pinned_sdk(target_root: Path, reference: str) -> dict:
        """Opt-in only. ``reference`` is an already validated full commit SHA. Stages, then swaps into place."""
        if not re.fullmatch(r"[0-9a-f]{40}", reference or ""):
            return {"ok": False, "code": "SDK_REF_INVALID", "reason": "internal: a validated 40-hex commit is required",
                    "command": [], "exit_code": None, "stderr": ""}
        base = safe_join(target_root, "_sdk")
        base.mkdir(parents=True, exist_ok=True)
        final = base / reference  # reference is validated lowercase hex, so this cannot leave ``base``
        staging = base / f".staging-{reference[:12]}-{os.getpid()}"
        _remove_tree(staging, base)
        command = [sys.executable, "-m", "pip", "install", "--target", str(staging), "--no-input",
                   "--disable-pip-version-check", f"{SDK_DISTRIBUTION} @ git+{SDK_REPOSITORY_URL}@{reference}"]
        done = run_command(command, timeout=900)
        shown = ["python", "-m", "pip", "install", "--target", "<isolated-folder>", "--no-input",
                 f"{SDK_DISTRIBUTION} @ git+{SDK_REPOSITORY_URL}@{reference}"]
        result = {"ok": False, "command": shown, "exit_code": done["code"], "code": None, "reason": None,
                  "stderr": sanitize(done["stderr"][-600:])}
        if done["code"] != 0:
            _remove_tree(staging, base)
            return {**result, "code": "SDK_INSTALL_FAILED", "reason": "pip could not install the requested SDK commit"}
        _remove_tree(final, base)  # a stale folder from an earlier run is never trusted or reused
        staging.rename(final)
        path = str(final)
        if path not in sys.path:
            sys.path.insert(0, path)
        parts = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p != path]
        os.environ["PYTHONPATH"] = os.pathsep.join([path, *parts])
        importlib.invalidate_caches()
        for name in [m for m in sys.modules if m == "atalla" or m.startswith("atalla.")]:
            del sys.modules[name]
        return {**result, "ok": True, "target": final}


    def require_sdk(ev: Evidence, output_root: Path):
        """Return the verified ``atalla`` module, or write DEPENDENCY_BLOCKED evidence and stop (exit code 2)."""
        reference, code, problem = requested_ref()  # validated FIRST: no import, no install on a bad request
        explicit = "ATALLA_SDK_REF" in os.environ
        strict = os.environ.get("ATALLA_STRICT_PROVENANCE") == "1" or explicit
        install = None
        if code:
            identity = {"ok": False, "code": code, "problem": problem, "expected_commit": None}
        else:
            identity = sdk_identity(reference, require_commit=strict)
            if not identity["ok"] and os.environ.get("ATALLA_ALLOW_INSTALL") == "1":
                install = install_pinned_sdk(output_root, reference)
                if install["ok"]:  # the installed result must itself pass strict, commit-verified identity
                    identity = sdk_identity(reference, require_commit=True)
                else:
                    identity = {"ok": False, "code": install["code"], "problem": install["reason"],
                                "expected_commit": reference}
        keep = {k: v for k, v in identity.items() if k != "ok"}
        ev.set_sdk(keep | {"verified": identity["ok"],
                           "release_verified": bool(identity["ok"] and identity.get("provenance", {}).get("commit_verified"))})
        if identity["ok"]:
            return importlib.import_module("atalla")
        pinned = reference or SDK_PIN
        command = (install or {}).get("command") or [
            "python3.13", "-m", "pip", "install", "--target", "<folder>",
            f"{SDK_DISTRIBUTION} @ git+{SDK_REPOSITORY_URL}@{pinned}"]
        ev.data["errors"].append({"where": "sdk-bootstrap", "type": "DependencyBlocked", "code": identity["code"],
                                  "message": sanitize(identity["problem"] or "unknown"),
                                  "install_exit_code": (install or {}).get("exit_code"),
                                  "install_stderr": (install or {}).get("stderr", ""), "command": command})
        ev.check("atalla-ai SDK is importable and verified", False, problem=identity["problem"], code=identity["code"])
        ev.finalize(status="DEPENDENCY_BLOCKED")
        ev.write()
        print(ev.summary())
        print(_blocked_message(identity["problem"] or "unknown", identity["code"],
                               None if code else command, pinned))
        raise NotebookExit(2)


    os.environ.setdefault("ATALLA_CPU_ONLY", "1")
    OUTPUT_ROOT = resolve_output_root()
    OUT, WORK = prepare_output(NOTEBOOK, OUTPUT_ROOT)
    ev = Evidence(NOTEBOOK, "cpu: exact/near deduplication and PII candidates vs independent references", OUT)
    ev.set_backend("cpu", "cpu", gpu=False)
    atalla = require_sdk(ev, OUTPUT_ROOT)

    import math
    import random

    import polars as pl

    from atalla import Dataset, Pipeline
    from atalla.ai import similarity
    from atalla.security import redaction
    from atalla.transforms import tabular
    from atalla.transforms.tabular import ROW_ID

    # ## A. Exact duplicates vs an independent reference


    def canon(value):
        """Full-value identity: NaN equals NaN, -0.0 equals 0.0, null equals null, text is exact."""
        if value is None:
            return ("null",)
        if isinstance(value, float):
            return ("nan",) if math.isnan(value) else ("num", value + 0.0)
        return (type(value).__name__, value)


    def reference_first_occurrence(records, columns):
        seen, kept, dropped = {}, [], []
        for index, record in enumerate(records):
            key = tuple(canon(record[c]) for c in columns)
            if key in seen:
                dropped.append(index)
            else:
                seen[key] = index
                kept.append(index)
        return kept, dropped


    edge_records = [
        {"x": 0.0, "s": "é"}, {"x": -0.0, "s": "é"}, {"x": float("nan"), "s": "a"},
        {"x": float("nan"), "s": "a"}, {"x": None, "s": None}, {"x": None, "s": None},
        {"x": 1.0, "s": "b"}, {"x": 1.0, "s": "b"}, {"x": 1.0, "s": "B"},
    ]
    rng = random.Random(1212)
    pool_x = [0.0, -0.0, float("nan"), None, 1.5, 2.5]
    pool_s = ["a", "A", "é", "é", None, "", " ", "你好"]
    big_records = [{"x": rng.choice(pool_x), "s": rng.choice(pool_s)} for _ in range(3000)]

    for label, records in (("edge", edge_records), ("random-3000", big_records)):
        frame = pl.DataFrame(records, schema={"x": pl.Float64, "s": pl.String}).with_row_index(ROW_ID)
        for columns in (["x"], ["s"], ["x", "s"]):
            kept, dropped = tabular.dedupe_exact(frame, columns)
            ref_kept, ref_dropped = reference_first_occurrence(records, columns)
            ev.check(f"exact dedupe {label} {columns}: kept ids == reference (stable first occurrence)",
                     kept[ROW_ID].to_list() == ref_kept, kept=kept.height, reference=len(ref_kept))
            ev.check(f"exact dedupe {label} {columns}: rejected ids == reference",
                     dropped[ROW_ID].to_list() == ref_dropped)
            sample_kept = {tuple(canon(records[i][c]) for c in columns) for i in kept[ROW_ID].to_list()}
            ev.check(f"exact dedupe {label} {columns}: every kept key is distinct by full-value equality",
                     len(sample_kept) == kept.height)

    normalized = tabular.normalize_text(
        pl.DataFrame({"s": ["é", "é"]}).with_row_index(ROW_ID), ["s"], "NFC")
    kept_nfc, _ = tabular.dedupe_exact(normalized, ["s"])
    raw_kept, _ = tabular.dedupe_exact(pl.DataFrame({"s": ["é", "é"]}).with_row_index(ROW_ID), ["s"])
    ev.check("policy: exact dedupe is code-point exact; NFC normalization first makes them collide",
             raw_kept.height == 2 and kept_nfc.height == 1)

    # ## B. The same through a real pipeline (`Pipeline.remove_duplicates`) with rejection audit

    import json as _json

    workspace = WORK / "ws"
    workspace.mkdir()
    people = [{"ticket": i, **r} for i, r in enumerate(edge_records * 4)]
    data_path = workspace / "tickets.parquet"
    pl.DataFrame(people, schema={"ticket": pl.Int64, "x": pl.Float64, "s": pl.String}).write_parquet(data_path)
    ev.input("tickets.parquet", data_path, rows=len(people))

    pipeline = (Pipeline(engine="cpu", pipeline_id="nb10-exact")
                .load(Dataset.from_parquet(data_path)).remove_duplicates(["x", "s"])
                .export("deduped.parquet"))
    run_result = ev.guarded("pipeline execute", pipeline.execute, workspace)
    if run_result:
        kept_tickets = pl.read_parquet(workspace / "deduped.parquet")["ticket"].to_list()
        ref_kept, ref_dropped = reference_first_occurrence(people, ["x", "s"])
        ev.check("pipeline exact dedupe keeps exactly the reference rows, in order", kept_tickets == ref_kept)
        run_dir = workspace / "runs" / run_result["run_id"]
        rejections = [_json.loads(line) for line in (run_dir / "rejections.jsonl").read_text().splitlines()]
        ev.check("rejection records carry row id, node id and reason",
                 all({"row_id", "node_id", "reason"} <= set(r) for r in rejections)
                 and {r["reason"] for r in rejections} == {"exact_duplicate"})
        ev.check("kept + rejected row ids partition the input exactly",
                 sorted(kept_tickets + [r["row_id"] for r in rejections]) == list(range(len(people))))
        ev.check("report says which backend ran", run_result["backends"] == ["polars-cpu"], backends=run_result["backends"])

    # ## C. Near duplicates are lexical


    def shingles(text, size=3):
        words = re.findall(r"\w+", (text or "").lower())
        if not words:
            return set()
        return {" ".join(words[i:i + size]) for i in range(max(1, len(words) - size + 1))}


    def reference_pairs(texts, threshold):
        sets = [shingles(t) for t in texts]
        found = {}
        for a in range(len(texts)):
            for b in range(a + 1, len(texts)):
                if sets[a] and sets[b]:
                    score = len(sets[a] & sets[b]) / len(sets[a] | sets[b])
                    if score >= threshold:
                        found[(a, b)] = score
        return found


    rng = random.Random(77)
    words = [f"w{n}x" for n in range(500)]
    texts = []
    for _ in range(60):
        base_text = " ".join(rng.sample(words, 20))
        texts.append(base_text)
        if rng.random() < 0.4:
            texts.append(base_text + " extra")  # one appended word: Jaccard ~0.95
        if rng.random() < 0.2:
            swapped = base_text.split()
            swapped[3] = "changed"
            texts.append(" ".join(swapped))  # one replaced word: Jaccard ~0.67
    texts += [None, "", "   ", "the quick brown fox jumps over the lazy dog today"]
    texts += ["how do i reset my password", "i forgot my login credentials please help"]
    sdk_pairs = {(a, b): s for a, b, s in similarity.near_pairs(texts, 0.8)}
    ref_pairs = reference_pairs(texts, 0.8)
    ev.check("every SDK near pair is a true pair (precision 1.0) with the exact Jaccard score",
             all(k in ref_pairs and abs(ref_pairs[k] - v) < 1e-12 for k, v in sdk_pairs.items()),
             sdk=len(sdk_pairs), reference=len(ref_pairs))
    strong = {k for k, v in ref_pairs.items() if v >= 0.9}
    ev.check("LSH finds every pair with Jaccard >= 0.9 on this fixture", strong <= set(sdk_pairs),
             strong=len(strong))
    ev.data["extra"]["near_recall_at_0.8"] = round(len(set(sdk_pairs) & set(ref_pairs)) / max(1, len(ref_pairs)), 4)
    paraphrase = (len(texts) - 2, len(texts) - 1)
    ev.check("a paraphrase is NOT matched: the finder is lexical, not semantic", paraphrase not in sdk_pairs)
    ev.check("null, empty and whitespace texts never pair",
             not any(texts[i] in (None, "", "   ") for pair in sdk_pairs for i in pair))

    # ## D. PII candidates: positives, negatives and documented limits

    CASES = [
        ("email", "write to jane.doe+tag@example.org now", ["EMAIL"], "positive"),
        ("phone intl", "call +1 415-555-0134 today", ["PHONE"], "positive"),
        ("ssn", "ssn 123-45-6789 on file", ["US_SSN"], "positive"),
        ("card luhn ok", "card 4111 1111 1111 1111 ok", ["CREDIT_CARD"], "positive"),
        ("ipv4", "host 192.168.1.20 down", ["IPV4"], "positive"),
        ("api key", "key sk-abcdefghijklmnop1234 leaked", ["API_KEY"], "positive"),
        ("order number", "order 12345 shipped", [], "negative"),
        ("card luhn bad", "card 4111 1111 1111 1112 ok", ["PHONE"], "known-false-positive"),  # not a card, but digit groups look like a phone
        ("clock time", "meeting at 10:30 sharp", [], "negative"),
        ("person + address", "Alice Johnson lives at 12 Main Street, Springfield", [], "limitation"),
        ("non-latin name", "Свяжитесь с Иваном", [], "limitation"),
        ("free-form secret", "the password is hunter2", [], "limitation"),
        ("version looks like ip", "build 10.2.3.4 deployed", ["IPV4"], "known-false-positive"),
    ]
    observed = {case_name: sorted({k for _, _, k in redaction.find(text)}) for case_name, text, _, _ in CASES}
    for case_name, text, expected_kinds, category in CASES:
        ev.check(f"pii {category}: {case_name}", observed[case_name] == expected_kinds, observed=observed[case_name])
    ev.data["extra"]["pii_case_categories"] = {c: sum(1 for x in CASES if x[3] == c) for c in
                                               ("positive", "negative", "limitation", "known-false-positive")}

    mask = redaction.Redactor("mask")
    masked = mask.redact("mail jane@example.org or 415-555-0134")
    ev.check("mask mode removes the original values", "jane@example.org" not in masked and "0134" not in masked)
    pseudo = redaction.Redactor("pseudonymize")
    token_text = pseudo.redact("jane@example.org wrote; jane@example.org again")
    ev.check("pseudonymize reuses one token per value and restores through the vault",
             token_text.count("<EMAIL_1>") == 2
             and redaction.restore(token_text, pseudo.vault) == "jane@example.org wrote; jane@example.org again")
    try:
        redaction.Redactor("hash")
        needs_key = False
    except ValueError:
        needs_key = True
    ev.check("hash mode refuses to run without a secret key", needs_key)
    hashed = redaction.Redactor("hash", b"nb10-test-key").redact("jane@example.org")
    ev.check("hash mode is deterministic and non-reversible-looking",
             hashed == redaction.Redactor("hash", b"nb10-test-key").redact("jane@example.org")
             and "jane" not in hashed and hashed != redaction.Redactor("hash", b"other").redact("jane@example.org"))

    pii_workspace = WORK / "pii"
    pii_workspace.mkdir()
    pii_rows = [{"ticket": 1, "text": "contact jane@example.org or 415-555-0134"},
                {"ticket": 2, "text": "no sensitive values here"},
                {"ticket": 3, "text": "Alice Johnson, 12 Main Street (a name and address: NOT detected)"},
                {"ticket": 4, "text": None}]
    pii_path = pii_workspace / "messages.parquet"
    pl.DataFrame(pii_rows, schema={"ticket": pl.Int64, "text": pl.String}).write_parquet(pii_path)
    pii_pipeline = (Pipeline(engine="cpu", pipeline_id="nb10-pii").load(Dataset.from_parquet(pii_path))
                    .detect_pii(["text"]).redact_pii(["text"], mode="mask").export("safe.parquet"))
    pii_result = ev.guarded("pii pipeline", pii_pipeline.execute, pii_workspace)
    if pii_result:
        safe = pl.read_parquet(pii_workspace / "safe.parquet")
        joined = " ".join(v for v in safe["text"].to_list() if v)
        ev.check("exported text contains no e-mail or phone", "jane@example.org" not in joined and "0134" not in joined)
        ev.check("PII candidates counted by the report", pii_result["pii_candidates"] == {"EMAIL": 2, "PHONE": 2},
                 found=pii_result["pii_candidates"])
        ev.note("The report counts candidates once per detect_pii/redact_pii node, so using both "
                "doubles the totals (1 e-mail + 1 phone -> 2 + 2). Counts are candidates, not records.")
        ev.check("undetected name and address pass through unchanged (documented limit)",
                 "Alice Johnson" in joined)
        ev.check("all retained ids are present and nulls stay null",
                 safe["ticket"].to_list() == [1, 2, 3, 4] and safe["text"][3] is None)
        ev.check("the SDK's own report states the output is not anonymized",
                 any("not anonymized" in line for line in pii_result["limitations"]))

    # ## Evidence

    ev.limit("Exact deduplication is code-point exact; normalize first if canonically equal text should merge.")
    ev.limit("Near-duplicate detection is lexical MinHash; paraphrases are not found.")
    ev.limit("PII detection is pattern based; names, addresses, non-Latin identifiers and free-form secrets "
             "are not detected, and some strings (version numbers) are false positives. Not anonymization.")
    ev.finalize("PASS")
    ev.write()
    print(ev.summary())
    return (NOTEBOOK, OUT, ev)


@app.cell
def _(NOTEBOOK, OUT, ev, mo):
    _zip = OUT / f"{NOTEBOOK}-evidence.zip"
    _data = ev.data
    _headline = (
        f"**{NOTEBOOK}: {_data['status']}** | checks {_data['counts']['passed']}/{_data['counts']['checks']}"
        f" | skipped {_data['counts']['skipped']} | GPU used: {_data['gpu']}"
    )
    _limits = "\n".join(f"- {_text}" for _text in _data["limits"]) or "- none recorded"
    _failed = ", ".join(ev.failed_checks()) or "none"
    _parts = []

    mo.vstack([
        mo.callout(mo.md(_headline + f"\n\nScope: {_data['scope']}\n\nFailed checks: {_failed}\n\nLimits:\n{_limits}"),
                   kind="success" if _data["status"] != "FAILED" else "danger"),
        *_parts,
        mo.download(data=_zip.read_bytes(), filename=_zip.name, mimetype="application/zip",
                    label="Download evidence ZIP (lost when the session ends)"),
    ])


@app.cell
def _(ev):
    if ev.data["status"] == "FAILED":
        raise RuntimeError("notebook status FAILED; see the evidence cell above: " + ", ".join(ev.failed_checks()))


if __name__ == "__main__":
    app.run()
