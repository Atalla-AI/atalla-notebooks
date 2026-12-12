import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell(hide_code=True)
def _():
    import marimo as mo

    mo.md(
        r"""
        # 11 - Vector similarity and cuVS

        * Always runs: a deterministic NumPy cosine top-k reference (cross-checked against a pure-Python
          one) and the SDK's CPU `embedding_pairs`. Edge cases: ties, zero/NaN vectors, empty and tiny
          inputs, dimension/dtype handling, scale invariance, recall@k mechanics.
        * Optional GPU (`ATALLA_ENABLE_GPU=1`, molab only): a **subprocess** imports cuVS, builds a
          brute-force index, searches on the GPU, synchronizes, copies the result back and logs package
          versions, CUDA runtime/driver and the real cuVS signatures. Importing cuVS alone proves nothing.
        * Status: `CPU_ONLY` (GPU not requested), `GPU_UNAVAILABLE` (requested but not usable, e.g. a CUDA
          runtime newer than the driver), `GPU_VALIDATED` (real search matched the reference), `FAILED`.
        * The vectors are synthetic numbers. This says nothing about the quality of language embeddings.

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


    NOTEBOOK = "11-embedding-similarity-and-cuvs"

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


    GPU_REQUESTED = os.environ.get("ATALLA_ENABLE_GPU") == "1"
    if not GPU_REQUESTED:
        os.environ.setdefault("ATALLA_CPU_ONLY", "1")
    OUTPUT_ROOT = resolve_output_root()
    OUT, WORK = prepare_output(NOTEBOOK, OUTPUT_ROOT)
    ev = Evidence(NOTEBOOK, "vector top-k: CPU reference always; cuVS only when explicitly requested", OUT)
    ev.set_backend("gpu" if GPU_REQUESTED else "cpu", "cpu", gpu=False)
    atalla = require_sdk(ev, OUTPUT_ROOT)

    import math
    import random

    from atalla.ai import similarity
    from atalla.exceptions import AtallaError

    try:
        import numpy as np
    except ImportError:  # the NumPy reference is part of this notebook's contract
        np = None
        ev.skip("numpy reference", "NumPy is not installed; install it (pip --target) to run the NumPy reference")

    # ## References


    def py_unit(vector):
        norm = math.sqrt(math.fsum(x * x for x in vector))
        return [x / norm for x in vector] if norm else None


    def py_topk(base, queries, k):
        """Pure-Python cosine top-k; ties break by lower index; zero vectors score 0."""
        units = [py_unit(v) for v in base]
        result = []
        for q in queries:
            uq = py_unit(q)
            scores = [(math.fsum(a * b for a, b in zip(uq, u)) if uq and u else 0.0) for u in units]
            order = sorted(range(len(base)), key=lambda i: (-scores[i], i))[:k]
            result.append([(i, scores[i]) for i in order])
        return result


    def np_topk(base, queries, k):
        base64, q64 = np.asarray(base, dtype=np.float64), np.asarray(queries, dtype=np.float64)

        def unit(m):
            n = np.linalg.norm(m, axis=1, keepdims=True)
            return np.divide(m, n, out=np.zeros_like(m), where=n > 0)

        sims = unit(q64) @ unit(base64).T
        order = np.argsort(-sims, axis=1, kind="stable")[:, :k]
        return order, np.take_along_axis(sims, order, axis=1), sims


    def recall_at_k(found, truth):
        hits = sum(len(set(f) & set(t)) for f, t in zip(found, truth))
        total = sum(len(t) for t in truth)
        return hits / total if total else 1.0


    # ## Deterministic synthetic vectors

    N, DIM, K = 300, 16, 5
    if np is not None:
        gen = np.random.default_rng(20261212)
        centers = gen.normal(size=(6, DIM)) * 3
        labels = gen.integers(0, 6, size=N)
        vectors = (centers[labels] + gen.normal(size=(N, DIM)) * 0.4).astype(np.float32)
        vectors[10] = vectors[3]        # exact duplicate pair: guaranteed tie
        vectors[11] = vectors[3] * 7.5  # same direction, different scale
        base_list = vectors.tolist()
    else:
        rng = random.Random(1)
        base_list = [[rng.gauss(0, 1) for _ in range(DIM)] for _ in range(N)]
        base_list[10] = list(base_list[3])
        base_list[11] = [x * 7.5 for x in base_list[3]]

    # ## CPU checks

    if np is not None:
        queries = base_list[:40]
        order, scores, sims = np_topk(base_list, queries, K)
        py = py_topk(base_list[:60], queries[:12], K)
        order_small, _, _ = np_topk(base_list[:60], queries[:12], K)
        ev.check("NumPy and pure-Python top-k agree (indices)", [[i for i, _ in row] for row in py] == order_small.tolist())
        ev.check("every query finds itself first or tied-first (cosine 1.0)",
                 all(abs(scores[i][0] - 1.0) < 1e-9 for i in range(len(queries))))
        ev.check("scores are non-increasing per row", bool(np.all(np.diff(scores, axis=1) <= 1e-12)))
        ev.check("tie handling: duplicate vectors 3/10/11 appear lowest index first for query 3",
                 order[3][:3].tolist() == [3, 10, 11], got=order[3][:3].tolist())
        ev.check("scale invariance: x*7.5 is as similar to the query as x", abs(sims[3][11] - sims[3][3]) < 1e-9)
        ev.check("float32 and float64 inputs give the same top-k",
                 np_topk(np.asarray(base_list, dtype=np.float64), queries, K)[0].tolist() == order.tolist())

        # SDK embedding_pairs (CPU, quadratic) vs the NumPy reference
        subset = base_list[:120]
        threshold = 0.95
        sdk_pairs = {(a, b) for a, b, _ in similarity.embedding_pairs(subset, threshold)}
        _, _, full = np_topk(subset, subset, 1)
        reference = {(i, j) for i in range(len(subset)) for j in range(i + 1, len(subset))
                     if full[i, j] >= threshold and abs(full[i, j] - threshold) > 1e-9}
        border = {(i, j) for i in range(len(subset)) for j in range(i + 1, len(subset))
                  if abs(full[i, j] - threshold) <= 1e-9}
        ev.check("SDK embedding_pairs equals the NumPy reference (precision and recall 1.0)",
                 (sdk_pairs - border) == reference, sdk=len(sdk_pairs), reference=len(reference))
        ev.check("the duplicate pair (3, 10) and scaled pair (3, 11) are found", {(3, 10), (3, 11)} <= sdk_pairs)
        truth = [[j for j in range(len(subset)) if j != i and full[i, j] >= threshold] for i in range(len(subset))]
        found = [[b if a == i else a for a, b in sdk_pairs if i in (a, b)] for i in range(len(subset))]
        ev.check("recall@threshold computed per row is 1.0", recall_at_k(found, truth) == 1.0)
        non_empty = [row for row in truth if row]
        ev.check("the recall metric does detect a degraded result",
                 bool(non_empty) and recall_at_k([row[:-1] for row in non_empty], non_empty) < 1.0)
    else:
        py = py_topk(base_list[:60], base_list[:6], K)
        ev.check("pure-Python reference finds each query first", all(row[0][0] == i or row[0][1] > 0.999 for i, row in enumerate(py)))

    # edge cases that must not crash and must be explicit
    ev.check("empty input gives no pairs", similarity.embedding_pairs([]) == [])
    ev.check("a single vector gives no pairs", similarity.embedding_pairs([[1.0, 0.0]]) == [])
    edge = [[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [float("nan"), 1.0], [0.0, 1.0]]
    ev.check("zero and NaN vectors are excluded, the valid duplicate is found",
             [(a, b) for a, b, _ in similarity.embedding_pairs(edge, 0.99)] == [(1, 2)])
    try:
        similarity.embedding_pairs([[1.0, 0.0], [1.0, 0.0, 0.0]])
        mismatch_rejected = False
    except AtallaError:
        mismatch_rejected = True
    ev.check("different dimensions are rejected with an SDK error", mismatch_rejected)
    try:
        similarity.embedding_pairs([[1.0]] * 5001)
        limit_enforced = False
    except AtallaError:
        limit_enforced = True
    ev.check("the CPU row limit (5000) is enforced", limit_enforced)
    ev.check("integer vectors are accepted", [(a, b) for a, b, _ in similarity.embedding_pairs([[1, 0], [2, 0]], 0.99)] == [(0, 1)])
    if np is not None:
        small_order, _, _ = np_topk(base_list[:3], base_list[:2], 10)
        ev.check("k larger than the data returns every vector once", small_order.shape == (2, 3))

    # ## Optional GPU path (subprocess, real compute)

    GPU_SCRIPT = r'''
    import importlib.metadata as md, importlib.util, inspect, json, sys
    result = {"stage": "start", "status": "GPU_UNAVAILABLE"}
    try:
        if importlib.util.find_spec("cuvs") is None or importlib.util.find_spec("cupy") is None:
            result["reason"] = "cuvs and/or cupy are not installed in this interpreter"
        else:
            import cupy as cp
            import numpy as np
            from cuvs.neighbors import brute_force
            result["stage"] = "imported"
            for name in ("cuvs", "cupy", "numpy", "libcuvs", "pylibraft", "rmm", "cuda-bindings", "cuda-toolkit"):
                for candidate in (name, name + "-cu13", name + "-cuda13x"):
                    try:
                        result.setdefault("versions", {})[name] = md.version(candidate); break
                    except md.PackageNotFoundError:
                        pass
            result["signatures"] = {"build": str(inspect.signature(brute_force.build)),
                                    "search": str(inspect.signature(brute_force.search))}
            data = np.load(sys.argv[1])
            base, queries, k = data["base"], data["queries"], int(data["k"])
            result["cuda"] = {"runtime": cp.cuda.runtime.runtimeGetVersion(),
                              "driver": cp.cuda.runtime.driverGetVersion(),
                              "compute_capability": cp.cuda.Device().compute_capability}
            result["stage"] = "device-initialized"
            base_d, queries_d = cp.asarray(base), cp.asarray(queries)
            index = brute_force.build(base_d, metric="inner_product")
            distances, neighbors = brute_force.search(index, queries_d, k)
            cp.cuda.Stream.null.synchronize()
            result["stage"] = "searched"
            result["neighbors"] = cp.asnumpy(cp.asarray(neighbors)).tolist()
            result["distances"] = cp.asnumpy(cp.asarray(distances)).tolist()
            result["synchronized"] = True
            result["status"] = "SEARCHED"
    except BaseException as exc:
        result["error_type"] = type(exc).__name__
        result["error"] = str(exc)[:500]
        result["status"] = "GPU_UNAVAILABLE" if result["stage"] in ("start", "imported", "device-initialized") else "FAILED"
    print("RESULT:" + json.dumps(result))
    '''
    STATUS = "CPU_ONLY"
    if not GPU_REQUESTED:
        ev.skip("cuVS GPU search", "ATALLA_ENABLE_GPU is not 1; run this notebook in molab with a GPU to validate")
    elif os.environ.get("CUDA_VISIBLE_DEVICES") in {"", "-1"}:
        ev.skip("cuVS GPU search", "CUDA_VISIBLE_DEVICES hides every GPU")
        STATUS = "GPU_UNAVAILABLE"
    elif np is None:
        ev.skip("cuVS GPU search", "needs NumPy")
        STATUS = "GPU_UNAVAILABLE"
    else:
        ev.data["environment"]["gpu"] = gpu_info()
        unit = lambda m: (m / np.linalg.norm(m, axis=1, keepdims=True)).astype(np.float32)
        gpu_base, gpu_queries = unit(np.asarray(base_list, dtype=np.float64)), unit(np.asarray(base_list[:40], dtype=np.float64))
        npz = WORK / "vectors.npz"
        np.savez(npz, base=gpu_base, queries=gpu_queries, k=K)
        script = WORK / "gpu_search.py"
        script.write_text(GPU_SCRIPT)
        done = run_command([sys.executable, str(script), str(npz)], timeout=600)
        line = next((x for x in done["stdout"].splitlines() if x.startswith("RESULT:")), None)
        remote = json.loads(line[7:]) if line else {"status": "GPU_UNAVAILABLE", "error": done["stderr"][-300:]}
        ev.data["extra"]["gpu_subprocess"] = {k: v for k, v in remote.items() if k not in ("neighbors", "distances")}
        if remote["status"] == "SEARCHED":
            ref_order, ref_scores, ref_sims = np_topk(gpu_base, gpu_queries, K)
            got = remote["neighbors"]
            truth_sets = []
            for qi in range(len(got)):
                cutoff = ref_scores[qi][-1] - 1e-5  # any index tied with the k-th score is an acceptable neighbor
                truth_sets.append([j for j in range(len(gpu_base)) if ref_sims[qi, j] >= cutoff])
            accepted = sum(all(n in truth_sets[qi] for n in row) for qi, row in enumerate(got)) / len(got)
            recall = recall_at_k(got, [row.tolist() for row in ref_order])
            gpu_scores = np.asarray(remote["distances"])
            ev.data["extra"]["gpu_recall_at_k"] = round(recall, 4)
            ev.check("GPU search ran, synchronized and returned k neighbors per query",
                     remote.get("synchronized") is True and all(len(r) == K for r in got))
            ev.check("GPU neighbors are within tolerance of the CPU reference (tie-aware)", accepted >= 0.99, accepted=accepted)
            ev.check("GPU recall@k against the CPU reference is at least 0.99", recall >= 0.99, recall=recall)
            ev.check("GPU inner-product scores match the reference scores", float(np.max(np.abs(gpu_scores - ref_scores))) < 1e-3)
            ev.set_backend("gpu", "cuvs-gpu", gpu=True)
            STATUS = "GPU_VALIDATED"
        elif remote["status"] == "FAILED":
            ev.check("GPU search completes after the device was initialized", False, stage=remote.get("stage"), error=remote.get("error_type"))
        else:
            ev.note("cuVS GPU search unavailable: " + str(remote.get("reason") or remote.get("error")))
            STATUS = "GPU_UNAVAILABLE"

    # ## Evidence

    ev.limit("Synthetic numeric vectors: no claim about real language-embedding quality.")
    ev.limit("Cosine similarity via inner product on unit vectors; the SDK's CPU path is quadratic and capped at 5000 rows.")
    if STATUS == "GPU_UNAVAILABLE":
        ev.limit("GPU requested but unavailable: nothing here validates cuVS.")
    ev.finalize(STATUS if not ev.failed_checks() else "FAILED")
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
