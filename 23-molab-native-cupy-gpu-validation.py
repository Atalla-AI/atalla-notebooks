import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell(hide_code=True)
def _():
    import marimo as mo

    mo.md(
        r"""
        # 23 - molab native CuPy GPU validation

        The first real GPU validation of the Atalla SDK on molab. It does **one** thing: add CuPy to molab's own Python 3.13 (only if a *fresh*
        canonical plan is `ACCEPT` and you opt in), then run Atalla's released CuPy operations on the GPU and compare every result with an
        independent CPU reference. cuVS (notebook 24) and full RAPIDS are not touched; nothing preinstalled is changed.

        **Flags (set in the next cell, or as environment variables before the session starts)**
        * `ENABLE_GPU = True` (or `ATALLA_ENABLE_GPU=1`): run the GPU stages. Without it only the read-only stages run.
        * `ALLOW_SDK_INSTALL = True`: add ONLY the verified `atalla-ai` release wheel if the SDK is missing.
        * `ALLOW_GPU_INSTALL = True` (or `ATALLA_ALLOW_GPU_INSTALL=1`): let the SDK's guarded installer add the planned CuPy wheel(s).

        **What counts.** `GPU_VALIDATED` only when Atalla's own worker reports backend `cupy-gpu`, a device name, synchronization, the same
        interpreter and a worker hash, and every result equals the CPU reference. A PyTorch or CuPy smoke test is recorded separately and never
        sets the GPU result. Timings are not recorded here (notebook 18 measures synchronized timings).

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


    NOTEBOOK = "23-molab-native-cupy-gpu-validation"

    # ## Shared prelude (identical in notebooks 09-15)
    #
    # Definitions only. Importing or pasting this block installs nothing and touches no GPU.
    # It provides: output-directory confinement, a sanitizer, an evidence writer, and the
    # `atalla-ai` bootstrap that fails with `DEPENDENCY_BLOCKED` instead of a bare ImportError.

    import ast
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
    SDK_PIN = "9a25b8a539283ceabf4f3e20928159bd8f8100e6"  # immutable commit this notebook set was validated against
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


    def source_normalized_v1(tree) -> str:
        """Historical normalization (v1): only ``@app.cell`` bodies. Kept so earlier evidence can still be compared; it ignores ``@app.function``."""
        cells = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and any(ast.unparse(d).startswith("app.cell") for d in node.decorator_list):
                code = "\n".join(ast.unparse(item) for item in node.body if not isinstance(item, ast.Return))
                if code.strip():
                    cells.append(code)
        return hashlib.sha256(("\n#-- cell --\n".join(cells) if cells else ast.unparse(tree)).encode("utf-8")).hexdigest()


    def _decorator_text(node) -> str:
        """Decorator semantics that survive an export: name and arguments, except marimo's presentation-only ``hide_code``."""
        parts = []
        for decorator in node.decorator_list:
            if isinstance(decorator, ast.Call):
                kept = [ast.unparse(k) for k in decorator.keywords if k.arg != "hide_code"]
                arguments = [ast.unparse(a) for a in decorator.args] + kept
                parts.append(ast.unparse(decorator.func) + ("(" + ",".join(arguments) + ")" if arguments else ""))
            else:
                parts.append(ast.unparse(decorator))
        return "@" + " @".join(parts) if parts else ""


    def source_normalized_v2(tree) -> str:
        """Versioned semantic hash of ALL executable code (``atalla.source-normalization/2``).

        Covers every top-level statement: ``@app.cell`` bodies (without marimo's generated signature and return list), ``@app.function`` and other
        functions in full (signature, decorators, body), classes, assignments (configuration) and imports. Docstring-only statements are ignored.
        Formatting, comments and ``hide_code`` do not change it; any change to executable code does. It is NOT byte identity."""
        parts = []
        for node in tree.body:
            if isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant) and isinstance(node.value.value, str):
                continue
            if isinstance(node, ast.FunctionDef) and any(ast.unparse(d).split("(")[0] == "app.cell" for d in node.decorator_list):
                body = "\n".join(ast.unparse(item) for item in node.body if not isinstance(item, ast.Return))
                if body.strip():
                    parts.append("cell:" + _decorator_text(node) + "\n" + body)
                continue
            parts.append("stmt:" + (_decorator_text(node) + "\n" if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) else "") + ast.unparse(node))
        return hashlib.sha256("\n#-- unit --\n".join(parts).encode("utf-8")).hexdigest()


    def own_source_normalized_sha256(version: int = 2):
        """Normalized semantic hash of this notebook's source file (see ``source_normalized_v2``); ``None`` when the source is not readable."""
        try:
            tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
        except (NameError, OSError, SyntaxError, UnicodeDecodeError):
            return None
        return source_normalized_v1(tree) if version == 1 else source_normalized_v2(tree)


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
                "notebook_source_sha256": own_source_sha256(), "notebook_source_normalized_sha256": own_source_normalized_sha256(),
                "notebook_source_normalization": "atalla.source-normalization/2", "notebook_source_normalized_v1_sha256": own_source_normalized_sha256(1),
                "notebook_source_scope": "exact exported bytes are notebook_source_sha256; the normalized hashes ignore formatting only", "sdk": None,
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
        lines.append("Or set ATALLA_ALLOW_INSTALL=1 (optionally ATALLA_SDK_REF=<40-hex commit>) to let this notebook add the "
                     "pinned SDK to this environment with `pip install --no-deps`; every package it needs that is already "
                     "installed is reused and none is changed.")
        return "\n".join(lines)


    def sdk_unmet_requirements() -> list[str]:
        """Requirements of the installed atalla-ai that this environment does not meet (empty list: all met, none to install)."""
        from packaging.requirements import Requirement
        from packaging.version import InvalidVersion, Version

        try:
            distribution = importlib.metadata.distribution(SDK_DISTRIBUTION)
        except importlib.metadata.PackageNotFoundError:
            return [SDK_DISTRIBUTION]
        unmet = []
        for text in distribution.requires or []:
            requirement = Requirement(text)
            if requirement.marker is not None and not requirement.marker.evaluate({"extra": ""}):
                continue
            try:
                have = importlib.metadata.version(requirement.name)
            except importlib.metadata.PackageNotFoundError:
                unmet.append(text)
                continue
            try:
                if requirement.specifier and not requirement.specifier.contains(Version(have), prereleases=True):
                    unmet.append(f"{text} (installed {have})")
            except InvalidVersion:
                unmet.append(f"{text} (installed {have}, not comparable)")
        return unmet


    def install_pinned_sdk(target_root: Path, reference: str) -> dict:
        """Opt-in only. ``reference`` is an already validated full commit SHA.

        Ordinary, in place, no ``--target`` folder and no ``PYTHONPATH`` edit: ``pip install --no-deps`` of the pinned commit into the
        interpreter this notebook runs in (molab's environment). Because ``--no-deps`` installs nothing else, every preinstalled
        dependency is reused exactly as it is; afterwards the SDK's declared requirements are checked against what is installed and
        any that are not met are reported instead of being forced (the SDK then does not pass verification)."""
        if not re.fullmatch(r"[0-9a-f]{40}", reference or ""):
            return {"ok": False, "code": "SDK_REF_INVALID", "reason": "internal: a validated 40-hex commit is required",
                    "command": [], "exit_code": None, "stderr": ""}
        spec = f"{SDK_DISTRIBUTION} @ git+{SDK_REPOSITORY_URL}@{reference}"
        command = [sys.executable, "-m", "pip", "install", "--no-deps", "--no-input", "--disable-pip-version-check", spec]
        done = run_command(command, timeout=900)
        shown = ["python", "-m", "pip", "install", "--no-deps", "--no-input", spec]
        result = {"ok": False, "command": shown, "exit_code": done["code"], "code": None, "reason": None,
                  "stderr": sanitize(done["stderr"][-600:]), "mode": "in-place, --no-deps, no target folder"}
        if done["code"] != 0:
            return {**result, "code": "SDK_INSTALL_FAILED", "reason": "pip could not install the requested SDK commit"}
        importlib.invalidate_caches()
        for name in [m for m in sys.modules if m == "atalla" or m.startswith("atalla.")]:
            del sys.modules[name]
        unmet = sdk_unmet_requirements()
        if unmet:
            return {**result, "code": "SDK_REQUIREMENTS_UNMET", "unmet": unmet,
                    "reason": "the SDK was installed without dependencies and its requirements are not all met by this environment: "
                              + "; ".join(unmet[:4])}
        return {**result, "ok": True, "unmet": []}


    def require_sdk_vcs(ev: Evidence, output_root: Path):
        """Developer mode (ATALLA_SDK_REF or ATALLA_STRICT_PROVENANCE=1): strict VCS-commit verification. Returns the verified ``atalla`` module,
        or writes DEPENDENCY_BLOCKED evidence and stops (exit code 2)."""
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
            "python3.13", "-m", "pip", "install", "--no-deps",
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


    # ## Release bootstrap (generated; shared by every notebook that needs the SDK)
    #
    # Definitions only. The `rel_*` functions are the SDK's own release verifier (`atalla.compatibility.release`), copied verbatim by the
    # generator, so they run BEFORE any SDK code is imported. Nothing here installs anything until `require_sdk` is called with the visible opt-in.

    pass  # provided by the imports cell
    pass  # provided by the imports cell
    import importlib.metadata as _importlib_metadata
    import importlib.util as _importlib_util
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    import urllib.error
    import urllib.parse
    import urllib.request
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    try:
        from packaging.markers import InvalidMarker, UndefinedComparison, UndefinedEnvironmentName
        from packaging.requirements import InvalidRequirement, Requirement
        from packaging.utils import canonicalize_name, parse_wheel_filename
        from packaging.version import InvalidVersion, Version
        REL_PACKAGING_OK = True
    except ImportError:
        REL_PACKAGING_OK = False

    REL_DESCRIPTOR_SCHEMA = 'atalla.release-descriptor/1'
    REL_MANIFEST_SCHEMA = 'atalla.release-manifest/1'
    REL_PROVENANCE_SCHEMA = 'atalla.release-provenance/1'
    REL_REPOSITORY = 'Atalla-AI/atalla'
    REL_PACKAGE = 'atalla-ai'
    REL_SHA256 = re.compile('^[0-9a-f]{64}$')
    REL_COMMIT = re.compile('^[0-9a-f]{40}$')
    REL_TAG = re.compile('^v\\d+\\.\\d+\\.\\d+-(alpha|beta|rc)\\.\\d+$')
    REL_DOWNLOAD_HOSTS = ('github.com', 'objects.githubusercontent.com', 'release-assets.githubusercontent.com')
    REL_MAX_WHEEL_BYTES = 20000000
    REL_MAX_MANIFEST_BYTES = 1000000
    REL_MAX_UNPACKED_BYTES = 80000000
    REL_MAX_MEMBERS = 5000

    class RelReleaseError(Exception):
        """A release check failed; ``code`` is stable and safe to show."""

        def __init__(self, code: str, message: str):
            super().__init__(f'{code}: {message}')
            self.code, self.message = (code, message)

    def rel_sha256_bytes(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def rel_sha256_path(path: Path) -> str:
        digest = hashlib.sha256()
        with open(path, 'rb') as handle:
            for block in iter(lambda: handle.read(1 << 20), b''):
                digest.update(block)
        return digest.hexdigest()

    def rel_validate_descriptor(descriptor) -> list[str]:
        """Structural problems of a pinned release descriptor (empty list means well formed; it does not mean authentic)."""
        if not isinstance(descriptor, dict):
            return ['descriptor is not an object']
        problems = []
        if descriptor.get('schema') != REL_DESCRIPTOR_SCHEMA:
            problems.append('schema')
        if descriptor.get('repository') != REL_REPOSITORY:
            problems.append('repository')
        if descriptor.get('package') != REL_PACKAGE:
            problems.append('package')
        tag = descriptor.get('tag')
        if not isinstance(tag, str) or not REL_TAG.match(tag):
            problems.append('tag')
        if not isinstance(descriptor.get('commit'), str) or not REL_COMMIT.match(descriptor['commit']):
            problems.append('commit must be a full 40-hex SHA')
        try:
            Version(str(descriptor.get('version')))
        except InvalidVersion:
            problems.append('version')
        wheel, manifest = (descriptor.get('wheel'), descriptor.get('manifest'))
        if not isinstance(wheel, dict) or not isinstance(manifest, dict):
            return problems + ['wheel/manifest blocks']
        for label, block in (('wheel', wheel), ('manifest', manifest)):
            if not isinstance(block.get('sha256'), str) or not REL_SHA256.match(block['sha256']):
                problems.append(f'{label}.sha256')
            url = block.get('url')
            if not isinstance(url, str) or not rel_allowed_url(url, first=True):
                problems.append(f'{label}.url must be an https GitHub release asset URL')
            elif isinstance(tag, str) and f'/releases/download/{tag}/' not in url:
                problems.append(f'{label}.url does not belong to the pinned tag')
            if not isinstance(block.get('filename'), str) or '/' in block['filename'] or (not block['filename']):
                problems.append(f'{label}.filename')
            elif isinstance(url, str) and (not url.endswith('/' + block['filename'])):
                problems.append(f'{label}.url does not end with its filename')
        if not isinstance(wheel.get('size'), int) or not 0 < wheel['size'] <= REL_MAX_WHEEL_BYTES:
            problems.append('wheel.size')
        for key in ('record_sha256', 'rows_sha256'):
            if not isinstance(wheel.get(key), str) or not REL_SHA256.match(wheel[key]):
                problems.append(f'wheel.{key}')
        if isinstance(wheel.get('filename'), str):
            try:
                name, version, _, tags = parse_wheel_filename(wheel['filename'])
                if canonicalize_name(name) != REL_PACKAGE or str(version) != str(descriptor.get('version')):
                    problems.append('wheel filename does not match package/version')
                if {str(t) for t in tags} != {'py3-none-any'}:
                    problems.append('wheel must be py3-none-any')
            except Exception:
                problems.append('wheel filename')
        return problems

    def rel_allowed_url(url: str, first: bool=False) -> bool:
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != 'https' or parts.username or parts.password or (parts.port not in (None, 443)) or (not parts.hostname):
            return False
        host = parts.hostname.lower()
        if first:
            return host == 'github.com' and parts.path.startswith(f'/{REL_REPOSITORY}/releases/download/') and (not parts.query)
        return host in REL_DOWNLOAD_HOSTS or host.endswith('.githubusercontent.com')

    class RelRedirects(urllib.request.HTTPRedirectHandler):

        def redirect_request(self, req, fp, code, msg, headers, newurl):
            if not rel_allowed_url(newurl):
                raise RelReleaseError('REDIRECT_REFUSED', 'the download redirected to a host that is not an official GitHub release host')
            return super().redirect_request(req, fp, code, msg, headers, newurl)

    def rel_fetch_bytes(url: str, limit: int, opener=None, timeout: int=60) -> bytes:
        """Bounded download from an official GitHub release URL; redirects stay on official hosts."""
        if not rel_allowed_url(url, first=True):
            raise RelReleaseError('URL_REFUSED', 'not an official GitHub release asset URL')
        opener = opener or urllib.request.build_opener(RelRedirects)
        try:
            with opener.open(urllib.request.Request(url, headers={'User-Agent': 'atalla-release-verifier'}), timeout=timeout) as response:
                data = response.read(limit + 1)
        except RelReleaseError:
            raise
        except (urllib.error.URLError, OSError, TimeoutError) as error:
            raise RelReleaseError('DOWNLOAD_FAILED', type(error).__name__) from None
        if len(data) > limit:
            raise RelReleaseError('DOWNLOAD_TOO_LARGE', f'more than {limit} bytes')
        return data

    def rel_record_rows(text: str) -> dict:
        rows = {}
        for line in text.splitlines():
            if not line.strip():
                continue
            parts = line.rsplit(',', 2)
            if len(parts) != 3:
                raise RelReleaseError('RECORD_MALFORMED', 'a RECORD row does not have three fields')
            path, digest, size = parts
            if path in rows:
                raise RelReleaseError('RECORD_MALFORMED', 'duplicate RECORD path')
            rows[path] = (digest, size)
        return rows
    REL_INSTALLER_ROWS = ('INSTALLER', 'REQUESTED', 'direct_url.json', 'RECORD')

    def rel_rows_digest(rows: dict, dist_info: str | None=None) -> str:
        """sha256 over the sorted ``path,digest,size`` rows of the wheel's OWN files.

        Installers rewrite RECORD (INSTALLER, REQUESTED, direct_url.json, generated scripts, byte-compiled caches), so the installed RECORD is compared through this digest
        of only the rows that came from the wheel: package files and the dist-info files METADATA, WHEEL, entry_points.txt, licences.
        """
        kept = []
        for path, (digest, size) in sorted(rows.items()):
            leaf = path.rsplit('/', 1)[-1]
            if not digest or '__pycache__/' in path or path.startswith('../') or path.startswith('/') or (leaf in REL_INSTALLER_ROWS and '/' in path and path.split('/')[0].endswith('.dist-info')):
                continue
            kept.append(f'{path},{digest},{size}')
        return rel_sha256_bytes('\n'.join(kept).encode('utf-8'))

    def rel_digest_ok(digest: str, data: bytes) -> bool:
        if not digest.startswith('sha256='):
            return False
        expected = digest[7:]
        return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode() == expected

    def rel_safe_member(name: str) -> bool:
        return bool(name) and (not name.startswith('/')) and ('\\' not in name) and ('..' not in name.split('/')) and (':' not in name.split('/')[0])

    def rel_inspect_wheel(path: Path) -> dict:
        """Open a wheel WITHOUT importing or installing anything. Raises ReleaseError on any structural problem."""
        path = Path(path)
        try:
            name, version, _, tags = parse_wheel_filename(path.name)
        except Exception:
            raise RelReleaseError('WHEEL_NAME', 'not a valid wheel filename') from None
        try:
            archive = zipfile.ZipFile(path)
        except (zipfile.BadZipFile, OSError):
            raise RelReleaseError('WHEEL_UNREADABLE', 'not a readable zip archive') from None
        with archive:
            infos = archive.infolist()
            if len(infos) > REL_MAX_MEMBERS or sum((i.file_size for i in infos)) > REL_MAX_UNPACKED_BYTES:
                raise RelReleaseError('WHEEL_TOO_LARGE', 'member count or unpacked size is over the limit')
            names = [i.filename for i in infos]
            if len(set(names)) != len(names):
                raise RelReleaseError('WHEEL_DUPLICATE_MEMBER', 'the archive repeats a member name')
            if not all((rel_safe_member(n) for n in names)):
                raise RelReleaseError('WHEEL_UNSAFE_MEMBER', "an absolute path, backslash or '..' member")
            if any((n.endswith(('.pyc', '.pyo', '.so', '.dll', '.dylib')) or '__pycache__' in n for n in names)):
                raise RelReleaseError('WHEEL_FORBIDDEN_MEMBER', 'bytecode or a compiled binary inside a pure Python wheel')
            dist_infos = sorted({n.split('/')[0] for n in names if n.split('/')[0].endswith('.dist-info')})
            if len(dist_infos) != 1:
                raise RelReleaseError('WHEEL_DIST_INFO', 'exactly one .dist-info directory is required')
            info = dist_infos[0]
            if f'{info}/direct_url.json' in names:
                raise RelReleaseError('WHEEL_DIRECT_URL', 'a wheel must not ship direct_url.json')
            try:
                metadata_text = archive.read(f'{info}/METADATA').decode('utf-8')
                wheel_text = archive.read(f'{info}/WHEEL').decode('utf-8')
                record_bytes = archive.read(f'{info}/RECORD')
            except KeyError:
                raise RelReleaseError('WHEEL_METADATA_MISSING', 'METADATA, WHEEL or RECORD is missing') from None
            headers = rel_headers(metadata_text)
            if canonicalize_name(headers.get('Name', [''])[0]) != canonicalize_name(name) or headers.get('Version', [''])[0] != str(version):
                raise RelReleaseError('WHEEL_METADATA_MISMATCH', 'METADATA name/version differs from the filename')
            wheel_headers = rel_headers(wheel_text)
            if wheel_headers.get('Root-Is-Purelib', [''])[0].lower() != 'true' or set(wheel_headers.get('Tag', [])) != {'py3-none-any'}:
                raise RelReleaseError('WHEEL_TAG', 'WHEEL does not declare a pure py3-none-any wheel')
            rows = rel_record_rows(record_bytes.decode('utf-8'))
            record_name = f'{info}/RECORD'
            for member in names:
                if member.endswith('/') or member == record_name:
                    continue
                if member not in rows:
                    raise RelReleaseError('RECORD_INCOMPLETE', 'a file in the wheel is not listed in RECORD')
                digest, size = rows[member]
                data = archive.read(member)
                if not rel_digest_ok(digest, data) or (size and int(size) != len(data)):
                    raise RelReleaseError('RECORD_MISMATCH', "a file's bytes differ from its RECORD hash")
            for listed in rows:
                if listed != record_name and listed not in names:
                    raise RelReleaseError('RECORD_EXTRA', 'RECORD lists a file that is not in the wheel')
            if rows.get(record_name, ('', ''))[0] not in ('', None):
                raise RelReleaseError('RECORD_SELF_HASH', 'RECORD must not hash itself')
        return {'filename': path.name, 'name': canonicalize_name(name), 'version': str(version), 'tags': sorted((str(t) for t in tags)), 'requires_python': headers.get('Requires-Python', [''])[0], 'requires_dist': headers.get('Requires-Dist', []), 'provides_extra': headers.get('Provides-Extra', []), 'record_sha256': rel_sha256_bytes(record_bytes), 'rows_sha256': rel_rows_digest(rows), 'files': len(names), 'sha256': rel_sha256_path(path), 'size': path.stat().st_size, 'dist_info': info}

    def rel_headers(text: str) -> dict:
        out: dict = {}
        for line in text.split('\n\n', 1)[0].splitlines():
            if line[:1] in (' ', '\t') or ':' not in line:
                continue
            key, value = line.split(':', 1)
            out.setdefault(key.strip(), []).append(value.strip())
        return out

    def rel_verify_wheel_against_descriptor(wheel: dict, descriptor: dict) -> list[str]:
        """Problems between an inspected wheel and the pinned descriptor (empty list: they agree)."""
        pinned = descriptor['wheel']
        problems = []
        if wheel['sha256'] != pinned['sha256']:
            problems.append('wheel sha256 differs from the pinned descriptor')
        if wheel['size'] != pinned['size']:
            problems.append('wheel size differs from the pinned descriptor')
        if wheel['record_sha256'] != pinned['record_sha256']:
            problems.append('wheel RECORD digest differs from the pinned descriptor')
        if wheel['rows_sha256'] != pinned['rows_sha256']:
            problems.append('wheel file-row digest differs from the pinned descriptor')
        if wheel['version'] != descriptor['version'] or wheel['name'] != REL_PACKAGE:
            problems.append('wheel name/version differs from the pinned descriptor')
        if wheel['filename'] != pinned['filename']:
            problems.append('wheel filename differs from the pinned descriptor')
        return problems

    def rel_verify_manifest(data: bytes, descriptor: dict) -> dict:
        """The release manifest must hash to the pinned value and repeat the same tag, commit, version and wheel bytes."""
        pinned = descriptor['manifest']
        if rel_sha256_bytes(data) != pinned['sha256']:
            raise RelReleaseError('MANIFEST_HASH', 'release-manifest.json does not match the pinned sha256')
        try:
            manifest = json.loads(data.decode('utf-8'))
        except (UnicodeDecodeError, ValueError):
            raise RelReleaseError('MANIFEST_MALFORMED', 'not JSON') from None
        if not isinstance(manifest, dict) or manifest.get('schema') != REL_MANIFEST_SCHEMA:
            raise RelReleaseError('MANIFEST_SCHEMA', 'unexpected schema')
        for key in ('repository', 'package', 'version', 'tag', 'commit'):
            if manifest.get(key) != descriptor.get(key):
                raise RelReleaseError('MANIFEST_MISMATCH', f'{key} differs from the pinned descriptor')
        assets = {a.get('filename'): a for a in manifest.get('assets', []) if isinstance(a, dict)}
        asset = assets.get(descriptor['wheel']['filename'])
        if not asset or asset.get('sha256') != descriptor['wheel']['sha256'] or asset.get('size') != descriptor['wheel']['size']:
            raise RelReleaseError('MANIFEST_WHEEL', 'the manifest does not list this exact wheel')
        if manifest.get('scope', {}).get('gpu_validated') is not False:
            raise RelReleaseError('MANIFEST_SCOPE', 'the manifest must state gpu_validated false')
        return manifest

    def rel_unique_distributions() -> list:
        """Every distribution on sys.path, each distinct dist-info folder once (a path listed twice on sys.path is the same installation)."""
        seen, unique = (set(), [])
        for dist in importlib.metadata.distributions():
            location = getattr(dist, '_path', None)
            key = str(Path(location).resolve()) if location is not None else None
            if key is not None and key in seen:
                continue
            if key is not None:
                seen.add(key)
            unique.append(dist)
        return unique

    def rel_installed_versions() -> dict:
        """name -> version of every distribution visible to THIS interpreter; duplicates are reported, never silently merged."""
        seen: dict = {}
        for dist in rel_unique_distributions():
            name = dist.metadata['Name']
            if name:
                seen.setdefault(canonicalize_name(name), []).append(dist.version)
        return seen

    def rel_check_requirements(requires_dist: list, installed: dict, environment: dict | None=None) -> dict:
        """Requirements of the wheel (no extras) against what is already installed. Nothing is resolved or installed.

        ``installed`` maps names to a version or a list of versions. Markers use ``environment`` (default: this interpreter, which is what a
        notebook runs in); a marker that cannot be evaluated counts as unknown, never as satisfied.
        """
        missing, conflicts, unknown, satisfied = ([], [], [], [])
        for text in requires_dist:
            try:
                requirement = Requirement(text)
            except InvalidRequirement:
                unknown.append(text)
                continue
            if requirement.marker is not None:
                try:
                    if not requirement.marker.evaluate({**(environment or {}), 'extra': ''}):
                        continue
                except (UndefinedEnvironmentName, UndefinedComparison, InvalidMarker, ValueError):
                    unknown.append(text)
                    continue
            versions = installed.get(canonicalize_name(requirement.name))
            versions = [versions] if isinstance(versions, str) else versions or []
            if not versions:
                missing.append(text)
            elif len(versions) > 1:
                conflicts.append(f"{requirement.name}: several versions are installed ({', '.join(sorted(versions))})")
            elif not requirement.specifier.contains(Version(versions[0]), prereleases=True):
                conflicts.append(f'{requirement.name}=={versions[0]} does not satisfy {requirement.specifier}')
            else:
                satisfied.append(f'{requirement.name}=={versions[0]}')
        return {'missing': missing, 'conflicts': conflicts, 'unknown': unknown, 'satisfied': satisfied, 'ok': not (missing or conflicts or unknown)}

    def rel_verify_installed(descriptor: dict, manifest_verified: bool=False, package: str=REL_PACKAGE) -> dict:
        """Does THIS interpreter's installed ``atalla-ai`` equal the pinned release? Reads files; never imports the package.

        ``artifact_verified`` means: exactly one distribution, version matches, the installed RECORD equals the pinned RECORD digest and every installed
        file hashes to its RECORD entry. ``commit_verified`` is only ever true when the caller states that the manifest and wheel were independently
        verified against the pinned descriptor (the commit comes from the pinned mapping, never from the wheel).
        """
        result = {'mode': 'release-wheel', 'tag': descriptor.get('tag'), 'pinned_commit': descriptor.get('commit'), 'version': descriptor.get('version'), 'verified': False, 'artifact_verified': False, 'commit_verified': False, 'problems': []}
        problems = result['problems']
        found = [d for d in rel_unique_distributions() if d.metadata['Name'] and canonicalize_name(d.metadata['Name']) == canonicalize_name(package)]
        if not found:
            problems.append('SDK_NOT_INSTALLED')
            return result
        if len(found) > 1:
            problems.append('SDK_DUPLICATE_DISTRIBUTIONS')
            return result
        dist = found[0]
        result['installed_version'] = dist.version
        if dist.version != descriptor.get('version'):
            problems.append('SDK_VERSION_MISMATCH')
            return result
        record = dist.read_text('RECORD')
        if record is None:
            problems.append('RECORD_MISSING')
            return result
        try:
            rows = rel_record_rows(record)
        except RelReleaseError as error:
            problems.append(error.code)
            return result
        if rel_rows_digest(rows) != descriptor['wheel']['rows_sha256']:
            problems.append('INSTALLED_RECORD_NOT_FROM_PINNED_WHEEL')
            return result
        root = Path(dist.locate_file(''))
        bad = []
        for relative, (digest, size) in rows.items():
            if relative.endswith('/RECORD') or not digest or relative.startswith('../'):
                continue
            path = root / relative
            try:
                if not path.resolve().is_relative_to(root.resolve()) or not rel_digest_ok(digest, path.read_bytes()):
                    bad.append(relative)
            except OSError:
                bad.append(relative)
        if bad:
            problems.append(f'INSTALLED_FILES_ALTERED:{len(bad)}')
            result['altered_examples'] = bad[:5]
        package_dir = root / 'atalla'
        if package_dir.is_dir():
            extra = [str(p.relative_to(root)) for p in package_dir.rglob('*.py') if str(p.relative_to(root)) not in rows]
            if extra:
                problems.append(f'UNRECORDED_PYTHON_FILES:{len(extra)}')
                result['unrecorded_examples'] = extra[:5]
        direct = dist.read_text('direct_url.json')
        if direct:
            try:
                info = json.loads(direct)
            except ValueError:
                info = None
            if not isinstance(info, dict):
                problems.append('DIRECT_URL_MALFORMED')
            elif 'vcs_info' in info or 'dir_info' in info:
                problems.append('INSTALLED_FROM_SOURCE_NOT_RELEASE_WHEEL')
            else:
                archive = info.get('archive_info') or {}
                hashes = archive.get('hashes') or ({'sha256': archive['hash'].split('=', 1)[1]} if str(archive.get('hash', '')).startswith('sha256=') else {})
                if hashes.get('sha256') and hashes['sha256'] != descriptor['wheel']['sha256']:
                    problems.append('INSTALLED_ARCHIVE_HASH_DIFFERS')
                result['archive_hash_recorded'] = bool(hashes.get('sha256'))
        spec = importlib.util.find_spec('atalla')
        if spec is None or not spec.origin or (not Path(spec.origin).resolve().is_relative_to(root.resolve())):
            problems.append('IMPORT_ORIGIN_OUTSIDE_DISTRIBUTION')
        if not problems:
            result['artifact_verified'] = True
            result['commit_verified'] = bool(manifest_verified)
            result['verified'] = bool(manifest_verified)
        return result

    def rel_provenance_record(descriptor: dict, wheel: dict | None, manifest_verified: bool, installed: dict | None, requirements: dict | None, install: dict | None=None) -> dict:
        """What the notebook knows and how it knows it. Written next to the evidence; never inserted into the installed package."""
        return {'schema': REL_PROVENANCE_SCHEMA, 'repository': descriptor.get('repository'), 'tag': descriptor.get('tag'), 'commit': descriptor.get('commit'), 'version': descriptor.get('version'), 'wheel': {k: descriptor['wheel'].get(k) for k in ('filename', 'url', 'sha256', 'size', 'record_sha256', 'rows_sha256')}, 'manifest': {k: descriptor['manifest'].get(k) for k in ('filename', 'url', 'sha256')}, 'checks': {'wheel_matches_descriptor': wheel is not None, 'manifest_matches_descriptor': bool(manifest_verified), 'requirements': requirements, 'installed': installed}, 'install': install, 'build_attestation_checked': False, 'limits': ['hash and manifest checks bind the bytes to the PINNED descriptor; they are not a signature', 'the GitHub build attestation is verified separately with `gh attestation verify`, not by this check', 'no GPU validation']}

    def rel_download_and_verify(descriptor: dict, workdir: Path, fetch=rel_fetch_bytes) -> tuple:
        """Download the wheel and manifest, verify both against the descriptor. Returns (wheel_path, wheel_info, manifest). Installs nothing."""
        problems = rel_validate_descriptor(descriptor)
        if problems:
            raise RelReleaseError('DESCRIPTOR_INVALID', ', '.join(problems))
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        manifest = rel_verify_manifest(fetch(descriptor['manifest']['url'], REL_MAX_MANIFEST_BYTES), descriptor)
        data = fetch(descriptor['wheel']['url'], REL_MAX_WHEEL_BYTES)
        if rel_sha256_bytes(data) != descriptor['wheel']['sha256']:
            raise RelReleaseError('WHEEL_HASH', 'the downloaded wheel does not match the pinned sha256')
        path = workdir / descriptor['wheel']['filename']
        path.write_bytes(data)
        info = rel_inspect_wheel(path)
        mismatch = rel_verify_wheel_against_descriptor(info, descriptor)
        if mismatch:
            raise RelReleaseError('WHEEL_DESCRIPTOR_MISMATCH', '; '.join(mismatch))
        return (path, info, manifest)

    def rel_install_command(wheel_path: Path, sha256: str, requirements_file: Path) -> list:
        """The exact pip invocation for the already-verified wheel: hashed, wheel-only, no dependency changes, same interpreter."""
        requirements_file.write_text(f'{Path(wheel_path).resolve().as_uri()} --hash=sha256:{sha256}\n', encoding='utf-8')
        return [sys.executable, '-m', 'pip', 'install', '--no-deps', '--require-hashes', '--only-binary=:all:', '--disable-pip-version-check', '--no-input', '-r', str(requirements_file)]

    # The release this notebook set is pinned to: descriptor (tag, commit, wheel sha256, RECORD digests, manifest sha256) and the manifest text it
    # pins. Both were produced by the release workflow; neither is read from the network or from the installed package.
    RELEASE_PIN = json.loads(r'''{
     "descriptor": {
      "commit": "9a25b8a539283ceabf4f3e20928159bd8f8100e6",
      "manifest": {
       "filename": "release-manifest.json",
       "sha256": "d2ff26f127d30c8bf72449e8b932fc37659a4cb0665f9771725e02e2e4bccb50",
       "url": "https://github.com/Atalla-AI/atalla/releases/download/v0.1.0-alpha.15/release-manifest.json"
      },
      "package": "atalla-ai",
      "repository": "Atalla-AI/atalla",
      "schema": "atalla.release-descriptor/1",
      "tag": "v0.1.0-alpha.15",
      "version": "0.1.0a15",
      "wheel": {
       "filename": "atalla_ai-0.1.0a15-py3-none-any.whl",
       "record_sha256": "93e870cc13a35ed08628c3ae417ee7e6b8f3afb76beb8f861264dd76506869a0",
       "rows_sha256": "c36c4a57273b85379df911939d95b69270dc9abfed12e824e6cec06fe26f410f",
       "sha256": "82ae943aef6f6f4a5eb7e8fd5999b9d7dbf223bdbf8b16f602ededb27a20fc54",
       "size": 208267,
       "url": "https://github.com/Atalla-AI/atalla/releases/download/v0.1.0-alpha.15/atalla_ai-0.1.0a15-py3-none-any.whl"
      }
     },
     "manifest_text": "{\n \"assets\": [\n  {\n   \"filename\": \"atalla_ai-0.1.0a15-py3-none-any.whl\",\n   \"sha256\": \"82ae943aef6f6f4a5eb7e8fd5999b9d7dbf223bdbf8b16f602ededb27a20fc54\",\n   \"size\": 208267\n  },\n  {\n   \"filename\": \"atalla_ai-0.1.0a15.tar.gz\",\n   \"sha256\": \"79c1db65612aeff68e42fab9892a505e1c953d0b653a71c56834a40ea662c438\",\n   \"size\": 277191\n  },\n  {\n   \"filename\": \"release-validation.json\",\n   \"sha256\": \"ed6c4feaa76d2ce88e33d65946423ffddc7c3b3b5cea4f9c41d9b9d7ef259960\",\n   \"size\": 401\n  },\n  {\n   \"filename\": \"compatibility-profiles.json\",\n   \"sha256\": \"79019f24356cba043f2a3524a1fb6eb68f683907882ac313f9cfcf05b6cbe5f5\",\n   \"size\": 11079\n  }\n ],\n \"attestation\": {\n  \"subject\": \"wheel and sdist\",\n  \"verify\": \"gh attestation verify <file> --repo Atalla-AI/atalla\"\n },\n \"build\": {\n  \"pure_python\": true,\n  \"run_id\": \"50158759673\",\n  \"runner\": \"ubuntu-24.04\",\n  \"workflow\": \"release\"\n },\n \"commit\": \"9a25b8a539283ceabf4f3e20928159bd8f8100e6\",\n \"hash_scope\": \"assets above; this file, SHA256SUMS and release-descriptor.json are not listed here (no circular hashes)\",\n \"package\": \"atalla-ai\",\n \"python\": \"3.13\",\n \"repository\": \"Atalla-AI/atalla\",\n \"schema\": \"atalla.release-manifest/1\",\n \"scope\": {\n  \"cpu_alpha\": true,\n  \"gpu_validated\": false,\n  \"stable\": false,\n  \"statement\": \"CPU alpha. No GPU validation of any profile. Full RAPIDS compatibility with molab is blocked or unknown. No GPU dependency is installed.\"\n },\n \"tag\": \"v0.1.0-alpha.15\",\n \"version\": \"0.1.0a15\"\n}\n"
    }''')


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
        raise NotebookExit(2)


    # ---- shared helpers of the GPU validation notebooks 23 and 24 (inlined next to the prelude; no second policy engine) ----
    # Planning and installation are the SDK's own: atalla.compatibility.resolver.plan_profile (fresh dry run against THIS environment) and
    # atalla.compatibility.executor.install (freshness + artifact re-verification, pip --no-deps --require-hashes --only-binary, post-install check).
    # Statuses are kept apart: inventory, planning, SDK bootstrap, independent hardware smoke, and the ACTUAL Atalla GPU computation.
    # Only the last one may set gpu=true. A PyTorch/CuPy smoke test proves the library works, never that Atalla ran on the GPU.
    GV_SQUARES_1024 = sum(i * i for i in range(1024))  # exact integer reference (357389824), never a hard-coded float
    GV_SMOKE_TORCH = (
        "import json, sys\n"
        "try:\n"
        "    import torch\n"
        "except ImportError:\n"
        "    print(json.dumps({'status': 'NOT_RUN', 'reason': 'torch is not installed'})); sys.exit(0)\n"
        "if not torch.cuda.is_available():\n"
        "    print(json.dumps({'status': 'GPU_UNAVAILABLE', 'torch': torch.__version__, 'build_cuda': torch.version.cuda})); sys.exit(0)\n"
        "x = torch.arange(1024, dtype=torch.int64, device='cuda')\n"
        "got = int((x * x).sum().item()); torch.cuda.synchronize()\n"
        "e = torch.empty(0, dtype=torch.int64, device='cuda').sum().item()\n"
        "print(json.dumps({'status': 'PASS' if got == %d and e == 0 else 'FAILED', 'sum_squares': got, 'empty_sum': e, 'torch': torch.__version__,\n"
        "                  'build_cuda': torch.version.cuda, 'device': torch.cuda.get_device_name(0), 'synchronized': True}))\n"
    ) % GV_SQUARES_1024
    GV_SMOKE_CUPY = (
        "import json, sys\n"
        "try:\n"
        "    import cupy as c\n"
        "except ImportError:\n"
        "    print(json.dumps({'status': 'NOT_RUN', 'reason': 'cupy is not installed'})); sys.exit(0)\n"
        "out = []\n"
        "for n in (0, 1, 7, 1024):\n"
        "    x = c.arange(n, dtype=c.int64); got = int((x * x).sum().item()); c.cuda.runtime.deviceSynchronize()\n"
        "    out.append([n, got, sum(i * i for i in range(n))])\n"
        "again = int((c.arange(1024, dtype=c.int64) ** 2).sum().item())\n"
        "ok = all(g == e for _, g, e in out) and again == %d and isinstance(c.arange(3), c.ndarray)\n"
        "print(json.dumps({'status': 'PASS' if ok else 'FAILED', 'cases': out, 'repeat': again, 'cupy': c.__version__,\n"
        "                  'runtime_api': int(c.cuda.runtime.runtimeGetVersion()), 'device': c.cuda.runtime.getDeviceProperties(0)['name'].decode(),\n"
        "                  'synchronized': True}))\n"
    ) % GV_SQUARES_1024
    GV_PRELOAD_NVIDIA = (
        "import ctypes, importlib.metadata as md\n"
        "from pathlib import Path\n"
        "for names, prefixes in ((('nvidia-nvjitlink', 'nvidia-nvjitlink-cu13'), ('libnvJitLink.so.',)), (('nvidia-cublas', 'nvidia-cublas-cu13'), ('libcublasLt.so.', 'libcublas.so.')),\n"
        "                        (('nvidia-cusparse', 'nvidia-cusparse-cu13'), ('libcusparse.so.',)), (('nvidia-cusolver', 'nvidia-cusolver-cu13'), ('libcusolver.so.',)),\n"
        "                        (('nvidia-curand', 'nvidia-curand-cu13'), ('libcurand.so.',)), (('nvidia-nccl-cu13',), ('libnccl.so.',))):\n"
        "    files = None\n"
        "    for n in names:\n"
        "        try:\n"
        "            files = md.files(n)\n"
        "        except md.PackageNotFoundError:\n"
        "            files = None\n"
        "        if files:\n"
        "            break\n"
        "    for prefix in prefixes if files else ():\n"
        "        m = next((Path(str(f.locate())) for f in files if f.name.startswith(prefix) and Path(str(f.locate())).is_file()), None)\n"
        "        if m is not None:\n"
        "            try:\n"
        "                ctypes.CDLL(str(m), ctypes.RTLD_GLOBAL)\n"
        "            except OSError:\n"
        "                pass\n"
    )
    GV_SMOKE_RMM_CUVS = GV_PRELOAD_NVIDIA + (
        "import json, sys\n"
        "try:\n"
        "    import cupy as c, numpy as np, rmm\n"
        "    from rmm import pylibrmm\n"
        "    from cuvs.neighbors import brute_force as bf\n"
        "except ImportError as e:\n"
        "    print(json.dumps({'status': 'NOT_RUN', 'reason': ('import failed: ' + type(e).__name__ + ': ' + str(e))[:300]})); sys.exit(0)\n"
        "buf = pylibrmm.device_buffer.DeviceBuffer(size=1 << 20); n = buf.size; del buf\n"
        "x = c.asarray([[0., 0.], [0., 1.], [9., 9.], [9., 8.]], dtype=c.float32)\n"
        "idx = bf.build(x, metric='sqeuclidean'); d, nb = bf.search(idx, x, 1); c.cuda.runtime.deviceSynchronize()\n"
        "ok = c.asarray(nb).ravel().tolist() == [0, 1, 2, 3] and n == 1 << 20\n"
        "print(json.dumps({'status': 'PASS' if ok else 'FAILED', 'rmm': rmm.__version__, 'synchronized': True}))\n"
    )


    def gv_child_json(code: str, timeout: int = 300) -> dict:
        """Run ``code`` in a NORMAL fresh child of this same interpreter (no -S, no -I, no custom paths); its last stdout line is JSON."""
        done = run_command([sys.executable, "-c", code], timeout=timeout)
        lines = [line for line in str(done.get("stdout", "")).splitlines() if line.strip().startswith("{")]
        if done.get("code") == 0 and lines:
            try:
                return json.loads(lines[-1])
            except ValueError:
                pass
        return {"status": "FAILED", "exit": done.get("code"), "stderr": sanitize(str(done.get("stderr", ""))[-400:])}


    def gv_flag(variable: bool, environment: str) -> bool:
        return bool(variable) or os.environ.get(environment) == "1"


    def gv_gpu_requested(ev, enable: bool) -> tuple[bool, str | None]:
        """(run GPU stages?, reason if not). The laptop/CI CPU-only mode and the missing opt-in both stop here without touching anything."""
        cpu_only = os.environ.get("ATALLA_CPU_ONLY") == "1" or os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1")
        if not enable:
            return False, "GPU stages are off: set ENABLE_GPU = True (or ATALLA_ENABLE_GPU=1) in a GPU session"
        if cpu_only:
            return False, "CPU-only mode (ATALLA_CPU_ONLY=1 or CUDA_VISIBLE_DEVICES is empty): no GPU process is started and nothing is installed"
        return True, None


    def gv_plan_and_install(ev, snapshot, profile: str, allow_install: bool, stamp: str, historical: dict):
        """Fresh canonical plan for ``profile``; install only an ACCEPT plan, only with the opt-in, only through the SDK's guarded installer.

        ``historical`` is the wheel identity of an earlier real plan: reported as a comparison, never trusted as permission."""
        from atalla.compatibility import executor as gv_executor
        from atalla.compatibility import resolver as gv_resolver

        plan = gv_resolver.plan_profile(snapshot, profile, nvidia_index=False)
        additions = [f"{a['name']}=={a['version']}" for a in (plan.get("verdict") or {}).get("additions", [])]
        wheels = {a["name"]: a.get("sha256") for a in (plan.get("verdict") or {}).get("additions", [])}
        comparison = {name: ("same" if wheels.get(name) == digest else "different" if name in wheels else "not-in-new-plan") for name, digest in historical.items()}
        record = {"profile": profile, "status": plan["status"], "install_allowed": plan["install_allowed"], "additions": additions,
                  "plan_id": (plan.get("plan_record") or {}).get("plan_id"), "historical_wheel_comparison": comparison, "install": None}
        plan_file = OUT / f"plan-{profile}-{stamp}.json"
        plan_file.write_text(json.dumps(plan, indent=1, sort_keys=True, default=str) + "\n")
        ev.artifact(plan_file, "dependency-plan")
        if plan.get("report"):
            report_file = OUT / f"report-{profile}-{stamp}.json"
            report_file.write_text(json.dumps(plan["report"], indent=1, sort_keys=True) + "\n")
            ev.artifact(report_file, "pip-dry-run-report")
        if plan["status"] != "ACCEPT":
            record["install"] = {"status": "NOT_ATTEMPTED", "reason": f"the fresh plan is {plan['status']}; nothing is forced"}
        elif not additions:
            record["install"] = {"status": "NOT_NEEDED", "reason": "every requested package is already installed and verified"}
        elif not allow_install:
            record["install"] = {"status": "NOT_ATTEMPTED", "reason": "ALLOW_GPU_INSTALL is False; set it True (or ATALLA_ALLOW_GPU_INSTALL=1) and run again"}
        else:
            outcome = gv_executor.install(plan["plan_record"], plan["report"], plan["requirements"], confirm=True)
            record["install"] = {"status": outcome["status"], "problems": outcome.get("problems", []), "post": outcome.get("post"),
                                 "pip_tail": sanitize(str(outcome.get("pip_tail", ""))[-600:]), "advice": outcome.get("advice")}
            importlib.invalidate_caches()
        return plan, record


    def gv_classification(**parts) -> dict:
        """Separate status vocabulary; the Atalla GPU computation is the only entry that may justify gpu=true."""
        return {key: parts.get(key, "NOT_RUN") for key in ("inventory", "planning", "sdk_bootstrap", "independent_smoke", "install", "atalla_gpu_computation")}


    def gv_atalla_evidence_ok(evidence: dict | None, backend: str) -> bool:
        """An Atalla GPU result counts only with the worker's own evidence: expected backend, device, synchronization, same interpreter, no fallback."""
        r = (evidence or {}).get("rapids") or {}
        return bool(r.get("backend") == backend and r.get("device") and r.get("synchronized") is True and r.get("same_interpreter") is True and r.get("worker_sha256"))

    ENABLE_GPU = False          # visible opt-in: run the GPU stages
    ALLOW_SDK_INSTALL = False   # visible opt-in: add ONLY the verified atalla-ai release wheel (--no-deps)
    ALLOW_GPU_INSTALL = False   # visible opt-in: install the freshly planned CuPy wheel through the SDK's guarded installer
    OUTPUT_ROOT = resolve_output_root()
    OUT, WORK = prepare_output(NOTEBOOK, OUTPUT_ROOT)
    ev = Evidence(NOTEBOOK, "Native CuPy GPU validation of the released Atalla SDK (fresh canonical plan, guarded install, CPU-referenced GPU operations)", OUT)
    ev.set_backend("cupy-gpu", "cpu", gpu=False)
    cu_stamp = utc_now().replace(":", "").replace("-", "")
    cu_gpu, cu_reason = gv_gpu_requested(ev, gv_flag(ENABLE_GPU, "ATALLA_ENABLE_GPU"))
    if not cu_gpu:
        os.environ.setdefault("ATALLA_CPU_ONLY", "1")
    return (ALLOW_GPU_INSTALL, ALLOW_SDK_INSTALL, GV_SMOKE_CUPY, GV_SMOKE_TORCH, NOTEBOOK, OUT, OUTPUT_ROOT, cu_gpu, cu_reason, cu_stamp, ev, gv_atalla_evidence_ok, gv_child_json, gv_classification, gv_flag, gv_plan_and_install, require_sdk)


@app.cell
def _(NOTEBOOK, OUT, mo):
    def _read_evidence_zip():
        path = OUT / f"{NOTEBOOK}-evidence.zip"
        if not path.is_file():
            raise FileNotFoundError("the evidence ZIP has not been written yet; run the cells above first")
        return path.read_bytes()


    mo.vstack([
        mo.md("**Evidence ZIP** - stays available even when a later cell stops (for example `DEPENDENCY_BLOCKED`). It is read when you click, so it is the latest file."),
        mo.download(data=_read_evidence_zip, filename=f"{NOTEBOOK}-evidence.zip", mimetype="application/zip", label="Download evidence ZIP (latest, lost when the session ends)"),
    ])


@app.cell
def _(ALLOW_GPU_INSTALL, ALLOW_SDK_INSTALL, GV_SMOKE_CUPY, GV_SMOKE_TORCH, OUT, OUTPUT_ROOT, cu_gpu, cu_reason, cu_stamp, datetime, ev, gv_atalla_evidence_ok, gv_child_json, gv_classification, gv_flag, gv_plan_and_install, json, os, require_sdk):
    atalla = require_sdk(ev, OUTPUT_ROOT, ALLOW_SDK_INSTALL)

    from atalla.compatibility import inventory as cu_inventory
    from atalla.compatibility import schema as cu_schema

    # ## 1. Read-only inventory and the independent PyTorch smoke (before anything is installed)

    cu_before = cu_inventory.collect_live(with_gpu=True, with_pip_check=True)
    ev.check("the live snapshot is valid", cu_schema.validate_snapshot(cu_before) == [])
    ev.check("pip check baseline recorded", cu_before["pip_check"] is not None, exit=(cu_before["pip_check"] or {}).get("exit"))
    cu_snapshot_file = OUT / f"environment-snapshot-before-{cu_stamp}.json"
    cu_snapshot_file.write_text(json.dumps(cu_before, indent=1, sort_keys=True) + "\n")
    ev.artifact(cu_snapshot_file, "environment-snapshot", rows=len(cu_before["distributions"]))
    cu_class = {"inventory": "PASS", "sdk_bootstrap": "PASS" if ev.data["sdk"] and ev.data["sdk"].get("verified") else "FAILED"}
    cu_torch_before = gv_child_json(GV_SMOKE_TORCH) if cu_gpu else {"status": "NOT_RUN", "reason": cu_reason}
    ev.data["extra"]["independent_smoke_before"] = {"torch": cu_torch_before}
    if cu_gpu:
        ev.check("independent PyTorch GPU smoke before the install (integer reference 357389824)", cu_torch_before.get("status") == "PASS", status=cu_torch_before.get("status"))
    else:
        ev.skip("independent PyTorch GPU smoke", cu_reason)

    # ## 2. Fresh canonical plan for the native-cupy profile, and the guarded install

    cu_historical = {"cupy-cuda13x": "5b79a606f6639d9bed74ef7072f36756a95a804c86d7adb367b39307ac771600"}  # 2026-12-13 live plan: comparison only, never permission
    if cu_gpu:
        cu_plan, cu_install = gv_plan_and_install(ev, cu_before, "molab-native-cupy", gv_flag(ALLOW_GPU_INSTALL, "ATALLA_ALLOW_GPU_INSTALL"), cu_stamp, cu_historical)
        ev.data["extra"]["plan"] = cu_install
        ev.check("the plan is one of the defined states", cu_plan["status"] in {"ACCEPT", "BLOCKED", "UNVERIFIED", "RESOLVER_FAILED"}, status=cu_plan["status"])
        ev.check("the plan never touches a preinstalled package", cu_plan["status"] != "ACCEPT" or (cu_plan["verdict"].get("baseline_unchanged") is True))
        if cu_install["install"]["status"] in {"INSTALLED"}:
            ev.check("the guarded install reported a clean post-install check", cu_install["install"]["post"]["status"] == "CLEAN")
        cu_class.update(planning=cu_plan["status"], install=cu_install["install"]["status"])
    else:
        cu_plan, cu_install = None, {"install": {"status": "NOT_ATTEMPTED", "reason": cu_reason}}
        ev.skip("fresh plan and install", cu_reason)

    # ## 3. Independent CuPy smoke, and PyTorch again after the install

    cu_after_ready = cu_gpu and cu_install["install"]["status"] in {"INSTALLED", "NOT_NEEDED"}
    cu_cupy_smoke = gv_child_json(GV_SMOKE_CUPY) if cu_after_ready else {"status": "NOT_RUN", "reason": "CuPy is not installed and verified by this run"}
    cu_torch_after = gv_child_json(GV_SMOKE_TORCH) if cu_after_ready else {"status": "NOT_RUN", "reason": "no install to re-check"}
    ev.data["extra"]["independent_smoke_after"] = {"cupy": cu_cupy_smoke, "torch": cu_torch_after}
    if cu_after_ready:
        ev.check("independent CuPy smoke: exact integer sums for 0/1/7/1024 elements, repeatable, synchronized", cu_cupy_smoke.get("status") == "PASS", status=cu_cupy_smoke.get("status"))
        ev.check("PyTorch still works after the install (fresh child process)", cu_torch_after.get("status") in {"PASS", "NOT_RUN"}, status=cu_torch_after.get("status"))
    cu_class["independent_smoke"] = "PASS" if cu_cupy_smoke.get("status") == "PASS" else cu_cupy_smoke.get("status", "NOT_RUN")

    # ## 4. The released Atalla CuPy operations versus an independent CPU reference

    import polars as cu_pl
    from atalla.engines import rapids as cu_rapids
    from atalla.exceptions import EngineUnavailableError as CuUnavailable


    def cu_frame() -> "cu_pl.DataFrame":
        return cu_pl.DataFrame({
            "i": [1, 2, 2, None, None, 3, 1, 9_223_372_036_854_775_807, 9_223_372_036_854_775_807, -5],
            "s": ["a", "b", "b", None, None, "é", "a", "日本", "日本", ""],
            "b": [True, False, False, None, None, True, True, False, False, True],
            "d": [datetime.date(2026, 1, 1), datetime.date(2026, 1, 2), datetime.date(2026, 1, 2), None, None, datetime.date(1970, 1, 1), datetime.date(2026, 1, 1),
                  datetime.date(2026, 12, 14), datetime.date(2026, 12, 14), datetime.date(2000, 2, 29)],
        })


    def cu_reference(frame, columns):
        indexed = frame.with_row_index("__row")
        keep = indexed.unique(subset=columns, keep="first", maintain_order=True)["__row"].to_list()
        mask = cu_pl.Series([r in set(keep) for r in range(frame.height)], dtype=cu_pl.Boolean)
        return frame.filter(mask), frame.filter(~mask)


    cu_results = []
    cu_worker = None
    cu_atalla_ready = cu_gpu and cu_cupy_smoke.get("status") == "PASS"
    if cu_atalla_ready:
        os.environ["ATALLA_RAPIDS_PYTHON"] = "current"  # the worker is a fresh process of THIS interpreter; no other environment exists
        os.environ.pop("ATALLA_CPU_ONLY", None)
        cu_worker = cu_rapids.RapidsWorker(timeout=300)
        cu_probe = ev.guarded("worker probe", cu_worker.probe, ("cupy",), ("cudf", "cuvs"))
        ev.check("the Atalla worker probe reports a usable CuPy", bool(cu_probe) and cu_worker.capabilities is not None and cu_worker.capabilities.get("cupy") is True,
                 capabilities=cu_worker.capabilities)
        cu_cases = {"all columns": ["i", "s", "b", "d"], "int": ["i"], "string": ["s"], "bool": ["b"], "date": ["d"], "int+string": ["i", "s"]}
        for cu_name, cu_columns in cu_cases.items():
            cu_data = cu_frame()
            cu_got = ev.guarded(f"dedupe_exact on {cu_name}", cu_rapids.dedupe_exact, cu_data, cu_columns, cu_worker, "cupy")
            if cu_got is None:
                cu_results.append({"case": cu_name, "ok": False})
                continue
            (cu_kept, cu_dropped), cu_evidence = cu_got
            cu_kept_ref, cu_dropped_ref = cu_reference(cu_data, cu_columns)
            cu_ok = cu_kept.equals(cu_kept_ref) and cu_dropped.equals(cu_dropped_ref) and gv_atalla_evidence_ok(cu_evidence, "cupy-gpu")
            cu_results.append({"case": cu_name, "ok": cu_ok, "kept": cu_kept.height, "dropped": cu_dropped.height, "evidence": cu_evidence["rapids"]})
            ev.check(f"Atalla GPU dedupe_exact ({cu_name}) equals the CPU reference, row order included, with cupy-gpu worker evidence", cu_ok)
        # The released GPU worker documents "rows must be 1..N": an empty frame is an explicit, bounded rejection (not a silent CPU fallback).
        cu_empty = cu_frame().clear()
        try:
            cu_rapids.dedupe_exact(cu_empty, ["i"], cu_worker, "cupy")
            cu_empty_rejected = False
        except CuUnavailable as cu_error:
            cu_empty_rejected = "rows must be" in str(cu_error)
        ev.check("an empty frame is rejected explicitly by the GPU worker (documented 1..N rows), not silently computed", cu_empty_rejected)
        try:
            cu_rapids.dedupe_exact(cu_pl.DataFrame({"f": [1.0, 1.0]}), ["f"], cu_worker, "cupy")
            cu_float_rejected = False
        except CuUnavailable:
            cu_float_rejected = True
        ev.check("float keys are refused, not silently computed", cu_float_rejected)
        cu_texts = ["the quick brown fox", "the quick brown fox!", "completely different text", "the quick brown fox", "日本語のテキスト", "日本語のテキスト。"]
        cu_pairs_ref = sorted(cu_rapids.jaccard_pairs_cpu(cu_texts, 1, 2))
        cu_pairs_got = ev.guarded("jaccard_pairs", cu_rapids.jaccard_pairs, cu_texts, 1, 2, cu_worker)
        cu_pairs_ok = cu_pairs_got is not None and sorted(cu_pairs_got[0]) == cu_pairs_ref and gv_atalla_evidence_ok(cu_pairs_got[1], "cupy-gpu")
        ev.check("Atalla GPU Jaccard pairs equal the CPU reference with cupy-gpu worker evidence", cu_pairs_ok, pairs=len(cu_pairs_ref))
        cu_results.append({"case": "jaccard", "ok": cu_pairs_ok})
        cu_class["atalla_gpu_computation"] = "PASS" if cu_results and all(r["ok"] for r in cu_results) and not ev.failed_checks() else "FAILED"
    else:
        ev.skip("Atalla CuPy worker operations", cu_reason or "CuPy is not installed and verified in this session")
    ev.data["extra"]["atalla_operations"] = cu_results
    ev.data["extra"]["classification"] = gv_classification(**cu_class)

    # ## 5. Result

    if cu_class.get("atalla_gpu_computation") == "PASS":
        ev.set_backend("cupy-gpu", "cupy-gpu", gpu=True)
        cu_status = ev.finalize(status="GPU_VALIDATED")
    elif not cu_gpu:
        cu_status = ev.finalize(status="CPU_ONLY")
    elif cu_plan is not None and cu_plan["status"] != "ACCEPT":
        cu_status = ev.finalize(status="DEPENDENCY_BLOCKED")
    elif cu_install["install"]["status"] == "NOT_ATTEMPTED":
        cu_status = ev.finalize(status="DEPENDENCY_BLOCKED")
    else:
        cu_status = ev.finalize(status="FAILED")
    ev.limit("GPU_VALIDATED covers ONLY dedupe_exact (cupy engine), Jaccard pairs and the exact-sum smoke on this one session, device and package set.")
    ev.limit("No speedup is claimed. cuVS, cuDF and full RAPIDS are not part of this notebook.")
    ev.limit("Dependency resolution and a PyTorch/CuPy smoke are not Atalla GPU evidence; only the worker operations above are.")
    ev.write()
    print(ev.summary())
    print("classification:", json.dumps(ev.data["extra"]["classification"]))
    if cu_status != "GPU_VALIDATED":
        print("NEXT ACTION:", (cu_reason or "see the evidence; if the plan is ACCEPT and no install was attempted, set ALLOW_GPU_INSTALL = True and run again"))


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
