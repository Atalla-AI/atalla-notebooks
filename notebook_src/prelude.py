# %% [markdown]
# ## Shared prelude (identical in notebooks 09-15)
#
# Definitions only. Importing or pasting this block installs nothing and touches no GPU.
# It provides: output-directory confinement, a sanitizer, an evidence writer, and the
# `atalla-ai` bootstrap that fails with `DEPENDENCY_BLOCKED` instead of a bare ImportError.

# %%
import datetime
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import traceback
import zipfile
from pathlib import Path

EVIDENCE_SCHEMA = "atalla.notebook-evidence/1"
SDK_DISTRIBUTION = "atalla-ai"
SDK_REPOSITORY_URL = "https://github.com/Atalla-AI/atalla"
SDK_PIN = "@@SDK_PIN@@"  # immutable commit this notebook set was validated against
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
        raise SystemExit("ATALLA_OUTPUT_DIR must not contain '..'")
    root = Path(raw).expanduser().resolve()
    if root == Path("/") or any(root == Path(f) or Path(f) in root.parents for f in _FORBIDDEN_ROOTS):
        raise SystemExit(f"refusing to write evidence under system folder {root}")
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
        raise SystemExit(f"{out.name} is a symlink; refusing to use it")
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


def sdk_identity() -> dict:
    """Verify the importable ``atalla`` is the ``atalla-ai`` distribution with the expected API."""
    if sys.version_info[:2] != (3, 13):
        return {"ok": False, "problem": f"Python 3.13 is required, found {platform.python_version()}"}
    if importlib.util.find_spec("atalla") is None:
        return {"ok": False, "problem": "the 'atalla' package is not importable"}
    try:
        distribution = importlib.metadata.distribution(SDK_DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError:
        return {"ok": False, "problem": f"an 'atalla' package is importable but the "
                                        f"'{SDK_DISTRIBUTION}' distribution metadata is missing "
                                        f"(possibly an unrelated project)"}
    try:
        atalla = importlib.import_module("atalla")
        from atalla.quality.assess import assess  # noqa: PLC0415 (verifies the real API)
    except Exception as exc:  # operation boundary: report, do not hide
        return {"ok": False, "problem": f"import failed: {type(exc).__name__}: {sanitize(str(exc))}"}
    version = distribution.version
    parameters = list(inspect.signature(assess).parameters)
    problems = []
    if getattr(atalla, "__version__", None) != version:
        problems.append(f"module version {getattr(atalla, '__version__', None)!r} != metadata {version!r}")
    if parameters != ["path", "label_column", "text_column"]:
        problems.append(f"assess() signature is {parameters}")
    if _version_tuple(version) < _version_tuple(SDK_MIN_VERSION):
        problems.append(f"version {version} is older than {SDK_MIN_VERSION}")
    commit = None
    direct = distribution.read_text("direct_url.json")
    if direct:
        try:
            commit = json.loads(direct).get("vcs_info", {}).get("commit_id")
        except ValueError:
            commit = None
    location = Path(atalla.__file__).resolve()
    return {
        "ok": not problems, "problem": "; ".join(problems) or None,
        "distribution": SDK_DISTRIBUTION, "version": version, "commit": commit,
        "pin": SDK_PIN, "pin_matches": commit == SDK_PIN if commit else None,
        "install_kind": "pinned-vcs-install" if commit else "wheel-or-other",
        "package_dir": location.parent.name, "assess_parameters": parameters,
    }


def _blocked_message(reason: str, command: list[str] | None = None) -> str:
    lines = [f"DEPENDENCY_BLOCKED: {reason}"]
    if command:
        lines.append("Reproduce / fix with:  " + " ".join(command))
    lines.append("Or set ATALLA_ALLOW_INSTALL=1 (optionally ATALLA_SDK_REF=<40-hex commit>) to let "
                 "this notebook install the pinned SDK into an isolated folder; no global install is made.")
    return "\n".join(lines)


def install_pinned_sdk(target_root: Path) -> dict:
    """Opt-in only. Installs the pinned commit into an isolated ``--target`` folder."""
    reference = os.environ.get("ATALLA_SDK_REF", SDK_PIN)
    if not re.fullmatch(r"[0-9a-f]{40}", reference):
        return {"ok": False, "reason": "ATALLA_SDK_REF must be a full 40-character commit SHA",
                "command": [], "code": None, "stderr": ""}
    target = safe_join(target_root, "_sdk", reference[:12])
    command = [sys.executable, "-m", "pip", "install", "--target", str(target), "--no-input",
               "--disable-pip-version-check", f"{SDK_DISTRIBUTION} @ git+{SDK_REPOSITORY_URL}@{reference}"]
    done = run_command(command, timeout=900)
    result = {"ok": done["code"] == 0, "command": ["python", "-m", "pip", "install", "--target",
                                                   "<isolated-folder>", "--no-input",
                                                   f"{SDK_DISTRIBUTION} @ git+<sdk-repo>@{reference}"],
              "code": done["code"], "stderr": sanitize(done["stderr"][-600:]), "reason": None}
    if result["ok"]:
        sys.path.insert(0, str(target))
        os.environ["PYTHONPATH"] = os.pathsep.join(
            [str(target), *filter(None, [os.environ.get("PYTHONPATH")])])
        importlib.invalidate_caches()
        for name in [m for m in sys.modules if m == "atalla" or m.startswith("atalla.")]:
            del sys.modules[name]
        result["target"] = target
    else:
        result["reason"] = "pip could not install the pinned SDK"
    return result


def require_sdk(ev: Evidence, output_root: Path):
    """Return the verified ``atalla`` module, or write DEPENDENCY_BLOCKED evidence and stop."""
    identity = sdk_identity()
    install = None
    if not identity["ok"] and os.environ.get("ATALLA_ALLOW_INSTALL") == "1":
        install = install_pinned_sdk(output_root)
        if install["ok"]:
            identity = sdk_identity()
            if identity["ok"] and identity.get("commit") != os.environ.get("ATALLA_SDK_REF", SDK_PIN):
                identity = {**identity, "ok": False,
                            "problem": "installed commit does not match the requested pin"}
        else:
            identity = {"ok": False, "problem": install["reason"]}
    ev.set_sdk({k: v for k, v in identity.items() if k != "ok"} | {"verified": identity["ok"]})
    if identity["ok"]:
        return importlib.import_module("atalla")
    command = (install or {}).get("command") or [
        "python3.13", "-m", "pip", "install", "--target", "<folder>",
        f"{SDK_DISTRIBUTION} @ git+{SDK_REPOSITORY_URL}@{SDK_PIN}"]
    ev.data["errors"].append({"where": "sdk-bootstrap", "type": "DependencyBlocked",
                              "message": sanitize(identity["problem"] or "unknown"),
                              "install_exit_code": (install or {}).get("code"),
                              "install_stderr": (install or {}).get("stderr", ""),
                              "command": command})
    ev.check("atalla-ai SDK is importable and verified", False, problem=identity["problem"])
    ev.finalize(status="DEPENDENCY_BLOCKED")
    ev.write()
    print(ev.summary())
    print(_blocked_message(identity["problem"] or "unknown", command))
    raise SystemExit(2)
