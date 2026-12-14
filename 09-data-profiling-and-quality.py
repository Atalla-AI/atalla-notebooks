import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell(hide_code=True)
def _():
    import marimo as mo

    mo.md(
        r"""
        # 09 - Data profiling and quality (CPU checks, marimo notebook on Python 3.13)

        Runs the real `atalla.quality.assess.assess` on a deterministic synthetic support-ticket CSV and
        cross-checks every headline number with independent Polars, DuckDB and pure-Python counts.

        * Default run: tiny, CPU only. Set `ATALLA_ALLOW_INSTALL=1` to let the notebook
          install the pinned `atalla-ai` commit into an isolated folder (never into the system Python).
        * Earlier failure fixed here: the previous notebook 09 ran `from atalla...` after skipping the
          install, so it died with `ModuleNotFoundError`. This version verifies the SDK first and reports
          `DEPENDENCY_BLOCKED` with a reproducible command instead.
        * PASS is scoped to: the SDK's read-only assessment of this synthetic CSV on the CPU.
          Nothing here claims anonymization, GPU execution or real-data quality.

        > **GPU first cell (opt-in).** Nothing GPU-related runs unless you set `ATALLA_ENABLE_GPU=1` (or
        > `ATALLA_ENGINE=gpu`) once before opening the notebook, and never when `ATALLA_CPU_ONLY=1`. With the opt-in,
        > the first cell checks `nvidia-smi`, builds an isolated venv in the system temp folder, installs the CUDA 13
        > RAPIDS 26.08 wheels from a **hash-pinned** resolution, runs the seven probes (cuPy, cuDF, RMM, cuDF-Polars,
        > Dask-cuDF, cuML, cuGraph) and exposes the interpreter as `rapids_python`. The Atalla CPU checks run in this
        > notebook's interpreter; GPU work runs in that separate interpreter. The reference script it is based on is
        > `notebook_src/rapids_first_cell_reference.py`. Everything is lost when the session ends: download the
        > evidence ZIPs from the last cell before closing it.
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
    return (Path, base64, datetime, hashlib, importlib, inspect, json, os, platform, re, shutil, subprocess, sys, tempfile, traceback, zipfile)


@app.cell
def _(Path, datetime, hashlib, json, os, platform, re, shutil, subprocess, sys, tempfile):
    # ---- Atalla shared RAPIDS first cell (ACTIVE). Reference: notebook_src/rapids_first_cell_reference.py ----
    # Intentional differences from the founder's reference cell (everything else is the same design):
    #  1. Opt-in. Nothing happens unless ATALLA_ENABLE_GPU=1 or ATALLA_ENGINE=gpu is set once, and never in CPU-only mode.
    #  2. Preflight: nvidia-smi (name, driver, compute capability) before any venv or install.
    #  3. The pip dry-run report is turned into a hash-pinned requirements file; the install uses exactly that
    #     (--require-hashes --no-deps), so the dry run and the install cannot resolve differently.
    #  4. Observed working direct versions (molab 2026-12-13) are passed as constraints; the requested wildcard
    #     selectors stay the inputs. A resolution report is evidence of THIS session, not a lock for other sessions.
    #  5. Bounded timeouts, sanitized logs, a cache identity, revalidated session-local reuse, and a blocked marker so a
    #     failed GPU environment is never reinstalled in a loop. Extra evidence: rapids-bootstrap.json.
    #  6. Optional cuVS: ATALLA_RAPIDS_WITH_CUVS=1 adds `cuvs-cu13==26.8.*` to the requested packages (it is not in the founder's
    #     list and 26.8.1 has never been run here). It is part of the cache identity; the observed constraints still apply, so an
    #     incompatible resolution fails as RESOLVER_FAILURE instead of changing the proven set.
    #  7. The same seven probes, verbatim, run through the same absolute interpreter, `rapids_python`.
    RAPIDS_PROFILE = "rapids-26.08-molab-sm120"
    RAPIDS_PACKAGES = [
        'cudf-cu13==26.8.*',
        'rmm-cu13==26.8.*',
        'cudf-polars-cu13==26.8.*',
        'dask-cudf-cu13==26.8.*',
        'cuml-cu13==26.8.*',
        'cugraph-cu13==26.8.*',
        'cupy-cuda13x==14.1.1',
    ]
    RAPIDS_OBSERVED = {  # direct packages observed working on RTX PRO 6000 Blackwell, driver/runtime 13.2, Python 3.13.11
        'cudf-cu13': '26.8.1', 'rmm-cu13': '26.8.0', 'cudf-polars-cu13': '26.8.1', 'dask-cudf-cu13': '26.8.1',
        'cuml-cu13': '26.8.0', 'cugraph-cu13': '26.8.0', 'cupy-cuda13x': '14.1.1',
    }
    RAPIDS_PROBES = {
        'cupy': 'import cupy as c; assert int(c.arange(10).sum()) == 45; c.cuda.runtime.deviceSynchronize()',
        'cudf': 'import cudf; assert int(cudf.Series([1,2,3]).sum()) == 6',
        'rmm': 'import rmm; b=rmm.DeviceBuffer(size=1024)',
        'cudf_polars': 'import polars as p; assert p.LazyFrame({"x":[1,2,3]}).select(p.col("x").sum()).collect(engine=p.GPUEngine(raise_on_fail=True)).item() == 6',
        'dask_cudf': 'import cudf,dask_cudf; assert int(dask_cudf.from_cudf(cudf.DataFrame({"x":[1,2,3]}),npartitions=2).x.sum().compute()) == 6',
        'cuml': 'import cupy as c; from cuml.cluster import KMeans; x=c.asarray([[0.,0.],[0.,1.],[9.,9.],[9.,8.]],dtype=c.float32); assert len(KMeans(n_clusters=2,random_state=0).fit_predict(x)) == 4',
        'cugraph': 'import cudf,cugraph; g=cugraph.Graph(); g.from_cudf_edgelist(cudf.DataFrame({"src":[0,1],"dst":[1,2]}),source="src",destination="dst"); assert len(cugraph.pagerank(g)) == 3',
    }
    RAPIDS_INDEX_HOSTS = ("pypi.org", "files.pythonhosted.org", "pypi.nvidia.com")
    RAPIDS_TIMEOUTS = {"smi": 20, "venv": 300, "resolve": 900, "install": 3600, "check": 300, "probe": 600}
    rapids_state = {"profile": RAPIDS_PROFILE, "status": "NOT_REQUESTED", "reason": None, "python": None, "dir": None,
                    "failure_code": None, "reused": False, "gpu": None, "steps": [], "probes": {}, "versions": {},
                    "lock": None, "started_utc": None, "ended_utc": None}
    def rapids_clean(text, limit=1500):
        text = re.sub(r"(?:/home|/Users|/root|/tmp|/var|/marimo|/mnt|/media)[^\s'\"]*", "<path>", str(text or ""))
        text = re.sub(r"(?i)(token|secret|password|api[_-]?key)[=: ]+\S+", r"\1=<redacted>", text)
        return text[-limit:]


    def rapids_failure_code(text):
        low = str(text).lower()
        for needle, code in (("insufficientdriver", "INSUFFICIENT_DRIVER"), ("driver version is insufficient", "INSUFFICIENT_DRIVER"),
                             ("nvml", "NVML_MISSING"), ("no cuda-capable device", "DEVICE_UNAVAILABLE"),
                             ("cudaerrornodevice", "DEVICE_UNAVAILABLE"), ("undefined symbol", "ABI_CONFLICT"),
                             ("no matching distribution", "RESOLVER_FAILURE"), ("resolutionimpossible", "RESOLVER_FAILURE"),
                             ("could not find a version", "RESOLVER_FAILURE"), ("timeout", "TIMEOUT")):
            if needle in low:
                return code
        return "OPERATION_ERROR"


    def rapids_run(label, args, timeout, env=None):
        """Bounded child process, no shell. Records a sanitized step; never raises for a non-zero exit."""
        try:
            done = subprocess.run([str(a) for a in args], capture_output=True, text=True, timeout=timeout, env=env, check=False)
            step = {"label": label, "code": done.returncode, "stderr": rapids_clean(done.stderr), "stdout": rapids_clean(done.stdout, 500)}
        except subprocess.TimeoutExpired:
            step, done = {"label": label, "code": None, "stderr": f"timeout after {timeout}s", "stdout": ""}, None
        except OSError as error:
            step, done = {"label": label, "code": None, "stderr": f"{type(error).__name__}", "stdout": ""}, None
        rapids_state["steps"].append(step)
        return done


    def rapids_env():
        keep = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "CUDA_VISIBLE_DEVICES")
        return {k: os.environ[k] for k in keep if k in os.environ}  # no PYTHONPATH/PIP_*; no LD_LIBRARY_PATH edits


    def rapids_block(status, reason, code=None):
        rapids_state.update(status=status, reason=rapids_clean(reason, 400), failure_code=code)
        return status


    def rapids_bootstrap():
        """All locals stay inside this function so no generic names leak into other notebook cells."""
        rapids_python = None
        rapids_requested_packages = RAPIDS_PACKAGES + (["cuvs-cu13==26.8.*"] if os.environ.get("ATALLA_RAPIDS_WITH_CUVS") == "1" else [])
        rapids_state["with_cuvs"] = len(rapids_requested_packages) > len(RAPIDS_PACKAGES)
        rapids_state["started_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        rapids_requested = os.environ.get("ATALLA_ENABLE_GPU") == "1" or os.environ.get("ATALLA_ENGINE", "").lower() == "gpu"
        rapids_cpu_only = os.environ.get("ATALLA_CPU_ONLY") == "1" or os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1")
        if not rapids_requested:
            rapids_block("NOT_REQUESTED", "GPU not requested: set ATALLA_ENABLE_GPU=1 once before the first cell to opt in")
        elif rapids_cpu_only:
            rapids_block("CPU_ONLY_MODE", "ATALLA_CPU_ONLY=1 or CUDA_VISIBLE_DEVICES is empty; no GPU process is started")
        elif sys.version_info[:2] != (3, 13):
            rapids_block("INCOMPATIBLE", "Python 3.13 required")
        else:
            smi = rapids_run("nvidia-smi", ["nvidia-smi", "--query-gpu=name,driver_version,compute_cap", "--format=csv,noheader"],
                             RAPIDS_TIMEOUTS["smi"], rapids_env())
            if smi is None or smi.returncode != 0 or not smi.stdout.strip():
                rapids_block("GPU_UNAVAILABLE", (smi.stderr if smi else "nvidia-smi unavailable") or "no output",
                             rapids_failure_code(smi.stderr if smi else "no device"))
            else:
                gpu_name, gpu_driver, gpu_cap = [p.strip() for p in smi.stdout.splitlines()[0].split(",")]
                rapids_state["status"] = "RUNNING"
                rapids_state["gpu"] = {"name": gpu_name, "driver": gpu_driver, "compute_capability": gpu_cap,
                                       "profile_tested_on_this_capability": gpu_cap == "12.0"}
                identity = hashlib.sha256(json.dumps({"profile": RAPIDS_PROFILE, "requested": rapids_requested_packages, "observed": RAPIDS_OBSERVED,
                                                      "python": platform.python_version(), "machine": platform.machine(),
                                                      "capability": gpu_cap, "driver": gpu_driver}, sort_keys=True).encode()).hexdigest()
                rapids_root = (Path(tempfile.gettempdir()) / f"atalla-rapids-{identity[:16]}").resolve()
                rapids_state.update(dir=str(rapids_root), identity=identity)
                rapids_venv_python = rapids_root / "venv" / "bin" / "python"
                marker_ok, marker_blocked = rapids_root / "verified.json", rapids_root / "blocked.json"
                marker_installed = rapids_root / "installed.json"  # written once the hash-pinned install and `pip check` succeeded
                reprobe = (os.environ.get("ATALLA_RAPIDS_REPROBE") == "1" and os.environ.get("ATALLA_RAPIDS_RETRY") != "1"
                           and marker_installed.exists() and rapids_venv_python.is_file())  # probes only: no reinstall, no download
                rapids_state["reprobe"] = reprobe
                if marker_blocked.exists() and os.environ.get("ATALLA_RAPIDS_RETRY") != "1" and not reprobe:
                    blocked = json.loads(marker_blocked.read_text())
                    rapids_block("BLOCKED", "an earlier install in this session failed its probes; set ATALLA_RAPIDS_RETRY=1 to retry: "
                                 + blocked.get("reason", ""), blocked.get("failure_code"))
                else:
                    if rapids_root.exists() and not reprobe and not (marker_ok.exists() and rapids_venv_python.is_file()):
                        shutil.rmtree(rapids_root)  # incomplete or retried environment: never reuse it
                    if reprobe:
                        marker_blocked.unlink(missing_ok=True)
                    reuse = reprobe or (marker_ok.exists() and rapids_venv_python.is_file())
                    rapids_root.mkdir(parents=True, exist_ok=True)
                    if not reuse:
                        (rapids_root / "constraints.txt").write_text("".join(f"{n}=={v}\n" for n, v in RAPIDS_OBSERVED.items()))
                        made = rapids_run("venv", [sys.executable, "-m", "venv", rapids_root / "venv"], RAPIDS_TIMEOUTS["venv"], rapids_env())
                        pip = [rapids_venv_python, "-m", "pip", "install", "--no-cache-dir", "--extra-index-url", "https://pypi.nvidia.com"]
                        dry = made and made.returncode == 0 and rapids_run(
                            "pip dry-run", pip + ["--dry-run", "--report", rapids_root / "resolution.json", "-c", rapids_root / "constraints.txt"]
                            + rapids_requested_packages, RAPIDS_TIMEOUTS["resolve"], rapids_env())
                        lines, bad = [], []
                        if dry and dry.returncode == 0:
                            for item in json.loads((rapids_root / "resolution.json").read_text()).get("install", []):
                                meta, info = item["metadata"], item["download_info"]
                                digest = (info.get("archive_info", {}).get("hashes") or {}).get("sha256")
                                host = re.sub(r"^https://([^/]+)/.*$", r"\1", info.get("url", ""))
                                if not digest or host not in RAPIDS_INDEX_HOSTS or not info["url"].endswith(".whl"):
                                    bad.append(meta["name"])
                                lines.append(f'{meta["name"]}=={meta["version"]} --hash=sha256:{digest}\n')
                        if not lines or bad:
                            rapids_block("RESOLUTION_UNVERIFIED", f"dry-run failed or has unverifiable artifacts: {bad}",
                                         rapids_failure_code(" ".join(s["stderr"] for s in rapids_state["steps"][-2:])))
                        else:
                            (rapids_root / "requirements-hashed.txt").write_text("".join(sorted(lines)))
                            rapids_state["lock"] = {"file": "requirements-hashed.txt", "packages": len(lines), "scope": "resolved in this session only",
                                                    "sha256": hashlib.sha256("".join(sorted(lines)).encode()).hexdigest()}
                            installed = rapids_run("pip install (hash-pinned)", pip + ["--no-deps", "--require-hashes", "-r",
                                                   rapids_root / "requirements-hashed.txt"], RAPIDS_TIMEOUTS["install"], rapids_env())
                            checked = installed and installed.returncode == 0 and rapids_run(
                                "pip check", [rapids_venv_python, "-m", "pip", "check"], RAPIDS_TIMEOUTS["check"], rapids_env())
                            if not (installed and installed.returncode == 0 and checked and checked.returncode == 0):
                                rapids_block("INSTALL_FAILED", " ".join(s["stderr"] for s in rapids_state["steps"][-2:]),
                                             rapids_failure_code(" ".join(s["stderr"] for s in rapids_state["steps"][-2:])))
                            else:
                                marker_installed.write_text(json.dumps({"identity": identity, "requested": rapids_requested_packages}))
                                with (rapids_root / "requirements-resolved.txt").open("w") as handle:
                                    subprocess.run([str(rapids_venv_python), "-m", "pip", "freeze"], env=rapids_env(), stdout=handle, check=False, timeout=300)
                    if rapids_state["status"] == "RUNNING":  # nothing blocked it: probe (also revalidates a reused environment)
                        rapids_state["reused"] = reuse
                        for probe_name, probe_code in RAPIDS_PROBES.items():
                            outcome = rapids_run(f"probe {probe_name}", [rapids_venv_python, "-c", probe_code], RAPIDS_TIMEOUTS["probe"], rapids_env())
                            rapids_state["probes"][probe_name] = {"ok": bool(outcome and outcome.returncode == 0),
                                                                  "stderr": rapids_clean(outcome.stderr if outcome else "timeout or start failure", 600)}
                            print(probe_name, "PASS" if rapids_state["probes"][probe_name]["ok"] else "FAIL", rapids_state["probes"][probe_name]["stderr"][-200:], flush=True)
                        failed = [n for n, r in rapids_state["probes"].items() if not r["ok"]]
                        for dist in RAPIDS_OBSERVED:
                            done_v = rapids_run(f"version {dist}", [rapids_venv_python, "-c", f"import importlib.metadata as m; print(m.version({dist!r}))"], 60, rapids_env())
                            rapids_state["versions"][dist] = done_v.stdout.strip() if done_v and done_v.returncode == 0 else None
                        if failed:
                            code = rapids_failure_code(" ".join(rapids_state["probes"][n]["stderr"] for n in failed))
                            rapids_block("GPU_VALIDATION_FAILED", f"probes failed: {failed}", code)
                            marker_blocked.write_text(json.dumps({"reason": rapids_state["reason"], "failure_code": code}))
                            marker_ok.unlink(missing_ok=True)
                        else:
                            rapids_python = str(rapids_venv_python)
                            rapids_state.update(status="PASS", reason=None, python=rapids_python)
                            marker_ok.write_text(json.dumps({"identity": identity, "versions": rapids_state["versions"]}))
        rapids_state["ended_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        rapids_report = None
        if rapids_state["dir"]:
            rapids_report = Path(rapids_state["dir"]) / "rapids-bootstrap.json"
            rapids_report.write_text(json.dumps({"schema": "atalla.rapids-bootstrap/1", **rapids_state}, indent=2, default=str))
        print("RAPIDS status:", rapids_state["status"], "| profile:", RAPIDS_PROFILE, "| python:", "<venv>" if rapids_python else None)
        if rapids_state["reason"]:
            print("reason:", rapids_state["reason"])
        if rapids_state["dir"]:
            print("Evidence directory (inside the notebook session):", Path(rapids_state["dir"]).name)
        return rapids_python


    rapids_python = rapids_bootstrap()
    rapids_report = (Path(rapids_state["dir"]) / "rapids-bootstrap.json") if rapids_state["dir"] else None
    return (RAPIDS_PROFILE, rapids_clean, rapids_env, rapids_failure_code, rapids_python, rapids_report, rapids_state)


@app.cell
def _(Path, base64, datetime, hashlib, importlib, inspect, json, os, platform, re, shutil, subprocess, sys, traceback, zipfile):
    class NotebookExit(RuntimeError):
        """marimo-safe replacement for SystemExit; an int first argument is the intended exit code."""


    NOTEBOOK = "09-data-profiling-and-quality"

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
    SDK_PIN = "bc0e581da5c60dff10aebf4ae7ce8b3ae9bbb392"  # immutable commit this notebook set was validated against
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
      "commit": "bc0e581da5c60dff10aebf4ae7ce8b3ae9bbb392",
      "manifest": {
       "filename": "release-manifest.json",
       "sha256": "95f6a38af40e64a84f78fb27fb4436f259f63138b9b172aa2be62973d7ae0643",
       "url": "https://github.com/Atalla-AI/atalla/releases/download/v0.1.0-alpha.11/release-manifest.json"
      },
      "package": "atalla-ai",
      "repository": "Atalla-AI/atalla",
      "schema": "atalla.release-descriptor/1",
      "tag": "v0.1.0-alpha.11",
      "version": "0.1.0a11",
      "wheel": {
       "filename": "atalla_ai-0.1.0a11-py3-none-any.whl",
       "record_sha256": "55b363e09eceb52e2e9114732f9db1710258c8bf6e94a94ccfccf7c6e29494d7",
       "rows_sha256": "2c68362a15b14df3ea5ded189a6810267ad129e6fb59364d8f88afa31dfedb2a",
       "sha256": "42b4eb6be38126efdf21c46e6f4cc03887a561f5bdb07ea3135e5eae47ab0d96",
       "size": 132888,
       "url": "https://github.com/Atalla-AI/atalla/releases/download/v0.1.0-alpha.11/atalla_ai-0.1.0a11-py3-none-any.whl"
      }
     },
     "manifest_text": "{\n \"assets\": [\n  {\n   \"filename\": \"atalla_ai-0.1.0a11-py3-none-any.whl\",\n   \"sha256\": \"42b4eb6be38126efdf21c46e6f4cc03887a561f5bdb07ea3135e5eae47ab0d96\",\n   \"size\": 132888\n  },\n  {\n   \"filename\": \"atalla_ai-0.1.0a11.tar.gz\",\n   \"sha256\": \"2f8de681f693fea5b2691a07876d0e0997a993223d8c69c8ed318431c93be221\",\n   \"size\": 180525\n  },\n  {\n   \"filename\": \"release-validation.json\",\n   \"sha256\": \"647dec34604197d7c2df2ddc225c78af9e466be48b7b7955221e8d2a7804089f\",\n   \"size\": 401\n  },\n  {\n   \"filename\": \"compatibility-profiles.json\",\n   \"sha256\": \"7f1728318a39d83e9ad868653e2fe9c50b496b420232aa61f8e81e6c8408cbc8\",\n   \"size\": 2971\n  }\n ],\n \"attestation\": {\n  \"subject\": \"wheel and sdist\",\n  \"verify\": \"gh attestation verify <file> --repo Atalla-AI/atalla\"\n },\n \"build\": {\n  \"pure_python\": true,\n  \"run_id\": \"49203151641\",\n  \"runner\": \"ubuntu-24.04\",\n  \"workflow\": \"release\"\n },\n \"commit\": \"bc0e581da5c60dff10aebf4ae7ce8b3ae9bbb392\",\n \"hash_scope\": \"assets above; this file, SHA256SUMS and release-descriptor.json are not listed here (no circular hashes)\",\n \"package\": \"atalla-ai\",\n \"python\": \"3.13\",\n \"repository\": \"Atalla-AI/atalla\",\n \"schema\": \"atalla.release-manifest/1\",\n \"scope\": {\n  \"cpu_alpha\": true,\n  \"gpu_validated\": false,\n  \"stable\": false,\n  \"statement\": \"CPU alpha. No GPU validation of any profile. Full RAPIDS compatibility with molab is blocked or unknown. No GPU dependency is installed.\"\n },\n \"tag\": \"v0.1.0-alpha.11\",\n \"version\": \"0.1.0a11\"\n}\n"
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


    import csv
    import random

    ALLOW_SDK_INSTALL = False  # visible opt-in: set True to let this notebook add ONLY the verified atalla-ai release wheel (--no-deps) to this environment
    OUTPUT_ROOT = resolve_output_root()
    OUT, WORK = prepare_output(NOTEBOOK, OUTPUT_ROOT)
    ev = Evidence(NOTEBOOK, "cpu: SDK assess() on synthetic tickets, cross-checked with Polars and DuckDB", OUT)
    ev.set_backend("cpu", "cpu", gpu=False)
    return (ALLOW_SDK_INSTALL, NOTEBOOK, NotebookExit, OUT, OUTPUT_ROOT, WORK, csv, ev, random, require_sdk, sanitize, sha256_bytes, sha256_file)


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
def _(ALLOW_SDK_INSTALL, NotebookExit, OUTPUT_ROOT, WORK, csv, ev, json, random, require_sdk, sha256_file):
    atalla = require_sdk(ev, OUTPUT_ROOT, ALLOW_SDK_INSTALL)  # stops with DEPENDENCY_BLOCKED evidence if unusable
    print("SDK:", ev.data["sdk"])

    # ## Deterministic fixture
    # Counts below are derived by plain Python from the exact rows written to the CSV, so they do not
    # depend on the SDK, Polars or DuckDB.

    SEED = 20261212
    rng = random.Random(SEED)
    syllables = ["ka", "lo", "mi", "ra", "te", "vu", "no", "si", "pe", "da", "fu", "ge"]
    vocabulary = sorted({a + b + c for a in syllables for b in syllables for c in syllables[:6]})
    rng.shuffle(vocabulary)


    def sentence(words=18):
        return " ".join(rng.sample(vocabulary, words))


    categories = ["billing"] * 120 + ["technical"] * 50 + ["account"] * 20 + ["other"] * 10
    rng.shuffle(categories)
    rows = []
    for number, category in enumerate(categories, start=1):
        rows.append({"ticket_id": number, "category": category, "customer_message": sentence(),
                     "agent_reply": sentence(10), "priority_score": round(rng.uniform(1, 5), 2)})

    plan = list(range(len(rows)))
    rng.shuffle(plan)
    dup_sources, near_sources, email_rows, phone_rows, null_rows, blank_rows, null_reply_rows, outlier_rows = (
        plan[0:12], plan[12:17], plan[17:27], plan[27:33], plan[33:39], plan[39:47], plan[47:52], plan[52:56])
    for i in email_rows:
        rows[i]["customer_message"] += f" contact user{i}@example.org please"
    for i in phone_rows:
        rows[i]["customer_message"] += f" call 415-555-{1000 + i:04d} today"
    for i in null_rows:
        rows[i]["customer_message"] = None
    for i in blank_rows:
        rows[i]["agent_reply"] = "   "
    for i in null_reply_rows:
        rows[i]["agent_reply"] = None
    for i in outlier_rows:
        rows[i]["priority_score"] = 9999.0
    rows[plan[56]]["customer_message"] = "Привет, 你好 – café ünïcode ticket " + sentence(12)
    sources_snapshot = [dict(r) for r in rows]

    # exact duplicates (same ticket_id too) and lexical near duplicates (one word appended)
    for i in dup_sources:
        rows.append(dict(sources_snapshot[i]))
    for i in near_sources:
        near = dict(sources_snapshot[i])
        near["ticket_id"] = len(rows) + 1
        near["customer_message"] = (near["customer_message"] or "") + " thanks"
        rows.append(near)
    # the fixture is only honest if near-duplicate sources have text to be near
    if not all(sources_snapshot[i]["customer_message"] for i in near_sources):
        raise NotebookExit("fixture error: a near-duplicate source has no text")

    DATA = WORK / "tickets.csv"
    with open(DATA, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    ev.input("tickets.csv", DATA, rows=len(rows))
    print("rows written:", len(rows))

    # ## Independent expectations (pure Python)

    import re as _re


    def plain_expectations(rows):
        messages = [r["customer_message"] for r in rows]
        unique_rows = {tuple(r.items()) for r in rows}
        def shingle(text):
            words = _re.findall(r"\w+", (text or "").lower())
            if not words:
                return set()
            return {" ".join(words[i:i + 3]) for i in range(max(1, len(words) - 2))}

        sets = [shingle(m) for m in messages]
        near = set()
        for a in range(len(rows)):
            if not sets[a]:
                continue
            for b in range(a + 1, len(rows)):
                if sets[b] and len(sets[a] & sets[b]) / len(sets[a] | sets[b]) >= 0.8:
                    near.add((a, b))
        classes = {}
        for r in rows:
            classes[r["category"]] = classes.get(r["category"], 0) + 1
        text_blob = [str(r[c]) for r in rows for c in ("customer_message", "agent_reply") if r[c] is not None]
        return {
            "rows": len(rows),
            "duplicate_rows": len(rows) - len(unique_rows),
            "null_message": sum(r["customer_message"] is None for r in rows),
            "null_reply": sum(r["agent_reply"] is None for r in rows),
            "blank_reply": sum(r["agent_reply"] is not None and r["agent_reply"].strip() == "" for r in rows),
            "emails": sum(len(_re.findall(r"[\w.+-]+@example\.org", t)) for t in text_blob),
            "phones": sum(len(_re.findall(r"\b\d{3}-\d{3}-\d{4}\b", t)) for t in text_blob),
            "outliers": sum(r["priority_score"] > 1000 for r in rows),
            "classes": classes,
            "near_pairs": near,
        }


    expected = plain_expectations(rows)
    print({k: v for k, v in expected.items() if k != "near_pairs"}, "near pairs:", len(expected["near_pairs"]))

    # ## Real SDK assessment (read-only)

    before_hash = sha256_file(DATA)
    before_listing = sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in WORK.iterdir())
    from atalla.quality.assess import assess

    report = ev.guarded("assess", assess, DATA, "category", "customer_message")
    after_hash = sha256_file(DATA)
    after_listing = sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in WORK.iterdir())

    ev.check("assess() returned a report", isinstance(report, dict))
    report = report or {"profile": {"column_stats": []}, "pii_candidates": {}, "outliers": {},
                        "imbalance": None, "near_duplicates": []}
    profile = report["profile"]
    stats = {c["name"]: c for c in profile.get("column_stats", [])}

    # ## Checks: SDK vs independent counts

    import duckdb
    import polars as pl

    frame = pl.read_csv(DATA, infer_schema_length=10_000)
    con = duckdb.connect()
    duck = con.execute(
        "SELECT count(*), count(customer_message), count(agent_reply) FROM read_csv(?, header=true)",
        [str(DATA)]).fetchone()
    duck_distinct = con.execute(
        "SELECT count(*) FROM (SELECT DISTINCT * FROM read_csv(?, header=true))", [str(DATA)]).fetchone()[0]
    duck_classes = dict(con.execute(
        "SELECT category, count(*) FROM read_csv(?, header=true) GROUP BY 1", [str(DATA)]).fetchall())
    con.close()

    ev.check("row count: SDK == plain == polars == duckdb",
             profile.get("rows") == expected["rows"] == frame.height == duck[0], sdk=profile.get("rows"))
    ev.check("exact duplicate rows: SDK == plain == polars == duckdb",
             profile.get("duplicate_rows") == expected["duplicate_rows"] == frame.height - frame.unique().height
             == duck[0] - duck_distinct, sdk=profile.get("duplicate_rows"), plain=expected["duplicate_rows"])
    ev.check("null customer_message count matches",
             stats.get("customer_message", {}).get("nulls") == expected["null_message"]
             == frame["customer_message"].null_count() == duck[0] - duck[1])
    ev.check("null agent_reply count matches",
             stats.get("agent_reply", {}).get("nulls") == expected["null_reply"]
             == frame["agent_reply"].null_count() == duck[0] - duck[2])
    ev.check("blank (whitespace-only) reply count matches",
             stats.get("agent_reply", {}).get("blank") == expected["blank_reply"])
    sdk_classes = {c["value"]: c["count"] for c in (report["imbalance"] or {}).get("classes", [])}
    polars_classes = dict(frame.group_by("category").len().rows())
    ev.check("category distribution: SDK == plain == polars == duckdb",
             sdk_classes == expected["classes"] == polars_classes == duck_classes, sdk=sdk_classes)
    counts = sorted(expected["classes"].values())
    ev.check("imbalance ratio is majority/minority",
             abs(((report["imbalance"] or {}).get("majority_to_minority") or 0) - counts[-1] / counts[0]) < 1e-9)
    pii = report["pii_candidates"]
    ev.check("EMAIL candidates equal injected+counted emails", pii.get("EMAIL", 0) == expected["emails"],
             sdk=pii.get("EMAIL"), plain=expected["emails"])
    ev.check("PHONE candidates equal injected+counted phones", pii.get("PHONE", 0) == expected["phones"],
             sdk=pii.get("PHONE"), plain=expected["phones"])
    ev.check("no unexpected PII kinds on clean fixture", set(pii) <= {"EMAIL", "PHONE"}, kinds=sorted(pii))
    ev.check("outlier structure: injected extremes are the IQR outliers",
             report["outliers"].get("priority_score", {}).get("count") == expected["outliers"],
             sdk=report["outliers"].get("priority_score", {}).get("count"), plain=expected["outliers"])
    sdk_near = {(p["row"], p["other_row"]) for p in report["near_duplicates"] or []}
    ev.check("near-duplicate pairs match brute-force Jaccard >= 0.8 reference",
             sdk_near == expected["near_pairs"], sdk=len(sdk_near), reference=len(expected["near_pairs"]))
    ev.check("read-only: CSV SHA-256 unchanged", before_hash == after_hash)
    ev.check("read-only: no files created or modified next to the CSV", before_listing == after_listing)

    # ## Limits and error paths

    from atalla.exceptions import AtallaError

    big = WORK / "big.csv"
    with open(big, "w", newline="", encoding="utf-8") as handle:
        handle.write("ticket_id,category,customer_message\n")
        for n in range(20_001):
            handle.write(f"{n},c{n % 3},message number {n}\n")
    big_report = ev.guarded("assess above near-duplicate limit", assess, big, "category", "customer_message")
    ev.check("near-duplicate scan is skipped (and says so) above the row limit",
             bool(big_report) and big_report["near_duplicates"] is None
             and any("skipped" in n for n in big_report["notes"]))


    def raises(function, *args):
        try:
            function(*args)
        except AtallaError:
            return True
        except Exception:
            return False
        return False


    ev.check("missing file raises an AtallaError", raises(assess, WORK / "missing.csv"))
    (WORK / "notes.txt").write_text("not a dataset")
    ev.check("unsupported file type raises an AtallaError", raises(assess, WORK / "notes.txt"))
    ev.check("unknown label column raises an AtallaError", raises(assess, DATA, "no_such_column"))
    ev.skip("optional cuDF profiling experiment", "intentionally not part of 09; the first cell prepares RAPIDS in a separate environment that this CPU profiling does not use")

    # ## Evidence

    summary_path = WORK / "profile-summary.json"
    summary_path.write_text(json.dumps({
        "rows": profile.get("rows"), "duplicate_rows": profile.get("duplicate_rows"),
        "pii_candidates": pii, "classes": sdk_classes, "near_pairs": len(sdk_near),
        "outliers": {k: v["count"] for k, v in report["outliers"].items()},
    }, indent=2, sort_keys=True))
    ev.artifact(summary_path, "profile-summary", rows=None)
    ev.limit("PII detection is pattern based (e-mail, phone and a few more); it is not anonymization.")
    ev.limit("Synthetic data only; says nothing about real-data quality or GPU behavior.")
    ev.finalize("PASS")
    ev.write()
    print(ev.summary())
    return (DATA, expected, report)


@app.cell
def _(DATA, NOTEBOOK, OUT, Path, RAPIDS_PROFILE, WORK, ev, expected, json, os, rapids_clean, rapids_env, rapids_failure_code, rapids_python, rapids_report, rapids_state, report, sanitize, sha256_bytes, sha256_file, subprocess, zipfile):
    LOCK_FILES = ("rapids-bootstrap.json", "requirements-hashed.txt", "requirements-resolved.txt", "constraints.txt", "resolution.json")  # notebook 09
    LOCK_PATTERNS = ("rapids-bootstrap.json", "requirements-hashed.txt", "requirements-resolved.txt", "constraints*.txt", "resolution*.json")


    def gpu_collect_lock_files(gpu_dir):
        """Copy the first cell's session records (<= 3 MiB each) next to the evidence so they can be downloaded.
        They describe THIS session's resolution; they are not a lock that works in other sessions."""
        copied = []
        source = Path(rapids_state["dir"]) if rapids_state.get("dir") else None
        if source is None or not source.is_dir():
            return copied
        for pattern in LOCK_PATTERNS:
            for item in sorted(source.glob(pattern)):
                if item.is_file() and not item.is_symlink() and item.stat().st_size <= 3 * 1024 * 1024:
                    target = gpu_dir / ("lock-" + item.name)
                    target.write_bytes(item.read_bytes())
                    copied.append(target)
        return copied


    # ---- shared helpers of the GPU stage cells (notebooks 10, 11, 12): evidence schema atalla.rapids-integration/2 ----
    def gpu_new_stage(scope, kind):
        """A /2 evidence document. ``kind`` says what is being validated (see notebook 15 for how it is read)."""
        requested = rapids_state["status"] not in ("NOT_REQUESTED", "CPU_ONLY_MODE")
        sdk_data = ev.data["sdk"] or {}
        stage = {"schema": "atalla.rapids-integration/2", "notebook": NOTEBOOK, "validation_kind": kind, "scope": scope,
                 "status": "GPU_NOT_RUN", "reason": None, "bootstrap_status": rapids_state["status"],
                 "failure_code": rapids_state.get("failure_code"),
                 "backend": {"requested": "gpu" if requested else "cpu", "actual": None},
                 "sdk": {"version": sdk_data.get("version"), "commit": sdk_data.get("commit"), "pin": sdk_data.get("pin"),
                         "commit_verified": (sdk_data.get("provenance") or {}).get("commit_verified")},
                 "cpu_evidence_sha256": sha256_file(OUT / "evidence.json") if (OUT / "evidence.json").is_file() else None,
                 "notebook_source_sha256": ev.data.get("notebook_source_sha256"),
                 "inputs": [{"name": i.get("name"), "sha256": i.get("sha256"), "rows": i.get("rows")} for i in ev.data.get("inputs", [])],
                 "worker_source_sha256": None, "bootstrap": None, "checks": [], "operations": [], "files": []}
        if rapids_report is not None and Path(rapids_report).is_file():
            stage["bootstrap"] = {"sha256": sha256_file(rapids_report), "profile": RAPIDS_PROFILE, "lock": rapids_state.get("lock"),
                                  "versions": rapids_state.get("versions"), "reused": rapids_state.get("reused"), "gpu": rapids_state.get("gpu"),
                                  "tiers": rapids_state.get("tiers"), "plan": rapids_state.get("plan"),
                                  "same_environment": rapids_state.get("same_environment"),
                                  "pip_check_before": (rapids_state.get("baseline_pip_check") or {}).get("sha256"),
                                  "pip_check_after": (rapids_state.get("after_pip_check") or {}).get("sha256")}
        return stage


    def gpu_check(stage, name, condition, **observed):
        stage["checks"].append({"name": name, "passed": bool(condition), "observed": sanitize(observed) if observed else None})
        return bool(condition)


    def gpu_worker_env():
        """Point the SDK at the worker interpreter for the duration of a stage: "current" (this notebook's own environment) after the
        native dependency cell, or the venv interpreter of notebook 09's first cell. Returns the saved values."""
        saved = {k: os.environ.get(k) for k in ("ATALLA_RAPIDS_PYTHON", "ATALLA_CPU_ONLY")}
        os.environ["ATALLA_RAPIDS_PYTHON"] = rapids_python
        os.environ.pop("ATALLA_CPU_ONLY", None)
        return saved


    def gpu_restore_env(saved):
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


    def gpu_finish(stage, extra_files=()):
        """Compute the status from the checks (never from 'no exception'), write the JSON and a ZIP, return the stage."""
        gpu_dir = OUT / "rapids-integration"
        gpu_dir.mkdir(parents=True, exist_ok=True)
        passed = sum(c["passed"] for c in stage["checks"])
        stage["counts"] = {"checks": len(stage["checks"]), "passed": passed, "failed": len(stage["checks"]) - passed}
        if stage["status"] == "GPU_NOT_RUN" and stage["checks"]:
            stage["status"] = "GPU_INTEGRATION_PASS" if passed == len(stage["checks"]) else "GPU_INTEGRATION_FAILED"
        if stage["status"] == "GPU_INTEGRATION_PASS" and any(op.get("actual_backend") not in ("rapids-worker-gpu", "cupy-gpu", "cuvs-gpu", "cudf-gpu", "rapids-diagnostic-gpu") for op in stage["operations"]):
            stage["status"] = "GPU_INTEGRATION_FAILED"  # something ran on the CPU: that is never a GPU pass
            stage["reason"] = "an operation did not run on the GPU"
        extra_files = list(extra_files) + gpu_collect_lock_files(gpu_dir)
        stage["files"] = [{"name": p.name, "sha256": sha256_file(p), "bytes": p.stat().st_size} for p in map(Path, extra_files)]
        target = gpu_dir / "rapids-integration.json"
        target.write_text(json.dumps(sanitize(stage), indent=2))
        with zipfile.ZipFile(gpu_dir / "rapids-integration-evidence.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
            bundle.write(target, target.name)
            for item in map(Path, extra_files):
                bundle.write(item, item.name)
        print("GPU stage:", stage["status"], stage.get("counts"), "|", [(o["op"], o.get("actual_backend"), o["status"]) for o in stage["operations"]])
        return stage


    def gpu_operation(stage, op, call, compare):
        """Run one SDK worker call; record requested/actual backend and whether it equals the CPU reference."""
        record = {"op": op, "requested_backend": "rapids-worker-gpu", "actual_backend": None, "status": "FAILED", "same_as_cpu": None}
        try:
            outcome, extra = call()
            record.update(actual_backend=extra["rapids"].get("backend") or "rapids-worker-gpu", rapids=sanitize(extra["rapids"]))
            record["same_as_cpu"] = bool(compare(outcome))
            record["status"] = "PASS" if record["same_as_cpu"] else "FAILED"
        except Exception as error:
            record.update(status="UNAVAILABLE" if type(error).__name__ == "EngineUnavailableError" else "FAILED",
                          reason=sanitize(f"{type(error).__name__}: {error}")[:300])
        stage["operations"].append(record)
        gpu_check(stage, f"{op}: GPU result equals the CPU reference", record["status"] == "PASS", status=record["status"], reason=record.get("reason"))
        return record


    # ---- GPU stage 09: independent RAPIDS cross-check of the CPU-validated fixture + SDK worker dispatch ----
    # Scope: GPU operations on the SAME synthetic fixture (linked by dataset SHA-256), run in the RAPIDS interpreter
    # prepared by the first cell. The cross-check is not the SDK's GPU backend, not a benchmark, not cuVS and not
    # real-data validation. The SDK worker dispatch below IS the SDK backend (needs atalla-ai >= 0.1.0a3).
    def gpu09_run():
        child_source = r'''
    import sys
    import json
    import time
    import math
    import re
    import hashlib
    import traceback
    import importlib.metadata as metadata
    from pathlib import Path

    csv_path = Path(sys.argv[1])
    reference_path = Path(sys.argv[2])
    result_path = Path(sys.argv[3])

    reference = json.loads(reference_path.read_text())

    evidence = {
        "schema": "atalla.rapids-integration/1",
        "status": "NOT_RUN",
        "python": sys.version,
        "sdk_version": reference["sdk_version"],
        "sdk_commit": reference["sdk_commit"],
        "sdk_commit_verified": reference["sdk_commit_verified"],
        "dataset_sha256": reference["dataset_sha256"],
        "gpu": {},
        "packages": {},
        "checks": [],
        "errors": [],
        "scope": (
            "Independent RAPIDS GPU operations on "
            "Atalla's CPU-validated synthetic dataset"
        ),
    }

    def verify(label, condition, observed=None):
        passed = bool(condition)

        evidence["checks"].append({
            "name": label,
            "passed": passed,
            "observed": observed,
        })

        print(
            "[PASS]" if passed else "[FAIL]",
            label,
            observed if observed is not None else "",
            flush=True,
        )

        return passed


    def run_stage(label, operation):
        started = time.perf_counter()

        try:
            operation()
            cp.cuda.runtime.deviceSynchronize()

            print(
                label,
                "completed in",
                round(time.perf_counter() - started, 4),
                "seconds",
                flush=True,
            )

        except Exception as exc:
            evidence["errors"].append({
                "stage": label,
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            })

            verify(
                label + " execution",
                False,
                str(exc),
            )


    try:
        import cupy as cp
        import cudf
        import rmm
        import numpy as np

        assert sys.version_info[:2] == (3, 13)

        # ------------------------------------------------
        # 01. Hardware verification
        # ------------------------------------------------

        device = cp.cuda.Device(0)

        with device:
            properties = cp.cuda.runtime.getDeviceProperties(0)

            gpu_name = properties["name"]

            if isinstance(gpu_name, bytes):
                gpu_name = gpu_name.decode()

            free_memory, total_memory = (
                cp.cuda.runtime.memGetInfo()
            )

            evidence["gpu"] = {
                "name": gpu_name,
                "compute_capability": str(
                    device.compute_capability
                ),
                "total_memory_gib": round(
                    total_memory / 1024**3, 2
                ),
                "free_memory_gib": round(
                    free_memory / 1024**3, 2
                ),
                "driver_version": (
                    cp.cuda.runtime.driverGetVersion()
                ),
                "runtime_version": (
                    cp.cuda.runtime.runtimeGetVersion()
                ),
            }

            print(
                json.dumps(evidence["gpu"], indent=2),
                flush=True,
            )

        verify(
            "NVIDIA CUDA device available",
            cp.cuda.runtime.getDeviceCount() >= 1,
        )

        verify(
            "Blackwell compute capability SM120",
            str(device.compute_capability) == "120",
            str(device.compute_capability),
        )

        verify(
            "Expected RTX PRO 6000 GPU",
            "RTX PRO 6000" in gpu_name.upper(),
            gpu_name,
        )

        verify(
            "Input CSV matches Atalla reference",
            hashlib.sha256(
                csv_path.read_bytes()
            ).hexdigest() == reference["dataset_sha256"],
        )

        for distribution in (
            "cudf-cu13",
            "rmm-cu13",
            "cudf-polars-cu13",
            "dask-cudf-cu13",
            "cuml-cu13",
            "cugraph-cu13",
            "cupy-cuda13x",
            "polars",
            "pyarrow",
            "numpy",
        ):
            try:
                evidence["packages"][distribution] = (
                    metadata.version(distribution)
                )
            except metadata.PackageNotFoundError:
                evidence["packages"][distribution] = None

        # ------------------------------------------------
        # 02. Load the actual Atalla dataset with cuDF
        # ------------------------------------------------

        df = cudf.read_csv(
            str(csv_path),
            keep_default_na=False,
            na_values=[""],
        )

        cp.cuda.runtime.deviceSynchronize()

        # ------------------------------------------------
        # 03. cuDF profiling and data quality
        # ------------------------------------------------

        def cudf_validation():

            row_count = len(df)

            duplicate_count = (
                row_count - len(df.drop_duplicates())
            )

            null_messages = int(
                df["customer_message"].isna().sum()
            )

            null_replies = int(
                df["agent_reply"].isna().sum()
            )

            blank_replies = int(
                (
                    df["agent_reply"].notna()
                    & (
                        df["agent_reply"].fillna("")
                        .str.strip() == ""
                    )
                ).sum()
            )

            category_counts = {
                str(k): int(v)
                for k, v in df["category"]
                .value_counts()
                .to_pandas()
                .items()
            }

            verify(
                "cuDF row count equals Atalla SDK",
                row_count == reference["sdk_rows"],
                row_count,
            )

            verify(
                "cuDF exact duplicates equal Atalla SDK",
                duplicate_count == reference["sdk_duplicates"],
                duplicate_count,
            )

            verify(
                "cuDF null customer messages",
                null_messages == reference["null_message"],
                null_messages,
            )

            verify(
                "cuDF null agent replies",
                null_replies == reference["null_reply"],
                null_replies,
            )

            verify(
                "cuDF whitespace-only replies",
                blank_replies == reference["blank_reply"],
                blank_replies,
            )

            verify(
                "cuDF category distribution",
                category_counts == reference["classes"],
                category_counts,
            )

            email_count = 0
            phone_count = 0

            for column in (
                "customer_message",
                "agent_reply",
            ):
                messages = df[column].fillna("")

                email_count += int(
                    messages.str.count(
                        r"[\w.+-]+@example\.org"
                    ).sum()
                )

                phone_count += int(
                    messages.str.count(
                        r"\b\d{3}-\d{3}-\d{4}\b"
                    ).sum()
                )

            verify(
                "cuDF fixture email pattern count",
                email_count == reference["emails"],
                email_count,
            )

            verify(
                "cuDF fixture phone pattern count",
                phone_count == reference["phones"],
                phone_count,
            )

        run_stage("cuDF data profiling", cudf_validation)

        # ------------------------------------------------
        # 04. CuPy GPU numerical validation
        # ------------------------------------------------

        def cupy_validation():

            values = cp.asarray(
                df["priority_score"].to_cupy()
            )

            outliers = int(
                cp.count_nonzero(values > 1000).item()
            )

            verify(
                "CuPy injected extreme values",
                outliers == reference["outliers"],
                outliers,
            )

            quantiles = cp.percentile(
                values,
                cp.asarray([25.0, 75.0]),
            )

            q1 = quantiles[0]
            q3 = quantiles[1]
            iqr = q3 - q1

            iqr_outliers = int(
                cp.count_nonzero(
                    (values < q1 - 1.5 * iqr)
                    | (values > q3 + 1.5 * iqr)
                ).item()
            )

            verify(
                "CuPy IQR outlier detection",
                iqr_outliers == reference["outliers"],
                iqr_outliers,
            )

            verify(
                "CuPy finite numerical mean",
                bool(cp.isfinite(values.mean()).item()),
                float(values.mean().item()),
            )

        run_stage("CuPy numerical analysis", cupy_validation)

        # ------------------------------------------------
        # 05. RMM GPU allocation
        # ------------------------------------------------

        def rmm_validation():

            allocation_size = 16 * 1024 * 1024

            buffer = rmm.DeviceBuffer(
                size=allocation_size
            )

            verify(
                "RMM device allocation",
                buffer.ptr != 0
                and buffer.size == allocation_size,
                {
                    "allocated_bytes": buffer.size
                },
            )

            del buffer

        run_stage("RMM memory allocation", rmm_validation)

        # ------------------------------------------------
        # 06. cuDF-Polars GPU aggregation
        # ------------------------------------------------

        def polars_validation():

            import polars as pl

            # Create the Polars frame on CPU.
            # The group-by operation must execute on GPU.

            lf = pl.read_csv(
                str(csv_path)
            ).lazy()

            gpu_categories = (
                lf.group_by("category")
                .agg(
                    pl.len().alias("total")
                )
                .collect(
                    engine=pl.GPUEngine(
                        raise_on_fail=True
                    )
                )
            )

            observed = {
                str(category): int(total)
                for category, total
                in gpu_categories.rows()
            }

            verify(
                "cuDF-Polars GPU category aggregation",
                observed == reference["classes"],
                observed,
            )

        run_stage(
            "cuDF-Polars GPU engine",
            polars_validation,
        )

        # ------------------------------------------------
        # 07. Dask-cuDF partitioned processing
        # ------------------------------------------------

        def dask_validation():

            import dask
            import dask_cudf

            distributed_frame = (
                dask_cudf.from_cudf(
                    df,
                    npartitions=4,
                )
            )

            # No external cluster or persistent service.
            with dask.config.set(
                scheduler="synchronous"
            ):
                totals = (
                    distributed_frame
                    .groupby("category")
                    .size()
                    .compute()
                )

                observed = {
                    str(k): int(v)
                    for k, v in totals
                    .to_pandas()
                    .items()
                }

            verify(
                "Dask-cuDF category aggregation",
                observed == reference["classes"],
                observed,
            )

            verify(
                "Dask-cuDF four partitions",
                distributed_frame.npartitions == 4,
                distributed_frame.npartitions,
            )

        run_stage(
            "Dask-cuDF processing",
            dask_validation,
        )

        # ------------------------------------------------
        # 08. cuML clustering
        # ------------------------------------------------

        def cuml_validation():

            from cuml.cluster import KMeans

            scores = df[
                "priority_score"
            ].to_cupy().astype(
                cp.float32
            ).reshape(-1, 1)

            model = KMeans(
                n_clusters=2,
                random_state=42,
                n_init=10,
                output_type="cupy",
            )

            labels = cp.asarray(
                model.fit_predict(scores)
            ).reshape(-1)

            centers = cp.asarray(
                model.cluster_centers_
            ).reshape(-1)

            extreme_cluster = cp.argmax(centers)

            detected = labels == extreme_cluster

            reference_mask = (
                scores.reshape(-1) > 1000
            )

            detected_count = int(
                detected.sum().item()
            )

            verify(
                "cuML clustering output size",
                labels.size == reference["rows"],
                int(labels.size),
            )

            verify(
                "cuML extreme priority cluster",
                bool(
                    cp.array_equal(
                        detected,
                        reference_mask,
                    ).item()
                ),
                {
                    "detected": detected_count,
                    "centers": cp.asnumpy(
                        centers
                    ).tolist(),
                },
            )

        run_stage(
            "cuML GPU clustering",
            cuml_validation,
        )

        # ------------------------------------------------
        # 09. cuGraph ticket-category relationships
        # ------------------------------------------------

        def cugraph_validation():

            import cugraph

            category_codes = df[
                "category"
            ].astype("category").cat.codes

            edges = cudf.DataFrame({
                "src": category_codes.astype(
                    "int32"
                ),
                "dst": (
                    df["ticket_id"] + 1000
                ).astype("int32"),
            }).drop_duplicates()

            graph = cugraph.Graph(
                directed=False
            )

            graph.from_cudf_edgelist(
                edges,
                source="src",
                destination="dst",
                store_transposed=True,
            )

            pagerank = cugraph.pagerank(
                graph,
                max_iter=200,
                tol=1e-6,
            )

            expected_vertices = (
                int(df["ticket_id"].nunique())
                + int(df["category"].nunique())
            )

            verify(
                "cuGraph expected graph vertex count",
                len(pagerank) == expected_vertices,
                len(pagerank),
            )

            rank_sum = float(
                pagerank["pagerank"].sum()
            )

            verify(
                "cuGraph PageRank probability mass",
                math.isclose(
                    rank_sum,
                    1.0,
                    abs_tol=1e-4,
                ),
                rank_sum,
            )

            verify(
                "cuGraph nonnegative PageRank",
                bool(
                    (pagerank["pagerank"] >= 0)
                    .all()
                ),
            )

        run_stage(
            "cuGraph GPU graph analytics",
            cugraph_validation,
        )

        # ------------------------------------------------
        # 10. CuPy Jaccard near-duplicate detection
        # ------------------------------------------------

        def jaccard_validation():

            # CPU tokenization, GPU similarity computation.

            messages = df[
                "customer_message"
            ].fillna("").to_arrow().to_pylist()

            shingle_sets = []

            for message in messages:

                words = re.findall(
                    r"\w+",
                    message.lower(),
                )

                shingles = {
                    " ".join(words[i:i+3])
                    for i in range(
                        max(1, len(words) - 2)
                    )
                } if words else set()

                shingle_sets.append(shingles)

            vocabulary = sorted(
                set().union(*shingle_sets)
            )

            index = {
                token: idx
                for idx, token
                in enumerate(vocabulary)
            }

            host_matrix = np.zeros(
                (
                    len(messages),
                    len(vocabulary),
                ),
                dtype=np.float32,
            )

            for row_index, shingles in enumerate(
                shingle_sets
            ):
                for token in shingles:
                    host_matrix[
                        row_index,
                        index[token],
                    ] = 1.0

            gpu_matrix = cp.asarray(host_matrix)

            intersections = (
                gpu_matrix @ gpu_matrix.T
            )

            sizes = gpu_matrix.sum(axis=1)

            unions = (
                sizes[:, None]
                + sizes[None, :]
                - intersections
            )

            # Jaccard >= 0.8, using exact comparison
            # for these small integer-valued counts.

            matches = cp.triu(
                (unions > 0)
                & (
                    5 * intersections
                    >= 4 * unions
                ),
                k=1,
            )

            gpu_pairs = cp.asnumpy(
                cp.argwhere(matches)
            ).tolist()

            observed_pairs = sorted(gpu_pairs)

            verify(
                "CuPy Jaccard near-duplicate pairs",
                observed_pairs == sorted(
                    reference["near_pairs"]
                ),
                len(observed_pairs),
            )

        run_stage(
            "CuPy GPU similarity",
            jaccard_validation,
        )

        # ------------------------------------------------
        # 11. Final integrity verification
        # ------------------------------------------------

        verify(
            "Atalla input CSV remains unchanged",
            hashlib.sha256(
                csv_path.read_bytes()
            ).hexdigest() == reference[
                "dataset_sha256"
            ],
        )

    except Exception as exc:

        evidence["errors"].append({
            "stage": "GPU initialization or input loading",
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        })

    finally:

        passed_count = sum(
            check["passed"]
            for check in evidence["checks"]
        )

        total_count = len(evidence["checks"])

        evidence["counts"] = {
            "checks": total_count,
            "passed": passed_count,
            "failed": total_count - passed_count,
        }

        evidence["status"] = (
            "GPU_INTEGRATION_PASS"
            if total_count > 0
            and passed_count == total_count
            and not evidence["errors"]
            else "GPU_INTEGRATION_FAILED"
        )

        result_path.write_text(
            json.dumps(
                evidence,
                indent=2,
                default=str,
            )
        )

        print(
            "\nFINAL STATUS:",
            evidence["status"],
            flush=True,
        )

        print(
            "Checks:",
            passed_count,
            "/",
            total_count,
            flush=True,
        )
    '''
        gpu_dir = OUT / "rapids-integration"
        gpu_dir.mkdir(parents=True, exist_ok=True)
        stage = {"schema": "atalla.rapids-integration/2", "notebook": NOTEBOOK, "scope": (
            "Independent RAPIDS operations on Atalla's CPU-validated synthetic fixture, plus SDK worker dispatch. "
            "Not a benchmark, not cuVS, not real-data validation."),
            "status": "GPU_NOT_RUN", "reason": None, "bootstrap_status": rapids_state["status"],
            "backend": {"requested": "gpu" if rapids_state["status"] != "NOT_REQUESTED" else "cpu", "actual": None},
            "sdk": None, "dataset_sha256": sha256_file(DATA), "cpu_evidence_sha256": sha256_file(OUT / "evidence.json"),
            "child_sha256": sha256_bytes(child_source.encode()), "bootstrap": None, "checks": [], "dispatch": [], "files": []}
        if rapids_report is not None and Path(rapids_report).is_file():
            stage["bootstrap"] = {"sha256": sha256_file(rapids_report), "profile": RAPIDS_PROFILE,
                                  "lock": rapids_state.get("lock"), "versions": rapids_state.get("versions"),
                                  "reused": rapids_state.get("reused"), "gpu": rapids_state.get("gpu")}
        if rapids_python is None:
            stage["reason"] = rapids_state.get("reason") or "no RAPIDS interpreter"
            stage["failure_code"] = rapids_state.get("failure_code")
            stage["files"] = [{"name": p.name, "sha256": sha256_file(p), "bytes": p.stat().st_size} for p in gpu_collect_lock_files(gpu_dir)]
            (gpu_dir / "rapids-integration.json").write_text(json.dumps(sanitize(stage), indent=2))
            print("GPU stage not run:", stage["status"], stage["reason"])
            return stage
        if ev.data["status"] != "PASS":
            stage.update(status="GPU_NOT_RUN", reason="the CPU validation of this notebook did not PASS; GPU stage refuses to run")
            (gpu_dir / "rapids-integration.json").write_text(json.dumps(sanitize(stage), indent=2))
            return stage
        sdk_data = ev.data["sdk"] or {}
        stage["sdk"] = {"version": sdk_data.get("version"), "commit": sdk_data.get("commit"), "pin": sdk_data.get("pin"),
                        "commit_verified": (sdk_data.get("provenance") or {}).get("commit_verified")}
        reference = {
            "rows": expected["rows"], "duplicate_rows": expected["duplicate_rows"], "null_message": expected["null_message"],
            "null_reply": expected["null_reply"], "blank_reply": expected["blank_reply"], "outliers": expected["outliers"],
            "classes": expected["classes"], "emails": expected["emails"], "phones": expected["phones"],
            "near_pairs": sorted([list(pair) for pair in expected["near_pairs"]]),
            "sdk_rows": report["profile"]["rows"], "sdk_duplicates": report["profile"]["duplicate_rows"],
            "sdk_commit": sdk_data.get("commit"), "sdk_version": sdk_data.get("version"),
            "sdk_commit_verified": (sdk_data.get("provenance") or {}).get("commit_verified"),
            "dataset_sha256": stage["dataset_sha256"]}
        (gpu_dir / "cpu-reference.json").write_text(json.dumps(reference, indent=2))
        (gpu_dir / "gpu_child.py").write_text(child_source)
        before = sha256_file(DATA)
        try:
            done = subprocess.run([rapids_python, "-I", str(gpu_dir / "gpu_child.py"), str(DATA),
                                   str(gpu_dir / "cpu-reference.json"), str(gpu_dir / "gpu-results.json")],
                                  capture_output=True, text=True, timeout=1800, env=rapids_env(), cwd=str(gpu_dir))
            child = {"returncode": done.returncode, "stderr": rapids_clean(done.stderr, 800)}
        except subprocess.TimeoutExpired:
            child = {"returncode": None, "stderr": "timeout after 1800s"}
        results_path = gpu_dir / "gpu-results.json"
        if child["returncode"] != 0 or not results_path.is_file():
            stage.update(status="GPU_INTEGRATION_FAILED", reason="the RAPIDS child process failed", child=child,
                         failure_code=rapids_failure_code(child["stderr"]))
        else:
            raw = json.loads(results_path.read_text())
            stage["checks"] = raw.get("checks", [])
            stage["counts"] = raw.get("counts")
            stage["gpu"] = raw.get("gpu")
            stage["packages"] = raw.get("packages")
            stage["child"] = child
            stage["child_status"] = raw.get("status")
            stage["backend"]["actual"] = "standalone-rapids-child"
            linked = (raw.get("dataset_sha256") == stage["dataset_sha256"] and raw.get("sdk_commit") == reference["sdk_commit"]
                      and sha256_file(DATA) == before)
            stage["linked_to_cpu_evidence"] = bool(linked)
            stage["status"] = "GPU_INTEGRATION_PASS" if raw.get("status") == "GPU_INTEGRATION_PASS" and linked else "GPU_INTEGRATION_FAILED"
        # --- SDK worker dispatch: the real SDK backend, compared with the same pipeline on the CPU --------------
        stage["dispatch"] = gpu09_dispatch()
        sdk_data = ev.data["sdk"] or {}
        stage["validation_kind"] = ["standalone_rapids", "sdk_worker"]
        stage["sdk"] = {"version": sdk_data.get("version"), "commit": sdk_data.get("commit"), "pin": sdk_data.get("pin"),
                        "commit_verified": (sdk_data.get("provenance") or {}).get("commit_verified")}
        stage["notebook_source_sha256"] = ev.data.get("notebook_source_sha256")
        stage["inputs"] = [{"name": i.get("name"), "sha256": i.get("sha256"), "rows": i.get("rows")} for i in ev.data.get("inputs", [])]
        stage["operations"] = [{"op": d["op"], "requested_backend": "rapids-worker-gpu", "actual_backend": d.get("backend"),
                                "status": d["status"], "same_as_cpu": d["status"] == "PASS"}
                               for d in stage["dispatch"] if d["op"] != "dispatch"]
        try:
            from atalla.engines import rapids as _sdk_rapids
            stage["worker_source_sha256"] = _sdk_rapids.worker_sha256()
        except Exception:
            stage["worker_source_sha256"] = None
        if any(d.get("status") == "FAILED" for d in stage["dispatch"]) and stage["status"] == "GPU_INTEGRATION_PASS":
            stage["status"] = "GPU_INTEGRATION_FAILED"
        gpu_collect_lock_files(gpu_dir)
        stage["files"] = [{"name": p.name, "sha256": sha256_file(p), "bytes": p.stat().st_size}
                          for p in sorted(gpu_dir.iterdir()) if p.is_file() and p.name != "rapids-integration.json"]
        (gpu_dir / "rapids-integration.json").write_text(json.dumps(sanitize(stage), indent=2))
        with zipfile.ZipFile(gpu_dir / "rapids-integration-evidence.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
            for name in ["rapids-integration.json", "gpu-results.json", "cpu-reference.json"] + ["lock-" + n for n in LOCK_FILES]:
                if (gpu_dir / name).is_file():
                    bundle.write(gpu_dir / name, name)
        print("GPU stage:", stage["status"], stage.get("counts"), "| dispatch:", [(d["op"], d["status"], d.get("backend")) for d in stage["dispatch"]])
        return stage


    def gpu09_dispatch():
        """Run filter + dedupe_exact through the SDK's RAPIDS worker and through the CPU; compare rejections."""
        try:
            from atalla.core import executor
            from atalla.engines import rapids as sdk_rapids
        except ImportError as error:
            return [{"op": "dispatch", "status": "SDK_WORKER_UNAVAILABLE", "reason": f"installed atalla-ai has no RAPIDS worker ({error.name})"}]
        spec = {"pipeline_id": "nb09-gpu-dispatch", "datasets": [{"id": "src", "path": DATA.name}],
                "nodes": [{"id": "load", "op": "load", "params": {"dataset": "src"}},
                          {"id": "dedupe", "op": "dedupe_exact", "params": {"columns": ["ticket_id", "category"]}},
                          {"id": "limit", "op": "filter", "params": {"column": "priority_score", "op": "lt", "value": 1000}}],
                "edges": [{"source": "load", "target": "dedupe"}, {"source": "dedupe", "target": "limit"}]}
        saved = {k: os.environ.get(k) for k in ("ATALLA_RAPIDS_PYTHON", "ATALLA_CPU_ONLY")}
        outcome = []
        try:
            runs = {}
            for label, preference in (("cpu", "cpu"), ("gpu", "gpu")):
                os.environ.pop("ATALLA_CPU_ONLY", None)
                if label == "gpu":
                    os.environ["ATALLA_RAPIDS_PYTHON"] = rapids_python
                else:
                    os.environ.pop("ATALLA_RAPIDS_PYTHON", None)
                    os.environ["ATALLA_CPU_ONLY"] = "1"
                runs[label] = executor.execute({**spec, "engine": {"preference": preference, "allow_cpu_fallback": True}}, WORK)
            rejected = {}
            for label, run in runs.items():
                lines = (WORK / "runs" / run["run_id"] / "rejections.jsonl").read_text().splitlines()
                rejected[label] = sorted((r["node_id"], r["row_id"]) for r in map(json.loads, lines))
            steps = {m["node_id"]: m for m in runs["gpu"]["history"]}
            for node_id, op in (("dedupe", "dedupe_exact"), ("limit", "filter")):
                step = steps[node_id]
                on_gpu = step["backend"] == "rapids-worker-gpu"
                same = [r for r in rejected["gpu"] if r[0] == node_id] == [r for r in rejected["cpu"] if r[0] == node_id]
                outcome.append({"op": op, "backend": step["backend"], "status": "PASS" if on_gpu and same else ("FAILED" if on_gpu else "FALLBACK"),
                                "same_rejections_as_cpu": same, "fallback_reason": sanitize(step.get("fallback_reason")),
                                "rapids": sanitize(step.get("rapids")), "rows_out": step["rows_out"]})
        except Exception as error:
            outcome.append({"op": "dispatch", "status": "FAILED", "reason": sanitize(f"{type(error).__name__}: {error}")[:300]})
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        return outcome


    gpu_stage = gpu09_run()
    return (gpu_stage,)


@app.cell
def _(NOTEBOOK, OUT, RAPIDS_PROFILE, ev, gpu_stage, mo, rapids_state):
    _zip = OUT / f"{NOTEBOOK}-evidence.zip"
    _data = ev.data
    _headline = (
        f"**{NOTEBOOK}: {_data['status']}** | checks {_data['counts']['passed']}/{_data['counts']['checks']}"
        f" | skipped {_data['counts']['skipped']} | GPU used: {_data['gpu']}"
    )
    _limits = "\n".join(f"- {_text}" for _text in _data["limits"]) or "- none recorded"
    _failed = ", ".join(ev.failed_checks()) or "none"
    _gpu_zip = OUT / "rapids-integration" / "rapids-integration-evidence.zip"
    _parts = [mo.md(f"**RAPIDS first cell:** {rapids_state['status']} (profile {RAPIDS_PROFILE}); "
                    f"**GPU stage:** {gpu_stage['status']}" + (f" - {gpu_stage['reason']}" if gpu_stage.get("reason") else ""))]
    if _gpu_zip.is_file():
        _parts.append(mo.download(data=_gpu_zip.read_bytes(), filename=_gpu_zip.name, mimetype="application/zip",
                                  label="Download GPU integration evidence ZIP"))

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
