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
    return (RAPIDS_PROFILE, rapids_python, rapids_report, rapids_state)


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
    SDK_PIN = "5cee2f2303740fa43ba4b35e785869072c67a01a"  # immutable commit this notebook set was validated against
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

    # ## Evidence

    ev.limit("Synthetic numeric vectors: no claim about real language-embedding quality.")
    ev.limit("Cosine similarity via inner product on unit vectors; the SDK's CPU path is quadratic and capped at 5000 rows.")
    ev.limit("This cell validates the CPU references only. cuVS runs in the isolated RAPIDS interpreter in the separate GPU stage below; nothing here validates cuVS.")
    ev.finalize("CPU_ONLY")
    ev.write()
    print(ev.summary())
    return (K, NOTEBOOK, OUT, base_list, ev, np, sanitize, sha256_file)


@app.cell
def _(K, NOTEBOOK, OUT, Path, RAPIDS_PROFILE, base_list, ev, json, np, os, rapids_python, rapids_report, rapids_state, sanitize, sha256_file, zipfile):
    LOCK_FILES = ("rapids-bootstrap.json", "requirements-hashed.txt", "requirements-resolved.txt", "constraints.txt", "resolution.json")


    def gpu_collect_lock_files(gpu_dir):
        """Copy the first cell's session records (<= 3 MiB each) next to the evidence so they can be downloaded.
        They describe THIS session's resolution; they are not a lock that works in other sessions."""
        copied = []
        source = Path(rapids_state["dir"]) if rapids_state.get("dir") else None
        if source is None or not source.is_dir():
            return copied
        for name in LOCK_FILES:
            item = source / name
            if item.is_file() and not item.is_symlink() and item.stat().st_size <= 3 * 1024 * 1024:
                target = gpu_dir / ("lock-" + name)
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
                                  "versions": rapids_state.get("versions"), "reused": rapids_state.get("reused"), "gpu": rapids_state.get("gpu")}
        return stage


    def gpu_check(stage, name, condition, **observed):
        stage["checks"].append({"name": name, "passed": bool(condition), "observed": sanitize(observed) if observed else None})
        return bool(condition)


    def gpu_worker_env():
        """Point the SDK at the first cell's RAPIDS interpreter for the duration of a stage; returns the saved values."""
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


    # ---- GPU stage 11: isolated cuVS brute-force search through the SDK worker, checked against the NumPy reference ----
    def gpu11_run():
        stage = gpu_new_stage("SDK RAPIDS worker: cuVS brute-force top-k (inner product on unit vectors = cosine) vs an exact float64 NumPy "
                              "reference. Synthetic vectors only; says nothing about language-embedding quality or speed.", "cuvs")
        if rapids_python is None or np is None:
            stage["reason"] = rapids_state.get("reason") or "NumPy is not installed"
            return gpu_finish(stage)
        from atalla.engines import rapids as sdk_rapids

        stage["worker_source_sha256"] = sdk_rapids.worker_sha256()
        unit_vectors = lambda m: (m / np.linalg.norm(m, axis=1, keepdims=True)).astype(np.float32)
        base_unit = unit_vectors(np.asarray(base_list, dtype=np.float64))
        query_unit = base_unit[:40]
        saved = gpu_worker_env()
        try:
            worker = sdk_rapids.RapidsWorker()
            worker.probe(("cuvs",))
            gpu_check(stage, "cuVS smoke search ran in the isolated interpreter", True)
            report, extra = sdk_rapids.cuvs_search(base_unit, query_unit, K, "inner_product", worker)
            operation = {"op": "cuvs_search", "requested_backend": "cuvs-gpu", "actual_backend": extra["rapids"].get("backend") or "cuvs-gpu",
                         "status": "PASS" if report["ok"] else "FAILED", "same_as_cpu": report["ok"], "rapids": sanitize(extra["rapids"])}
            stage["operations"].append(operation)
            gpu_check(stage, "GPU neighbors are within tolerance of the exact reference (tie-aware)", report["all_neighbors_within_tolerance"])
            gpu_check(stage, "recall@k against the exact reference is at least 0.99", report["recall_at_k"] >= 0.99, recall=round(report["recall_at_k"], 4))
            gpu_check(stage, "returned scores match the reference scores", report["max_relative_distance_error"] <= 1e-3, error=report["max_relative_distance_error"])
            gpu_check(stage, "every query returned k distinct neighbors", report["unique_neighbors_per_query"])
            gpu_check(stage, "the search was synchronized", bool(extra["rapids"].get("synchronized")))
            gpu_check(stage, "tie handling: duplicate vectors 3/10/11 are all returned for query 3",
                      {3, 10, 11} <= set(report["neighbors"][3].tolist()), got=report["neighbors"][3].tolist())
            stage["backend"]["actual"] = "cuvs-gpu"
            stage["recall_at_k"] = report["recall_at_k"]
        except Exception as error:
            gpu_check(stage, "cuVS search completes", False, error=f"{type(error).__name__}: {str(error)[:300]}")
            stage["status"] = "GPU_UNAVAILABLE" if type(error).__name__ == "EngineUnavailableError" else "GPU_INTEGRATION_FAILED"
            stage["reason"] = sanitize(str(error))[:300]
        finally:
            gpu_restore_env(saved)
        return gpu_finish(stage)


    gpu_stage = gpu11_run()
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
