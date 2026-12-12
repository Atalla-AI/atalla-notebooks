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
