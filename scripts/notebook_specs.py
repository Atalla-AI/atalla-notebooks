"""The sixteen notebooks. Names defined in a cell must be unique; use _ for locals."""

from build_notebooks import CUDA_COMMIT, notebook

notebook("00-environment-inventory", "Environment inventory", """
    Records Python, OS, GPU, compiler and package facts for this session.
    Prerequisites: none. Output contains no GPU UUIDs or home paths.
""", """
    _packages = sorted({f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()},
                       key=str.lower)
    _nvcc = run_command("nvcc", "--version", timeout=60)
    _smi = run_command("nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total,power.limit",
                       "--format=csv,noheader", timeout=60)
    results = {"status": "RECORDED", "logical_cpus": os.cpu_count(),
               "gpu_query": _smi.get("stdout") or _smi.get("error"),
               "nvcc": _nvcc.get("stdout") or _nvcc.get("error"),
               "package_count": len(_packages), "packages": _packages}
""")

notebook("01-python-dependency-preflight", "Python dependency preflight", """
    Compares installed versions with the Atalla requirements and runs `pip check`.
    Reported cgroup limits and disk size may not reflect real quotas.
""", """
    _found = package_versions("duckdb", "polars", "pyarrow", "pydantic", "sqlglot", "typer",
                              "PyYAML", "marimo", "numpy", "huggingface_hub", "torch")
    _check = run_command(sys.executable, "-m", "pip", "check", timeout=300)
    _missing = [n for n in ("duckdb", "polars", "pyarrow", "pydantic", "sqlglot", "typer", "PyYAML")
                if not _found[n]]
    results = {"status": "PASS" if sys.version_info[:2] == (3, 13) and not _missing else "ATTENTION",
               "versions": _found, "missing_core": _missing,
               "pip_check": _check.get("stdout") or _check.get("stderr"),
               "free_disk_gb_reported": round(shutil.disk_usage(".").free / 1e9, 1)}
""")

notebook("02-rapids-installation-validation", "RAPIDS installation validation", """
    Checks candidate RAPIDS packages. **Verify the
    [platform support matrix](https://docs.nvidia.com/datascience/platform-support/) first.**
    RAPIDS 26.12 was released on 2026-12-09; the default candidate remains the founder's 26.10.
    "Resolve only" changes nothing. Installing is explicit. Each smoke test runs in
    its own process, so a broken library cannot take down the notebook.
""", """
    _specs = [f"{p}=={version_input.value}" for p in package_select.value]
    results = {"status": "NOT_TESTED", "requested": _specs}
    _base = [sys.executable, "-m", "pip", "install", "--extra-index-url=https://pypi.nvidia.com"]
    if mode.value == "resolve only":
        _plan = run_command(*_base, "--dry-run", *_specs)
        results.update(status="RESOLVES" if _plan["ok"] else "CONFLICT", resolution=_plan)
    elif mode.value == "install":
        _install = run_command(*_base, *_specs, timeout=3600)
        results.update(status="INSTALLED" if _install["ok"] else "INSTALL_FAILED", install=_install)
    _tests = {
        "cudf": "import cudf; assert int(cudf.Series([1,2,3]).sum()) == 6; print(cudf.__version__)",
        "rmm": "import rmm; rmm.DeviceBuffer(size=1024); print(rmm.__version__)",
        "cupy": "import cupy; assert int(cupy.arange(10).sum()) == 45; print(cupy.__version__)",
        "cuvs": "import cuvs; print(cuvs.__version__)",
        "cuml": "import cuml; print(cuml.__version__)",
    }
    results["smoke"] = {}
    for _name, _code in _tests.items():
        _out = run_command(sys.executable, "-c", _code, timeout=600)
        results["smoke"][_name] = ("AVAILABLE" if _out["ok"] else
                                   "NOT_INSTALLED" if "ModuleNotFoundError" in _out.get("stderr", "")
                                   else {"FAILED": _out.get("stderr", "")[-800:]})
    results["pip_check"] = run_command(sys.executable, "-m", "pip", "check", timeout=300).get("stdout")
""", controls="""
    version_input = mo.ui.text(value="26.10.*", label="RAPIDS version")
    package_select = mo.ui.multiselect(
        ["cudf-cu13", "rmm-cu13", "cudf-polars-cu13", "cuml-cu13", "cuvs-cu13", "cugraph-cu13",
         "nx-cugraph-cu13", "cucim-cu13", "pylibraft-cu13", "dask-cudf-cu13", "raft-dask-cu13",
         "nvforest-cu13"],
        value=["cudf-cu13", "rmm-cu13"], label="Packages (start minimal)")
    mode = mo.ui.dropdown(["smoke test only", "resolve only", "install"], value="smoke test only",
                          label="Action")
    mo.vstack([version_input, package_select, mode])
""")

notebook("03-duckdb-huggingface-validation", "DuckDB and Hugging Face validation", """
    Verifies a local Parquet round trip and, optionally, reads a **public** dataset
    over `hf://`. No token is used or needed.
""", """
    import duckdb

    with tempfile.TemporaryDirectory() as _folder:
        _path = f"{_folder}/t.parquet"
        _db = duckdb.connect()
        _db.execute(f"COPY (SELECT range AS id, range % 7 AS k FROM range(100000)) TO '{_path}' (FORMAT parquet)")
        _local = _db.execute(f"SELECT count(*), count(DISTINCT k) FROM '{_path}'").fetchone()
        results = {"status": "PASS" if _local == (100000, 7) else "FAIL", "duckdb": duckdb.__version__,
                   "local_roundtrip": _local}
        if hub_path.value.strip():
            try:
                _rows = _db.execute("SELECT * FROM read_parquet($p) LIMIT 3", {"p": hub_path.value.strip()}).fetchall()
                results["hub_read"] = {"rows": len(_rows)}
            except Exception as _error:
                results.update(status="HUB_FAILED", hub_error=str(_error))
""", controls="""
    hub_path = mo.ui.text(value="", full_width=True,
                          label="Optional public hf://datasets/... Parquet path (check its licence)")
    hub_path
""")

notebook("04-sirius-gpu-validation", "Sirius GPU validation", """
    Sirius ships as a DuckDB core extension from **2.0.1** and needs compute
    capability 7.5+ and `io_uring`. This session's DuckDB is left alone: 2.0.1 is
    installed into a temporary folder and used in a subprocess.
    **Sirius falls back to the CPU silently**, so matching results alone prove
    nothing; read `sirius_status` and the engine log.
""", """
    _script = '''
    import json, duckdb
    con = duckdb.connect()
    out = {"duckdb": duckdb.__version__}
    for statement in ("INSTALL httpfs", "LOAD httpfs", "SET http_timeout = 900", "INSTALL sirius", "LOAD sirius"):
        con.execute(statement)
    cursor = con.execute("SELECT * FROM sirius_status()")
    out["status"] = dict(zip([d[0] for d in cursor.description], cursor.fetchone()))
    con.execute("CREATE TABLE s AS SELECT range % 1000 AS k, range AS v FROM range(20000000)")
    query = "SELECT k, count(*), sum(v) FROM s GROUP BY k ORDER BY k"
    gpu = con.execute(query).fetchall()
    con.execute("SET gpu_execution = false")
    out["results_match_cpu"] = gpu == con.execute(query).fetchall()
    print(json.dumps(out, default=str))
    '''
    with tempfile.TemporaryDirectory() as _target:
        _install = run_command(sys.executable, "-m", "pip", "install", "--target", _target, "duckdb==2.0.1")
        if not _install["ok"]:
            results = {"status": "INSTALL_FAILED", "install": _install}
        else:
            _run = run_command(sys.executable, "-c", "import textwrap,sys; exec(textwrap.dedent(sys.argv[1]))",
                               _script, env={"PYTHONPATH": _target}, timeout=1800)
            if not _run["ok"]:
                results = {"status": "FAILED", "run": _run}
            else:
                _out = json.loads(_run["stdout"].strip().splitlines()[-1])
                _loaded = _out["status"].get("backend_loaded") and _out["status"].get("gpu_execution")
                results = {"status": "LOADED_CHECK_ENGINE_LOG" if _loaded else "CPU_FALLBACK",
                           **_out, "stderr": _run["stderr"]}
""")

notebook("05-native-sm120-compiler-preflight", "Native sm_120 compiler preflight", """
    Compiles and runs a minimal `sm_120` kernel. If compilation works but execution
    fails on the exposed driver, the exact error is recorded. The driver is not changed.
""", """
    _source = r'''
    #include <cstdio>
    __global__ void twice(int *x) { x[threadIdx.x] *= 2; }
    int main() {
      int host[4] = {1, 2, 3, 4}, *device = nullptr;
      auto check = [](cudaError_t e) { if (e) { std::puts(cudaGetErrorString(e)); std::exit(1); } };
      check(cudaMalloc(&device, sizeof host));
      check(cudaMemcpy(device, host, sizeof host, cudaMemcpyHostToDevice));
      twice<<<1, 4>>>(device);
      check(cudaGetLastError());
      check(cudaMemcpy(host, device, sizeof host, cudaMemcpyDeviceToHost));
      std::printf("%d %d %d %d\\\\n", host[0], host[1], host[2], host[3]);
    }
    '''
    with tempfile.TemporaryDirectory() as _folder:
        Path(_folder, "k.cu").write_text(_source)
        _compile = run_command("nvcc", "-gencode=arch=compute_120,code=sm_120", "k.cu", "-o", "k", cwd=_folder)
        _execute = run_command(f"{_folder}/k", timeout=120) if _compile["ok"] else None
        _code = run_command("cuobjdump", "--list-elf", "k", cwd=_folder) if _compile["ok"] else None
    _passed = bool(_execute and _execute["ok"] and _execute["stdout"].strip() == "2 4 6 8")
    results = {"status": "PASS" if _passed else "FAIL", "nvcc": run_command("nvcc", "--version"),
               "compile": _compile, "device_code": _code, "execute": _execute}
""")

_CLONE_AND_BUILD = f"""
    _folder = Path(tempfile.mkdtemp()) / "atalla-cuda"
    _steps = {{"clone": run_command("git", "clone", "--quiet", "https://github.com/Atalla-AI/atalla-cuda", str(_folder))}}
    _steps["checkout"] = run_command("git", "-C", str(_folder), "checkout", "--quiet", "{CUDA_COMMIT}")
    _steps["build"] = run_command("bash", str(_folder / "scripts/build_sm120.sh"))
    _library = _folder / "build-sm120" / "libatalla_cuda.so"
"""

notebook("06-native-sm120-build-and-smoke", "Native sm_120 build and smoke test", """
    Clones `atalla-cuda` at a pinned commit, builds, inspects the binary, runs both
    kernels once and packages an **UNVALIDATED** artifact. Needs `nvcc`, CMake and CuPy.
""", _CLONE_AND_BUILD + """
    results = {"status": "BUILD_FAILED", "steps": _steps}
    package_bytes = None
    if _library.is_file():
        _env = {"ATALLA_CUDA_LIBRARY": str(_library), "PYTHONPATH": str(_folder / "python")}
        _steps["smoke"] = run_command(sys.executable, "-c", "import atalla_cuda; atalla_cuda.smoke_test(); print('ok')",
                                      env=_env, timeout=600)
        _steps["package"] = run_command(sys.executable, str(_folder / "scripts/package_artifact.py"), str(_library))
        _archive = _folder / "dist" / "atalla_cuda-0.1.0-sm120-linux-x86_64.tar.gz"
        package_bytes = _archive.read_bytes() if _archive.is_file() else None
        results["status"] = "SMOKE_PASSED" if _steps["smoke"]["ok"] else "BUILT_SMOKE_FAILED"
    mo.output.append(mo.download(data=package_bytes, filename="atalla_cuda-sm120.tar.gz",
                                 label="Download built artifact") if package_bytes else mo.md("No artifact."))
""")

notebook("07-native-sm120-correctness", "Native sm_120 correctness", """
    Rebuilds in a fresh folder, then compares GPU kernels with the host reference
    (empty, small, large, nulls, NaN, infinities, streams). Needs pytest and CuPy.
""", _CLONE_AND_BUILD + """
    results = {"status": "BUILD_FAILED", "steps": _steps}
    if _library.is_file():
        _steps["tests"] = run_command(
            sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", cwd=str(_folder),
            env={"ATALLA_GPU_TESTS": "1", "ATALLA_CUDA_LIBRARY": str(_library)}, timeout=1800)
        results["status"] = "PASS" if _steps["tests"]["ok"] else "FAIL"
""")

notebook("08-duckdb-polars-cudf-benchmark", "DuckDB / Polars / cuDF benchmark", """
    Group-by over synthetic data. Warm-ups are discarded; the median and spread of
    repeated runs are reported; every engine's result is checked against DuckDB.
    Large sizes are opt-in and skipped when memory looks insufficient.
    cuDF transfer and compute are timed separately. These are measurements from
    this machine only, not general speed claims.
""", """
    import resource
    import statistics
    import time

    import duckdb
    import numpy as np
    import polars as pl

    def _available_bytes():
        for _line in open("/proc/meminfo"):
            if _line.startswith("MemAvailable"):
                return int(_line.split()[1]) * 1024
        return 0

    def _measure(function):
        _times = []
        for _index in range(repeats.value + 2):
            _start = time.perf_counter()
            _value = function()
            if _index >= 2:
                _times.append(time.perf_counter() - _start)
            elif _index == 0:
                _cold = time.perf_counter() - _start
        return _value, {"cold_s": _cold, "median_s": statistics.median(_times),
                        "stdev_s": statistics.pstdev(_times), "runs": len(_times)}

    try:
        import cudf
    except Exception:
        cudf = None
    _runs = []
    for _rows in sorted(sizes.value):
        if _rows * 16 * 6 > _available_bytes():
            _runs.append({"rows": _rows, "skipped": "estimated memory exceeds what is available"})
            break
        _rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as _folder:
            _path = f"{_folder}/b.parquet"
            _start = time.perf_counter()
            _frame = pl.DataFrame({"k": _rng.integers(0, 1000, _rows), "v": _rng.integers(0, 10**6, _rows)})
            _frame.write_parquet(_path)
            _record = {"rows": _rows, "generate_s": time.perf_counter() - _start,
                       "file_bytes": os.path.getsize(_path)}
            _start = time.perf_counter()
            _frame = pl.read_parquet(_path)
            _record["ingest_s"] = time.perf_counter() - _start
            _db = duckdb.connect()
            _db.register("t", _frame.to_arrow())
            _expected, _record["duckdb"] = _measure(
                lambda: _db.execute("SELECT k, sum(v)::BIGINT FROM t GROUP BY k ORDER BY k").fetchall())
            _got, _record["polars"] = _measure(
                lambda: _frame.group_by("k").agg(pl.col("v").sum()).sort("k").rows())
            _record["polars"]["correct"] = _got == _expected
            if cudf is not None:
                import rmm.statistics

                rmm.statistics.enable_statistics()
                _gpu, _record["cudf_transfer"] = _measure(lambda: cudf.DataFrame.from_arrow(_frame.to_arrow()))
                # cuDF calls return after the device work completes.
                _got, _record["cudf_compute"] = _measure(
                    lambda: _gpu.groupby("k", as_index=False).v.sum().sort_values("k"))
                _record["cudf_compute"]["correct"] = list(zip(_got["k"].to_arrow().to_pylist(),
                                                              _got["v"].to_arrow().to_pylist())) == _expected
                _record["peak_gpu_bytes"] = rmm.statistics.get_statistics().peak_bytes
            for _engine in ("duckdb", "polars"):
                _record[_engine]["rows_per_s"] = _rows / _record[_engine]["median_s"]
            _record["peak_rss_kib_so_far"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            _runs.append(_record)
    results = {"status": "MEASURED", "cudf": getattr(cudf, "__version__", None),
               "versions": package_versions("duckdb", "polars"), "runs": _runs}
""", controls="""
    sizes = mo.ui.multiselect(
        {"10,000": 10_000, "100,000": 100_000, "1 million": 1_000_000, "10 million": 10_000_000,
         "50 million": 50_000_000, "100 million": 100_000_000},
        value=["10,000", "100,000", "1 million"], label="Row counts")
    repeats = mo.ui.slider(3, 15, value=5, label="Timed repeats")
    mo.vstack([sizes, repeats])
""")

_SAMPLE = """
    import random

    import polars as pl

    _rng = random.Random(7)
    _topics = [("billing", "Charged twice this month", "I refunded the duplicate charge."),
               ("login", "I cannot log in", "Use the reset link we sent."),
               ("export", "The export never finishes", "Try a smaller date range.")]
    _rows = []
    for _i in range(1, 301):
        _category, _question, _answer = _rng.choice(_topics)
        _body = f"{_question}. Order {_rng.randrange(1000, 9999)}, day {_rng.randrange(1, 28)}."
        if _i % 7 == 0:
            _body += f" Write to user{_i}@example.com."
        _rows.append({"ticket_id": _i, "category": _category, "customer_message": _body,
                      "agent_reply": "" if _i % 23 == 0 else _answer})
        if _i % 13 == 0:
            _rows.append(dict(_rows[-1]))
    workspace = Path(tempfile.mkdtemp())
    pl.DataFrame(_rows).write_csv(workspace / "tickets.csv")
"""

notebook("09-data-profiling-and-quality", "Data profiling and quality", """
    Profiles synthetic support tickets and reports quality findings without
    changing them. Install Atalla first.
""", _SAMPLE + """
    from atalla.quality.assess import assess

    _report = assess(workspace / "tickets.csv", "category", "customer_message")
    results = {"status": "PASS", "rows": _report["profile"]["rows"],
               "duplicate_rows": _report["profile"]["duplicate_rows"],
               "pii_candidates": _report["pii_candidates"], "imbalance": _report["imbalance"],
               "outliers": _report["outliers"], "near_duplicate_pairs": len(_report["near_duplicates"])}
""", atalla=True)

notebook("10-deduplication-and-privacy", "Deduplication and privacy", """
    Exact and lexical near-duplicate removal, then pattern-based redaction, with the
    rejection manifest. Redaction does **not** anonymize data. Install Atalla first.
""", _SAMPLE + """
    from atalla import Dataset, Pipeline

    _result = (Pipeline().load(Dataset.from_csv(workspace / "tickets.csv"))
               .remove_duplicates().remove_near_duplicates("customer_message", 0.9)
               .redact_pii().export("clean.parquet").execute())
    results = {"status": "PASS", "original_rows": _result["original_rows"],
               "final_rows": _result["final_rows"], "rejected_by_reason": _result["rejected_by_reason"],
               "pii_candidates": _result["pii_candidates"]}
""", atalla=True)

notebook("11-embedding-similarity-and-cuvs", "Embedding similarity and cuVS", """
    Nearest neighbours on **synthetic** vectors: an exact NumPy baseline and, if
    installed, cuVS brute force, compared for recall. Real embeddings are not
    generated here.
""", """
    import time

    import numpy as np

    _rng = np.random.default_rng(0)
    _data = _rng.normal(size=(count.value, 128)).astype("float32")
    _data /= np.linalg.norm(_data, axis=1, keepdims=True)
    _queries = _data[:200]
    _start = time.perf_counter()
    _exact = np.argsort(-(_queries @ _data.T), axis=1)[:, :10]
    results = {"status": "CPU_ONLY", "vectors": count.value, "numpy_exact_s": time.perf_counter() - _start}
    try:
        import cupy
        from cuvs.neighbors import brute_force

        _index = brute_force.build(cupy.asarray(_data), metric="cosine")
        _start = time.perf_counter()
        _, _found = brute_force.search(_index, cupy.asarray(_queries), 10)
        cupy.cuda.get_current_stream().synchronize()
        results["cuvs_s"] = time.perf_counter() - _start
        _found = cupy.asnumpy(cupy.asarray(_found))
        results["recall_at_10"] = float(np.mean(
            [len(set(a) & set(b)) / 10 for a, b in zip(_exact.tolist(), _found.tolist())]))
        results["status"] = "PASS" if results["recall_at_10"] > 0.99 else "CHECK_RECALL"
    except ImportError as _error:
        results["cuvs"] = f"NOT_INSTALLED: {_error}"
""", controls="""
    count = mo.ui.slider(1000, 100000, step=1000, value=10000, label="Vectors")
    count
""")

notebook("12-ai-training-dataset-preparation", "AI training dataset preparation", """
    Builds RAG chunks and leakage-aware train/validation/test chat JSONL from
    synthetic tickets. No model is trained. Install Atalla first.
""", _SAMPLE + """
    from atalla import Dataset, Pipeline

    _source = Dataset.from_csv(workspace / "tickets.csv")
    _chat = (Pipeline().load(_source).remove_duplicates().redact_pii()
             .validate([{"column": "agent_reply", "rule": "not_blank"}])
             .split(text_column="customer_message", seed=7)
             .format_sft("customer_message", "agent_reply", keep=["split"])
             .export("chat.jsonl").execute())
    _rag = (Pipeline().load(_source).remove_duplicates().redact_pii()
            .rag_chunk("customer_message", id_column="ticket_id", max_words=40, overlap=8)
            .export("chunks.parquet").execute())
    results = {"status": "PASS", "chat_records": _chat["final_rows"],
               "split": _chat["split_policy"]["counts"], "rag_chunks": _rag["final_rows"]}
    mo.output.append(mo.download(data=(workspace / "chat.jsonl").read_bytes(), filename="chat.jsonl"))
""", atalla=True)

notebook("13-atalla-sdk-end-to-end", "Atalla SDK end to end", """
    Runs a pipeline specification (upload your own exported from Studio, or use the
    built-in one on synthetic data), verifies the artifact checksums and offers the
    outputs for download. Install Atalla first.
""", _SAMPLE + """
    from atalla.artifacts.manifest import verify_manifest
    from atalla.core import executor

    if spec_file.value:
        _spec = json.loads(spec_file.contents())
    else:
        _spec = {"pipeline_id": "demo", "datasets": [{"id": "t", "path": "tickets.csv"}],
                 "nodes": [{"id": "load", "op": "load", "params": {"dataset": "t"}},
                           {"id": "dedupe", "op": "dedupe_exact"}, {"id": "redact", "op": "redact_pii"},
                           {"id": "out", "op": "export", "params": {"path": "clean.parquet"}}],
                 "edges": [{"source": "load", "target": "dedupe"}, {"source": "dedupe", "target": "redact"},
                           {"source": "redact", "target": "out"}]}
    _result = executor.execute(_spec, workspace)
    _problems = verify_manifest(workspace / _result["manifest"], workspace)
    results = {"status": "PASS" if not _problems else "FAIL", "final_rows": _result["final_rows"],
               "backends": _result["backends"], "checksum_problems": _problems,
               "artifacts": _result["artifacts"]}
""", atalla=True, controls="""
    spec_file = mo.ui.file(filetypes=[".json"], label="Optional pipeline specification (JSON)")
    spec_file
""")

notebook("14-firebase-artifact-integration", "Firebase artifact integration", """
    Turns a run manifest into the **metadata-only** registration payload used by the
    Atalla API. Nothing is sent from this notebook; no credentials are needed.
    Register it from Studio.
""", """
    import hashlib

    if not manifest_file.value:
        results = {"status": "NEEDS_MANIFEST"}
    else:
        _raw = manifest_file.contents()
        _manifest = json.loads(_raw)
        _payload = {"runId": _manifest["run_id"], "pipelineId": _manifest["pipeline_id"],
                    "manifestSha256": hashlib.sha256(_raw).hexdigest(),
                    "artifacts": [{k: a[k] for k in ("path", "kind", "rows", "bytes", "sha256")}
                                  for a in _manifest["artifacts"]]}
        results = {"status": "PAYLOAD_READY", "payload": _payload}
        mo.output.append(mo.download(data=json.dumps(_payload).encode(), filename="registration.json"))
""", controls="""
    manifest_file = mo.ui.file(filetypes=[".json"], label="runs/<id>/manifest.json")
    manifest_file
""")

notebook("15-release-evidence-export", "Release evidence export", """
    Collects the evidence zips you downloaded from the other notebooks into one
    record. A check counts as passed **only** if its uploaded evidence says so.
""", """
    import hashlib
    import io
    import zipfile

    _required = {"05-native-sm120-compiler-preflight": {"PASS"},
                 "06-native-sm120-build-and-smoke": {"SMOKE_PASSED"},
                 "07-native-sm120-correctness": {"PASS"},
                 "08-duckdb-polars-cudf-benchmark": {"MEASURED"}}
    _records = {}
    for _file in uploads.value:
        with zipfile.ZipFile(io.BytesIO(_file.contents)) as _zip:
            _data = json.loads(_zip.read("evidence.json"))
        _records[_data["notebook"]] = {"status": _data["results"].get("status"),
                                       "sha256": hashlib.sha256(_file.contents).hexdigest(),
                                       "environment": _data["environment"]}
    _missing = [n for n, ok in _required.items() if _records.get(n, {}).get("status") not in ok]
    results = {"status": "GPU_VALIDATION_COMPLETE" if not _missing else "GPU_VALIDATION_PENDING",
               "pending": _missing, "records": _records}
""", controls="""
    uploads = mo.ui.file(filetypes=[".zip"], multiple=True, label="Evidence zips")
    uploads
""")
