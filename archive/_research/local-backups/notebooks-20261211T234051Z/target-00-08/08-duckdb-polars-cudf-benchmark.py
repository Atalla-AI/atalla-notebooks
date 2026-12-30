import marimo

__generated_with = "0.26.1"
app = marimo.App()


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

    import marimo as mo

    return importlib, json, mo, os, platform, re, subprocess, tempfile


@app.cell
def _(mo):
    NOTEBOOK = "08-duckdb-polars-cudf-benchmark"
    mo.md(r"""
    # DuckDB / Polars / cuDF benchmark

    Group-by over synthetic data. Warm-ups are discarded; the median and spread of
    repeated runs are reported; every engine's result is checked against DuckDB.
    Large sizes are opt-in and skipped when memory looks insufficient.
    cuDF transfer and compute are timed separately. These are measurements from
    this machine only, not general speed claims.
    """)
    return (NOTEBOOK,)


@app.cell
def _(importlib, json, os, re, subprocess):
    def run_command(*command, timeout=1800, env=None, cwd=None):
        """Run a command and capture its outcome; never raises for a failure."""
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=timeout,
                                  env={**os.environ, **(env or {})}, cwd=cwd)
        except FileNotFoundError:
            return {"ok": False, "error": f"{command[0]} not found"}
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"timed out after {timeout}s"}
        return {"ok": done.returncode == 0, "code": done.returncode,
                "stdout": done.stdout[-6000:], "stderr": done.stderr[-6000:]}


    def sanitize(value):
        """Remove GPU UUIDs, home paths and URLs before anything is exported."""
        text = json.dumps(value, default=str)
        text = re.sub(r"GPU-[0-9a-fA-F-]{20,}", "GPU-<redacted>", text)
        text = re.sub(r"/(home|Users)/[^/\\\"\s]+", "/<home>", text)
        text = re.sub(r"(https?|s3)://[^\s\\\"]+", "<url>", text)
        return json.loads(text)


    def package_versions(*names):
        found = {}
        for name in names:
            try:
                found[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                found[name] = None
        return found

    return package_versions, run_command, sanitize


@app.cell
def _(mo, platform, run_command, sanitize):
    _gpu = run_command("nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total",
                       "--format=csv,noheader", timeout=30)
    environment = {
        "python": platform.python_version(),
        "os": platform.freedesktop_os_release().get("PRETTY_NAME"),
        "glibc": platform.libc_ver()[1],
        "gpu": _gpu.get("stdout", "").strip().splitlines() if _gpu["ok"] else None,
    }
    mo.vstack([mo.md("**Detected now** (probed, not assumed):"), mo.json(sanitize(environment))])
    return (environment,)


@app.cell
def _(mo):
    sizes = mo.ui.multiselect(
        {"10,000": 10_000, "100,000": 100_000, "1 million": 1_000_000, "10 million": 10_000_000,
         "50 million": 50_000_000, "100 million": 100_000_000},
        value=["10,000", "100,000", "1 million"], label="Row counts")
    repeats = mo.ui.slider(3, 15, value=5, label="Timed repeats")
    mo.vstack([sizes, repeats])
    return repeats, sizes


@app.cell
def _(mo):
    run_button = mo.ui.run_button(label="Run")
    run_button
    return (run_button,)


@app.cell
def _(mo, os, package_versions, repeats, run_button, sizes, tempfile):
    mo.stop(not run_button.value, mo.md("Press **Run** to start. Nothing has executed yet."))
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
    return (results,)


@app.cell
def _(NOTEBOOK, environment, json, mo, results, sanitize):
    def _bundle():
        import io
        import zipfile

        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("evidence.json", json.dumps(
                {"notebook": NOTEBOOK, "environment": sanitize(environment),
                 "results": sanitize(results)}, indent=2))
        return buffer.getvalue()


    mo.vstack([
        mo.md(f"**Status: {results.get('status', 'UNKNOWN')}**"),
        mo.json(sanitize(results)),
        mo.download(data=_bundle(), filename=f"{NOTEBOOK}-evidence.zip",
                    label="Download sanitized evidence"),
    ])


if __name__ == "__main__":
    app.run()
