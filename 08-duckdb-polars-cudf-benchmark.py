
__generated_with = "0.26.1"

# %%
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

# %%
# %%
# Run separately from notebook 06. All RAPIDS packages are resolved together.
# Isolated Python environment avoids changing molab's managed dependencies.


RAPIDS_PACKAGES = [
    'cudf-cu13==26.8.*',
    'rmm-cu13==26.8.*',
    'cudf-polars-cu13==26.8.*',
    'dask-cudf-cu13==26.8.*',
    'cuml-cu13==26.8.*',
    'cugraph-cu13==26.8.*',
    'cupy-cuda13x==14.1.1',
]
assert sys.version_info[:2] == (3, 13), 'Python 3.13 required'
root = Path(tempfile.mkdtemp(prefix='atalla-rapids-26.08-')).resolve()
env_dir = root / 'venv'
env = os.environ.copy()
for key in ('PYTHONPATH', 'PYTHONHOME', 'PIP_TARGET', 'PIP_PREFIX', 'PIP_USER'):
    env.pop(key, None)
# %%
subprocess.run([sys.executable, '-m', 'venv', str(env_dir)], env=env, check=True)
python = env_dir / 'bin' / 'python'
base = [str(python), '-m', 'pip', 'install', '--no-cache-dir', '--extra-index-url', 'https://pypi.nvidia.com']
subprocess.run(base + ['--dry-run', '--report', str(root/'resolution.json')] + RAPIDS_PACKAGES, env=env, check=True)
subprocess.run(base + RAPIDS_PACKAGES, env=env, check=True)
subprocess.run([str(python), '-m', 'pip', 'check'], env=env, check=True)
with (root/'requirements-resolved.txt').open('w') as f:
    subprocess.run([str(python), '-m', 'pip', 'freeze'], env=env, stdout=f, check=True)
# %%
probes = {
    'cupy': 'import cupy as c; assert int(c.arange(10).sum()) == 45; c.cuda.runtime.deviceSynchronize()',
    'cudf': 'import cudf; assert int(cudf.Series([1,2,3]).sum()) == 6',
    'rmm': 'import rmm; b=rmm.DeviceBuffer(size=1024)',
    'cudf_polars': 'import polars as p; assert p.LazyFrame({"x":[1,2,3]}).select(p.col("x").sum()).collect(engine=p.GPUEngine(raise_on_fail=True)).item() == 6',
    'dask_cudf': 'import cudf,dask_cudf; assert int(dask_cudf.from_cudf(cudf.DataFrame({"x":[1,2,3]}),npartitions=2).x.sum().compute()) == 6',
    'cuml': 'import cupy as c; from cuml.cluster import KMeans; x=c.asarray([[0.,0.],[0.,1.],[9.,9.],[9.,8.]],dtype=c.float32); assert len(KMeans(n_clusters=2,random_state=0).fit_predict(x)) == 4',
    'cugraph': 'import cudf,cugraph; g=cugraph.Graph(); g.from_cudf_edgelist(cudf.DataFrame({"src":[0,1],"dst":[1,2]}),source="src",destination="dst"); assert len(cugraph.pagerank(g)) == 3',
}
results = {}
for name, code in probes.items():
    result = subprocess.run([str(python), '-c', code], env=env, capture_output=True, text=True, timeout=600)
    results[name] = {'ok': result.returncode == 0, 'stdout': result.stdout, 'stderr': result.stderr}
    print(name, 'PASS' if results[name]['ok'] else 'FAIL', result.stderr, flush=True)

(root/'gpu-validation.json').write_text(json.dumps(results, indent=2))
print('RAPIDS Python:', python)
print('Evidence directory:', root)
print('Final status:', 'PASS' if all(x['ok'] for x in results.values()) else 'GPU_VALIDATION_FAILED')


# %%
# %%
NOTEBOOK = "08-duckdb-polars-cudf-benchmark"

# # DuckDB / Polars / cuDF benchmark
# 
# Group-by over synthetic data. Warm-ups are discarded; the median and spread of
# repeated runs are reported; every engine's result is checked against DuckDB.
# Large sizes are opt-in and skipped when memory looks insufficient.
# cuDF transfer and compute are timed separately. These are measurements from
# this machine only, not general speed claims.
OUTPUT_ROOT = Path(os.environ.get("ATALLA_OUTPUT_DIR", "atalla-output")).resolve()
OUTPUT_DIR = OUTPUT_ROOT / NOTEBOOK
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
sizes = [10_000, 100_000, 1_000_000]
repeats = 5

# %%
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

# %%
_gpu = run_command("nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total",
                   "--format=csv,noheader", timeout=30)
environment = {
    "python": platform.python_version(),
    "os": platform.freedesktop_os_release().get("PRETTY_NAME"),
    "glibc": platform.libc_ver()[1],
    "gpu": _gpu.get("stdout", "").strip().splitlines() if _gpu["ok"] else None,
}
print(json.dumps(sanitize(environment), indent=2))

# %%
try:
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
        for _index in range(repeats + 2):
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
    for _rows in sorted(sizes):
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
    results2 = {"status": "MEASURED", "cudf": getattr(cudf, "__version__", None),
               "versions": package_versions("duckdb", "polars"), "runs": _runs}
except Exception as error:
    results2 = {"status": "ERROR", "error": f"{type(error).__name__}: {error}"}

# %%
print(json.dumps(sanitize(results2), indent=2))
evidence_path = OUTPUT_DIR / f"{NOTEBOOK}-evidence.zip"
with zipfile.ZipFile(evidence_path, "w", zipfile.ZIP_DEFLATED) as archive:
    archive.writestr("evidence.json", json.dumps({"notebook": NOTEBOOK, "environment": sanitize(environment), "results": sanitize(results2)}, indent=2))
print(f"Evidence: {evidence_path}")


# %%
