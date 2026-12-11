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
NOTEBOOK = "04-sirius-gpu-validation"

# # Sirius GPU validation
# 
# Sirius ships as a DuckDB core extension from **2.0.1** and needs compute
# capability 7.5+ and `io_uring`. This session's DuckDB is left alone: 2.0.1 is
# installed into a temporary folder and used in a subprocess.
# **Sirius falls back to the CPU silently**, so matching results alone prove
# nothing; read `sirius_status` and the engine log.
OUTPUT_ROOT = Path(os.environ.get("ATALLA_OUTPUT_DIR", "atalla-output")).resolve()
OUTPUT_DIR = OUTPUT_ROOT / NOTEBOOK
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# %%
def run_command(*command, timeout=1800, env=None, cwd=None):
    """Run a command and capture its outcome; never raises for a failure."""
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout,
                              env={**os.environ, **(env or {})}, cwd=cwd)
    except OSError as error:
        return {"ok": False, "error": str(error)}
    except subprocess.TimeoutExpired as error:
        return {"ok": False, "error": f"timed out after {timeout}s", "stdout": str(error.stdout or ""), "stderr": str(error.stderr or "")}
    return {"ok": done.returncode == 0, "code": done.returncode,
            "stdout": done.stdout, "stderr": done.stderr}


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
# Probe io_uring in a separate process; syscall numbers are for Linux x86_64.
probe = """
import ctypes, os, json, platform
if platform.machine() != 'x86_64' or platform.system() != 'Linux':
    print(json.dumps({'ok': None, 'reason': 'unsupported probe architecture'}))
else:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    params = ctypes.create_string_buffer(120)
    fd = libc.syscall(ctypes.c_long(425), ctypes.c_uint(2), ctypes.byref(params))
    err = ctypes.get_errno()
    if fd >= 0:
        os.close(fd)
    print(json.dumps({'ok': fd >= 0, 'errno': err if fd < 0 else 0,
                      'reason': os.strerror(err) if fd < 0 else 'setup succeeded'}))
"""
probe_result = run_command(sys.executable, "-c", probe, timeout=30)
try:
    io_uring = json.loads(probe_result["stdout"].strip())
except Exception:
    io_uring = {"ok": None, "probe": probe_result}
environment["io_uring_setup"] = io_uring
print(json.dumps(io_uring, indent=2))


# %%
ROWS = 20_000_000
DUCKDB_VERSION = "2.0.1"
# CPU baseline runs even if Sirius cannot initialize.
cpu_script = """
import duckdb, json, sys
con = duckdb.connect()
n = int(sys.argv[1])
con.execute("CREATE TABLE s AS SELECT range % 1000 AS k, range AS v FROM range(?)", [n])
print(json.dumps(con.execute("SELECT k, count(*), sum(v) FROM s GROUP BY k ORDER BY k").fetchall()))
"""
gpu_script = """
import duckdb, json, sys
con = duckdb.connect()
for sql in ("INSTALL httpfs", "LOAD httpfs", "SET http_timeout = 900",
            "INSTALL sirius", "LOAD sirius"):
    print("STAGE: " + sql, file=sys.stderr, flush=True)
    con.execute(sql)
cursor = con.execute("SELECT * FROM sirius_status()")
state = dict(zip([d[0] for d in cursor.description], cursor.fetchone()))
print("SIRIUS_STATUS: " + json.dumps(state, default=str), flush=True)
con.execute("SET gpu_execution = false")
con.execute("CREATE TABLE s AS SELECT range % 1000 AS k, range AS v FROM range(?)", [int(sys.argv[1])])
if state.get("backend_loaded") and state.get("gpu_execution"):
    con.execute("SET gpu_execution = true")
    rows = con.execute("SELECT k, count(*), sum(v) FROM s GROUP BY k ORDER BY k").fetchall()
    print("RESULT: " + json.dumps(rows), flush=True)
"""
results = {"status": "ERROR", "io_uring": io_uring}
try:
    with tempfile.TemporaryDirectory() as target:
        install = run_command(sys.executable, "-m", "pip", "install", "--target", target,
                              "--no-deps", f"duckdb=={DUCKDB_VERSION}")
        results["install"] = install
        if not install["ok"]:
            results["status"] = "INSTALL_FAILED"
        else:
            env = {"PYTHONPATH": target}
            cpu = run_command(sys.executable, "-u", "-c", cpu_script, str(ROWS), env=env)
            results["cpu_baseline"] = cpu
            if not cpu["ok"]:
                results["status"] = "CPU_BASELINE_FAILED"
            elif io_uring.get("ok") is False:
                results["status"] = "BLOCKED_IO_URING"
            else:
                gpu = run_command(sys.executable, "-u", "-c", gpu_script, str(ROWS), env=env)
                results["run"] = gpu
                lines = gpu.get("stdout", "").splitlines()
                state = next((json.loads(x.split(": ", 1)[1]) for x in lines if x.startswith("SIRIUS_STATUS: ")), {})
                results["sirius_status"] = state
                if not gpu["ok"]:
                    results["status"] = "SIRIUS_FAILED"
                elif not (state.get("backend_loaded") and state.get("gpu_execution")):
                    results["status"] = "CPU_FALLBACK"
                else:
                    rows = next((json.loads(x.split(": ", 1)[1]) for x in lines if x.startswith("RESULT: ")), None)
                    match = rows is not None and rows == json.loads(cpu["stdout"].strip().splitlines()[-1])
                    results["results_match_cpu"] = match
                    results["status"] = "LOADED_CHECK_ENGINE_LOG" if match else "FAIL"
except Exception as error:
    results.update(status="ERROR", error=f"{type(error).__name__}: {error}")


# %%
print(json.dumps(sanitize(results), indent=2))
evidence_path = OUTPUT_DIR / f"{NOTEBOOK}-evidence.zip"
with zipfile.ZipFile(evidence_path, "w", zipfile.ZIP_DEFLATED) as archive:
    archive.writestr("evidence.json", json.dumps({"notebook": NOTEBOOK, "environment": sanitize(environment), "results": sanitize(results)}, indent=2))
print(f"Evidence: {evidence_path}")
