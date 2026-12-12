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
NOTEBOOK = "03-duckdb-huggingface-validation"

# # DuckDB and Hugging Face validation
# 
# Verifies a local Parquet round trip and, optionally, reads a **public** dataset
# over `hf://`. No token is used or needed.
OUTPUT_ROOT = Path(os.environ.get("ATALLA_OUTPUT_DIR", "atalla-output")).resolve()
OUTPUT_DIR = OUTPUT_ROOT / NOTEBOOK
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
hub_path = ""  # Optional public hf:// Parquet path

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
    import duckdb

    with tempfile.TemporaryDirectory() as _folder:
        _path = f"{_folder}/t.parquet"
        _db = duckdb.connect()
        _db.execute(f"COPY (SELECT range AS id, range % 7 AS k FROM range(100000)) TO '{_path}' (FORMAT parquet)")
        _local = _db.execute(f"SELECT count(*), count(DISTINCT k) FROM '{_path}'").fetchone()
        results = {"status": "PASS" if _local == (100000, 7) else "FAIL", "duckdb": duckdb.__version__,
                   "local_roundtrip": _local}
        if hub_path.strip():
            try:
                _rows = _db.execute("SELECT * FROM read_parquet($p) LIMIT 3", {"p": hub_path.strip()}).fetchall()
                results["hub_read"] = {"rows": len(_rows)}
            except Exception as _error:
                results.update(status="HUB_FAILED", hub_error=str(_error))
except Exception as error:
    results = {"status": "ERROR", "error": f"{type(error).__name__}: {error}"}

# %%
print(json.dumps(sanitize(results), indent=2))
evidence_path = OUTPUT_DIR / f"{NOTEBOOK}-evidence.zip"
with zipfile.ZipFile(evidence_path, "w", zipfile.ZIP_DEFLATED) as archive:
    archive.writestr("evidence.json", json.dumps({"notebook": NOTEBOOK, "environment": sanitize(environment), "results": sanitize(results)}, indent=2))
print(f"Evidence: {evidence_path}")
