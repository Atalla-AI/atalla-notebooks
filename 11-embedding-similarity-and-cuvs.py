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

    return importlib, json, mo, os, platform, re, subprocess


@app.cell
def _(mo):
    NOTEBOOK = "11-embedding-similarity-and-cuvs"
    mo.md(r"""
    # Embedding similarity and cuVS

    Nearest neighbours on **synthetic** vectors: an exact NumPy baseline and, if
    installed, cuVS brute force, compared for recall. Real embeddings are not
    generated here.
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

    return run_command, sanitize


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
    count = mo.ui.slider(1000, 100000, step=1000, value=10000, label="Vectors")
    count
    return (count,)


@app.cell
def _(mo):
    run_button = mo.ui.run_button(label="Run")
    run_button
    return (run_button,)


@app.cell
def _(count, mo, run_button):
    mo.stop(not run_button.value, mo.md("Press **Run** to start. Nothing has executed yet."))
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
