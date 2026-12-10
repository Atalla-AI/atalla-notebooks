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
    NOTEBOOK = "15-release-evidence-export"
    mo.md(r"""
    # Release evidence export

    Collects the evidence zips you downloaded from the other notebooks into one
    record. A check counts as passed **only** if its uploaded evidence says so.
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
    uploads = mo.ui.file(filetypes=[".zip"], multiple=True, label="Evidence zips")
    uploads
    return (uploads,)


@app.cell
def _(mo):
    run_button = mo.ui.run_button(label="Run")
    run_button
    return (run_button,)


@app.cell
def _(json, mo, run_button, uploads):
    mo.stop(not run_button.value, mo.md("Press **Run** to start. Nothing has executed yet."))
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
