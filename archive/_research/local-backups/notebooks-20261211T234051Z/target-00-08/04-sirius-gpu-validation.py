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

    return importlib, json, mo, os, platform, re, subprocess, sys, tempfile


@app.cell
def _(mo):
    NOTEBOOK = "04-sirius-gpu-validation"
    mo.md(r"""
    # Sirius GPU validation

    Sirius ships as a DuckDB core extension from **2.0.1** and needs compute
    capability 7.5+ and `io_uring`. This session's DuckDB is left alone: 2.0.1 is
    installed into a temporary folder and used in a subprocess.
    **Sirius falls back to the CPU silently**, so matching results alone prove
    nothing; read `sirius_status` and the engine log.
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
    run_button = mo.ui.run_button(label="Run")
    run_button
    return (run_button,)


@app.cell
def _(json, mo, run_button, run_command, sys, tempfile):
    mo.stop(not run_button.value, mo.md("Press **Run** to start. Nothing has executed yet."))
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
