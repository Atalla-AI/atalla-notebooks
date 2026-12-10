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

    return importlib, json, mo, os, platform, re, subprocess, sys


@app.cell
def _(mo):
    NOTEBOOK = "02-rapids-installation-validation"
    mo.md(r"""
    # RAPIDS installation validation

    Checks candidate RAPIDS packages. **Verify the
    [platform support matrix](https://docs.nvidia.com/datascience/platform-support/) first.**
    RAPIDS 26.12 was released on 2026-12-09; the default candidate remains the founder's 26.10.
    "Resolve only" changes nothing. Installing is explicit. Each smoke test runs in
    its own process, so a broken library cannot take down the notebook.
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
    version_input = mo.ui.text(value="26.10.*", label="RAPIDS version")
    package_select = mo.ui.multiselect(
        ["cudf-cu13", "rmm-cu13", "cudf-polars-cu13", "cuml-cu13", "cuvs-cu13", "cugraph-cu13",
         "nx-cugraph-cu13", "cucim-cu13", "pylibraft-cu13", "dask-cudf-cu13", "raft-dask-cu13",
         "nvforest-cu13"],
        value=["cudf-cu13", "rmm-cu13"], label="Packages (start minimal)")
    mode = mo.ui.dropdown(["smoke test only", "resolve only", "install"], value="smoke test only",
                          label="Action")
    mo.vstack([version_input, package_select, mode])
    return mode, package_select, version_input


@app.cell
def _(mo):
    run_button = mo.ui.run_button(label="Run")
    run_button
    return (run_button,)


@app.cell
def _(mo, mode, package_select, run_button, run_command, sys, version_input):
    mo.stop(not run_button.value, mo.md("Press **Run** to start. Nothing has executed yet."))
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
