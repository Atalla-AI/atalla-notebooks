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

    return (
        Path,
        importlib,
        json,
        mo,
        os,
        platform,
        re,
        subprocess,
        sys,
        tempfile,
    )


@app.cell
def _(mo):
    NOTEBOOK = "06-native-sm120-build-and-smoke"
    mo.md(r"""
    # Native sm_120 build and smoke test

    Clones `atalla-cuda` at a pinned commit, builds, inspects the binary, runs both
    kernels once and packages an **UNVALIDATED** artifact. Needs `nvcc`, CMake and CuPy.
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
def _(Path, mo, run_button, run_command, sys, tempfile):
    mo.stop(not run_button.value, mo.md("Press **Run** to start. Nothing has executed yet."))
    _folder = Path(tempfile.mkdtemp()) / "atalla-cuda"
    _steps = {"clone": run_command("git", "clone", "--quiet", "https://github.com/Atalla-AI/atalla-cuda", str(_folder))}
    _steps["checkout"] = run_command("git", "-C", str(_folder), "checkout", "--quiet", "9dc802321d5b00702eeece94946d6df67cc3e11b")
    _steps["build"] = run_command("bash", str(_folder / "scripts/build_sm120.sh"))
    _library = _folder / "build-sm120" / "libatalla_cuda.so"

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
