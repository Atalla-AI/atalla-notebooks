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

    return Path, importlib, json, mo, os, platform, re, subprocess, tempfile


@app.cell
def _(mo):
    NOTEBOOK = "05-native-sm120-compiler-preflight"
    mo.md(r"""
    # Native sm_120 compiler preflight

    Compiles and runs a minimal `sm_120` kernel. If compilation works but execution
    fails on the exposed driver, the exact error is recorded. The driver is not changed.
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
def _(Path, mo, run_button, run_command, tempfile):
    mo.stop(not run_button.value, mo.md("Press **Run** to start. Nothing has executed yet."))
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
      std::printf("%d %d %d %d\\n", host[0], host[1], host[2], host[3]);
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
