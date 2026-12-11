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
NOTEBOOK = "05-native-sm120-compiler-preflight"

# # Native sm_120 compiler preflight
# 
# Compiles and runs a minimal `sm_120` kernel. If compilation works but execution
# fails on the exposed driver, the exact error is recorded. The driver is not changed.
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
def find_tool(name, distribution):
    found = shutil.which(name)
    if found:
        return found
    try:
        dist = importlib.metadata.distribution(distribution)
        for entry in dist.files or []:
            if Path(entry).name == name:
                path = dist.locate_file(entry)
                if path.is_file() and os.access(path, os.X_OK):
                    return str(path)
    except importlib.metadata.PackageNotFoundError:
        pass
    for root in (Path("/usr/local/cuda"), *Path("/usr/local").glob("cuda-*")):
        path = root / "bin" / name
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    return None

nvcc = find_tool("nvcc", "nvidia-cuda-nvcc")
cuobjdump = find_tool("cuobjdump", "nvidia-cuda-cuobjdump")
try:
    _source = r'''
    #include <cstdio>
    #include <cstdlib>
    __global__ void twice(int *x) { x[threadIdx.x] *= 2; }
    int main() {
      int host[4] = {1, 2, 3, 4}, *device = nullptr;
      auto check = [](cudaError_t e) { if (e) { std::puts(cudaGetErrorString(e)); std::exit(1); } };
      check(cudaMalloc(&device, sizeof host));
      check(cudaMemcpy(device, host, sizeof host, cudaMemcpyHostToDevice));
      twice<<<1, 4>>>(device);
      check(cudaGetLastError());
      check(cudaMemcpy(host, device, sizeof host, cudaMemcpyDeviceToHost));
      check(cudaDeviceSynchronize());
      check(cudaFree(device));
      std::printf("%d %d %d %d\n", host[0], host[1], host[2], host[3]);
    }
    '''
    with tempfile.TemporaryDirectory() as _folder:
        Path(_folder, "k.cu").write_text(_source)
        _compile = run_command(nvcc or "nvcc", "-gencode=arch=compute_120,code=sm_120", "k.cu", "-o", "k", cwd=_folder)
        _execute = run_command(f"{_folder}/k", timeout=120) if _compile["ok"] else None
        _code = run_command(cuobjdump or "cuobjdump", "--list-elf", "k", cwd=_folder) if _compile["ok"] else None
    _passed = bool(_execute and _execute["ok"] and _execute["stdout"].strip() == "2 4 6 8")
    results = {"status": "PASS" if _passed else "FAIL", "nvcc": run_command(nvcc or "nvcc", "--version"),
               "compile": _compile, "device_code": _code, "execute": _execute}
    results["binary_inspection"] = (
        "SM120_CONFIRMED" if _code and _code["ok"] and "sm_120" in _code["stdout"]
        else "NOT_VERIFIED")
    results["tool_paths"] = {"nvcc": nvcc, "cuobjdump": cuobjdump}
except Exception as error:
    results = {"status": "ERROR", "error": f"{type(error).__name__}: {error}"}


# %%
print(json.dumps(sanitize(results), indent=2))
evidence_path = OUTPUT_DIR / f"{NOTEBOOK}-evidence.zip"
with zipfile.ZipFile(evidence_path, "w", zipfile.ZIP_DEFLATED) as archive:
    archive.writestr("evidence.json", json.dumps({"notebook": NOTEBOOK, "environment": sanitize(environment), "results": sanitize(results)}, indent=2))
print(f"Evidence: {evidence_path}")
