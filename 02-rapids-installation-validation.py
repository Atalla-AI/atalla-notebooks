import importlib.metadata
import json
import platform
import re
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

NOTEBOOK = "02-rapids-installation-validation"
RAPIDS_VERSION = "26.10.*"
PACKAGES = ["cudf-cu13", "rmm-cu13"]
# Other candidates from the original notebook:
# cudf-polars-cu13, cuml-cu13, cuvs-cu13, cugraph-cu13,
# nx-cugraph-cu13, cucim-cu13, pylibraft-cu13, dask-cudf-cu13,
# raft-dask-cu13, nvforest-cu13
MODE = "smoke test only"  # "resolve only" or "install"
# Verify https://docs.nvidia.com/datascience/platform-support/ before installing.


def run_command(*args, timeout=600):
    try:
        result = subprocess.run(args, capture_output=True, text=True,
                                errors="replace", timeout=timeout)
        return {"ok": result.returncode == 0, "code": result.returncode,
                "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "code": None, "error": str(exc)}


def sanitize(value):
    if isinstance(value, dict):
        return {key: sanitize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize(item) for item in value]
    if isinstance(value, str):
        value = re.sub(r"GPU-[0-9a-fA-F-]{20,}", "GPU-<redacted>", value)
        value = re.sub(r"/(home|Users)/[^/\s]+", "/<home>", value)
        return re.sub(r"(https?|s3)://[^\s]+", "<url>", value)
    return value


if MODE not in ("smoke test only", "resolve only", "install"):
    raise ValueError("Invalid MODE")
if not PACKAGES:
    raise ValueError("PACKAGES must not be empty")

print(f"Starting {NOTEBOOK}: {MODE}", flush=True)
python_3_13 = sys.version_info[:2] == (3, 13)
gpu = run_command("nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total",
                  "--format=csv,noheader", timeout=30)
try:
    os_name = platform.freedesktop_os_release().get("PRETTY_NAME")
except OSError:
    os_name = platform.system()
environment = {"python": platform.python_version(), "python_3_13": python_3_13,
               "os": os_name, "glibc": platform.libc_ver()[1],
               "gpu": gpu.get("stdout", "").splitlines() if gpu["ok"] else None,
               "gpu_query_details": gpu}
print(json.dumps(sanitize(environment), indent=2), flush=True)

specs = [f"{name}=={RAPIDS_VERSION}" for name in PACKAGES]
results = {"status": "NOT_TESTED", "mode": MODE, "requested": specs}
base = [sys.executable, "-m", "pip", "install", "--extra-index-url=https://pypi.nvidia.com"]
if MODE in ("resolve only", "install") and not python_3_13:
    results["status"] = "PYTHON_VERSION_MISMATCH"
elif MODE == "resolve only":
    print("Resolving packages without installing...", flush=True)
    plan = run_command(*base, "--dry-run", *specs, timeout=1800)
    results.update(status="RESOLVES" if plan["ok"] else "RESOLUTION_FAILED", resolution=plan)
elif MODE == "install":
    print("Installing requested RAPIDS packages...", flush=True)
    installation = run_command(*base, *specs, timeout=3600)
    results.update(status="INSTALLED" if installation["ok"] else "INSTALL_FAILED", install=installation)

# Each test runs in a separate Python process.
tests = {
    "cudf": "import cudf; assert int(cudf.Series([1,2,3]).sum()) == 6; print(cudf.__version__)",
    "rmm": "import rmm; rmm.DeviceBuffer(size=1024); print(rmm.__version__)",
    "cupy": "import cupy; assert int(cupy.arange(10).sum()) == 45; print(cupy.__version__)",
    "cuvs": "import cuvs; print(cuvs.__version__)",
    "cuml": "import cuml; print(cuml.__version__)",
}
results["smoke"] = {}
results["smoke_details"] = {}
for name, code in tests.items():
    print(f"Testing {name}...", flush=True)
    probe = run_command(sys.executable, "-c", code, timeout=600)
    missing = f"ModuleNotFoundError: No module named '{name}'" in probe.get("stderr", "")
    test_status = "AVAILABLE" if probe["ok"] else "NOT_INSTALLED" if missing else "FAILED"
    results["smoke"][name] = test_status
    results["smoke_details"][name] = probe
    print(f"{name}: {test_status}", flush=True)

versions = {}
for name in dict.fromkeys(PACKAGES + ["cudf-cu13", "rmm-cu13", "cupy-cuda13x", "cuvs-cu13", "cuml-cu13"]):
    try:
        versions[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        versions[name] = None
results["versions"] = versions
check = run_command(sys.executable, "-m", "pip", "check", timeout=300)
results["pip_check"] = check.get("stdout") or check.get("stderr") or check.get("error")
results["pip_check_details"] = check
results["pip_check_ok"] = check["ok"]
# Only original smoke-test modules mapped to selected packages are required.
module_map = {"cudf-cu13": "cudf", "rmm-cu13": "rmm", "cuvs-cu13": "cuvs", "cuml-cu13": "cuml"}
required_modules = [module_map[name] for name in PACKAGES if name in module_map]
untested_packages = [name for name in PACKAGES if name not in module_map]
results["untested_selected_packages"] = untested_packages
results["validation_status"] = "PASS" if (
    python_3_13 and gpu["ok"] and check["ok"] and not untested_packages
    and all(versions[name] is not None for name in PACKAGES)
    and all(results["smoke"][name] == "AVAILABLE" for name in required_modules)
) else "ATTENTION"
if MODE == "smoke test only":
    results["status"] = results["validation_status"]

output = Path("rapids_installation_validation")
output.mkdir(parents=True, exist_ok=True)
evidence = sanitize({"notebook": NOTEBOOK, "environment": environment, "results": results})
json_text = json.dumps(evidence, indent=2)
(output / "evidence.json").write_text(json_text, encoding="utf-8")
(output / "package-versions.txt").write_text("\n".join(
    f"{name}=={version}" if version is not None else f"{name}: NOT INSTALLED"
    for name, version in versions.items()) + "\n", encoding="utf-8")
zip_path = output / f"{NOTEBOOK}-evidence.zip"
with ZipFile(zip_path, "w", ZIP_DEFLATED) as archive:
    for filename in ("evidence.json", "package-versions.txt"):
        archive.write(output / filename, arcname=filename)
print(json_text)
print(f"\nAction status: {results['status']}")
print(f"Validation status: {results['validation_status']}")
print(f"Evidence archive: {zip_path}")
