import importlib.metadata
import json
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

NOTEBOOK = "01-python-dependency-preflight"
CORE = ("duckdb", "polars", "pyarrow", "pydantic", "sqlglot", "typer", "PyYAML")
OPTIONAL = ("marimo", "numpy", "huggingface_hub", "torch")


def run_command(*args, timeout=60):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return {"ok": result.returncode == 0, "code": result.returncode,
                "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "code": None, "error": str(exc)}


def sanitize(value):
    text = json.dumps(value, ensure_ascii=True)
    text = re.sub(r"GPU-[0-9a-fA-F-]{20,}", "GPU-<redacted>", text)
    text = re.sub(r'/(home|Users)/[^/\\"\s]+', '/<home>', text)
    text = re.sub(r'(https?|s3)://[^\s\\"]+', '<url>', text)
    return json.loads(text)


print("Starting Atalla Python dependency preflight...", flush=True)
versions = {}
for name in CORE + OPTIONAL:
    try:
        versions[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        versions[name] = None

missing_core = [name for name in CORE if versions[name] is None]
python_3_13 = sys.version_info[:2] == (3, 13)
print("Checking installed dependency consistency...", flush=True)
pip_check = run_command(sys.executable, "-m", "pip", "check", timeout=300)
gpu = run_command("nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total", "--format=csv,noheader", timeout=30)
try:
    os_name = platform.freedesktop_os_release().get("PRETTY_NAME")
except OSError:
    os_name = platform.system()

status = "PASS" if python_3_13 and not missing_core and pip_check["ok"] else "ATTENTION"
evidence = sanitize({
    "notebook": NOTEBOOK,
    "environment": {
        "python": platform.python_version(), "os": os_name,
        "glibc": platform.libc_ver()[1],
        "gpu": gpu.get("stdout", "").splitlines() if gpu["ok"] else None,
    },
    "results": {
        "status": status, "python_3_13": python_3_13,
        "versions": versions, "missing_core": missing_core,
        "pip_check": pip_check.get("stdout") or pip_check.get("stderr") or pip_check.get("error"),
        "pip_check_ok": pip_check["ok"], "pip_check_details": pip_check,
        "gpu_query_details": gpu,
        "free_disk_gb_reported": round(shutil.disk_usage(".").free / 1e9, 1),
    },
})

output = Path("python_dependency_preflight")
output.mkdir(parents=True, exist_ok=True)
json_text = json.dumps(evidence, indent=2)
(output / "evidence.json").write_text(json_text, encoding="utf-8")
(output / "package-versions.txt").write_text("\n".join(f"{name}=={version}" if version is not None else f"{name}: NOT INSTALLED" for name, version in versions.items()) + "\n", encoding="utf-8")
zip_path = output / f"{NOTEBOOK}-evidence.zip"
with ZipFile(zip_path, "w", ZIP_DEFLATED) as archive:
    for filename in ("evidence.json", "package-versions.txt"):
        archive.write(output / filename, arcname=filename)

print(json_text)
print(f"\nPreflight status: {status}")
print(f"Evidence archive: {zip_path}")
