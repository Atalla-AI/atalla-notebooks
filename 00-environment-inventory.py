import marimo

app = marimo.App(width="medium")

@app.cell
def _():
    import importlib.metadata
    import json
    import os
    import platform
    import re
    import subprocess
    import sys
    from pathlib import Path
    from zipfile import ZipFile, ZIP_DEFLATED


    def run_command(*args):
        try:
            result = subprocess.run(
                args, capture_output=True, text=True, timeout=60
            )
            return {
                "ok": result.returncode == 0,
                "stdout": result.stdout.strip(),
                "stderr": result.stderr.strip(),
                "returncode": result.returncode,
            }
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"ok": False, "error": str(exc)}


    def sanitize(value):
        text = json.dumps(value, ensure_ascii=True)
        text = re.sub(r"GPU-[0-9a-fA-F-]{20,}", "GPU-<redacted>", text)
        text = re.sub(r'/(home|Users)/[^/\\"\s]+', "/<home>", text)
        text = re.sub(r'(https?|s3)://[^\s\\"]+', "<url>", text)
        return json.loads(text)


    print("Collecting environment inventory...", flush=True)

    packages = sorted({
        f"{dist.metadata['Name']}=={dist.version}"
        for dist in importlib.metadata.distributions()
        if dist.metadata.get("Name")
    }, key=str.lower)

    gpu = run_command(
        "nvidia-smi",
        "--query-gpu=name,driver_version,compute_cap,memory.total,power.limit",
        "--format=csv,noheader",
    )
    gpu_summary = run_command("nvidia-smi")
    nvcc = run_command("nvcc", "--version")

    try:
        os_name = platform.freedesktop_os_release().get("PRETTY_NAME")
    except OSError:
        os_name = platform.system()

    evidence = sanitize({
        "notebook": "00-environment-inventory",
        "environment": {
            "python": platform.python_version(),
            "os": os_name,
            "glibc": platform.libc_ver()[1],
            "architecture": platform.machine(),
            "logical_cpus": os.cpu_count(),
        },
        "results": {
            "status": "RECORDED",
            "python_3_13": sys.version_info[:2] == (3, 13),
            "gpu_query": gpu,
            "nvidia_smi": gpu_summary,
            "nvcc": nvcc,
            "package_count": len(packages),
            "packages": packages,
        },
    })

    output = Path("environment_inventory")
    output.mkdir(exist_ok=True)

    json_text = json.dumps(evidence, indent=2)
    (output / "evidence.json").write_text(json_text, encoding="utf-8")
    (output / "pip-packages.txt").write_text(
        "\n".join(evidence["results"]["packages"]) + "\n", encoding="utf-8"
    )

    with ZipFile(output / "00-environment-inventory-evidence.zip", "w", ZIP_DEFLATED) as archive:
        for filename in ("evidence.json", "pip-packages.txt"):
            archive.write(output / filename, arcname=filename)

    print(json_text)
    print("\nInventory complete.")
    print("Files saved in:", output)
    return


if __name__ == "__main__":
    app.run()
