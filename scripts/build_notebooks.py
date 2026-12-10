"""Source of truth for the notebooks. Regenerate:  cd scripts && python3.13 notebook_specs.py

Uses marimo's own code generator so every file is a native marimo notebook that
is self-contained: shared cells are copied into each one on purpose.
"""

from pathlib import Path
from textwrap import dedent

from marimo._ast import codegen
from marimo._ast.cell import CellConfig

ROOT = Path(__file__).resolve().parents[1]
SDK_COMMIT = "16c649dc0719c4b35e2e1abad8d844fdfd304b6c"
CUDA_COMMIT = "9dc802321d5b00702eeece94946d6df67cc3e11b"

IMPORTS = '''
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
'''

HELPERS = '''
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
    text = re.sub(r"/(home|Users)/[^/\\\\\\"\\s]+", "/<home>", text)
    text = re.sub(r"(https?|s3)://[^\\s\\\\\\"]+", "<url>", text)
    return json.loads(text)


def package_versions(*names):
    found = {}
    for name in names:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    return found
'''

PROBE = '''
_gpu = run_command("nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total",
                   "--format=csv,noheader", timeout=30)
environment = {
    "python": platform.python_version(),
    "os": platform.freedesktop_os_release().get("PRETTY_NAME"),
    "glibc": platform.libc_ver()[1],
    "gpu": _gpu.get("stdout", "").strip().splitlines() if _gpu["ok"] else None,
}
mo.vstack([mo.md("**Detected now** (probed, not assumed):"), mo.json(sanitize(environment))])
'''

EVIDENCE = '''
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
'''

INSTALL_CELL = '''
mo.stop(not install_button.value, mo.md("Atalla install not requested in this session."))
_done = run_command(sys.executable, "-m", "pip", "install", ATALLA_REQUIREMENT)
mo.md("Atalla installed." if _done["ok"] else f"Install failed:\\n```\\n{_done.get('stderr', _done)}\\n```")
'''


def notebook(name, title, intro, action, *, atalla=False, controls=None):
    cells = [dedent(IMPORTS).strip()]
    cells.append(f'NOTEBOOK = "{name}"\nmo.md(r"""\n# {title}\n\n{dedent(intro).strip()}\n""")')
    cells.append(dedent(HELPERS).strip())
    cells.append(dedent(PROBE).strip())
    if atalla:
        cells.append(
            f'ATALLA_REQUIREMENT = "atalla-ai @ git+https://github.com/Atalla-AI/atalla@{SDK_COMMIT}"\n'
            'install_button = mo.ui.run_button(label="Install Atalla (pinned commit)")\ninstall_button')
        cells.append(dedent(INSTALL_CELL).strip())
    if controls:
        cells.append(dedent(controls).strip())
    cells.append('run_button = mo.ui.run_button(label="Run")\nrun_button')
    cells.append('mo.stop(not run_button.value, mo.md("Press **Run** to start. Nothing has executed yet."))\n'
                 + dedent(action).strip())
    cells.append(dedent(EVIDENCE).strip())
    source = codegen.generate_filecontents(cells, ["_"] * len(cells), [CellConfig()] * len(cells))
    (ROOT / f"{name}.py").write_text(source)
