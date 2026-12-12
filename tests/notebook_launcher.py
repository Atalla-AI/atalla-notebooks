"""Run the Atalla cells of a marimo notebook as plain Python, under ``python -S``.

    python -S notebook_launcher.py PATHS NOTEBOOK.py

PATHS (':'-separated) are the only import locations. Only cells that need the marimo UI (``mo``) are skipped. The RAPIDS
bootstrap cell DOES run, but it is inert without ATALLA_ENABLE_GPU/ATALLA_ENGINE=gpu and in CPU-only mode,
and this launcher refuses to run it when a GPU is requested and allowed. The
remaining cells (imports, Atalla checks, gate) run in one namespace in file order. ``NotebookExit``
maps to a process exit status the way ``SystemExit`` did in the plain scripts.
"""

import ast
import sys

paths, script = sys.argv[1].split(":"), sys.argv[2]
sys.path[:0] = [p for p in paths if p]
import os

_wants_gpu = os.environ.get("ATALLA_ENABLE_GPU") == "1" or os.environ.get("ATALLA_ENGINE", "").lower() == "gpu"
_cpu_only = os.environ.get("ATALLA_CPU_ONLY") == "1" or os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1")
if _wants_gpu and not _cpu_only and os.environ.get("ATALLA_LAUNCHER_ALLOW_GPU") != "1":
    raise SystemExit("refusing to run the GPU bootstrap cell from the test launcher (set ATALLA_LAUNCHER_ALLOW_GPU=1 on a GPU machine)")
source = open(script, encoding="utf-8").read()
body = []
for node in ast.parse(source).body:
    if not isinstance(node, ast.FunctionDef):
        continue
    params = {a.arg for a in node.args.args}
    text = ast.get_source_segment(source, node) or ""
    if "mo" in params or "import marimo" in text:
        continue
    body.extend(s for s in node.body if not isinstance(s, ast.Return))
namespace = {"__name__": "marimo_notebook_under_test", "__file__": script}
try:
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), script, "exec"), namespace)
except BaseException as error:  # noqa: BLE001 - mirror the exit-status contract of the old plain scripts
    if type(error).__name__ == "NotebookExit":
        code = error.args[0] if error.args else 1
        if isinstance(code, int):
            raise SystemExit(code)
        print(code, file=sys.stderr)
        raise SystemExit(1)
    raise
