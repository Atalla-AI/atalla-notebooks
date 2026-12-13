"""Run under ``python -S`` so no system site-packages are visible. argv[1]: JSON spec.

Executes the real notebook_src/prelude.py definitions with ONLY the listed paths importable, optionally
replacing the pip boundary with a fake. Prints one ``HARNESS_RESULT:{json}`` line.
"""

import json
import os
import sys
from pathlib import Path

spec = json.loads(sys.argv[1])
sys.path[:0] = spec["paths"]
sys.path.insert(0, str(Path(__file__).parent))
import fakesdk  # noqa: E402

source = Path(spec["prelude"]).read_text().replace("@@SDK_PIN@@", spec["pin"])
ns = {"__name__": "harness"}
exec(compile(source, "prelude.py", "exec"), ns)

calls = []
pip = spec.get("pip")


def fake_run_command(args, timeout=120, env=None, cwd=None):
    calls.append([str(a) for a in args])
    if pip is None:
        raise AssertionError("no subprocess/pip call is allowed in this scenario")
    if pip["mode"] == "fail":
        return {"code": 1, "stdout": "", "stderr": "network down token=ghp_" + "a" * 36}
    assert "--target" not in args and "--no-deps" in args, "the SDK is installed in place, without dependencies"
    site = Path(spec["out"]).parent / "fake-site-packages"  # stands in for the interpreter's own site-packages
    fakesdk.make_dist(site, commit=pip["commit"], version=pip.get("version", "0.1.0a1"))
    sys.path.insert(0, str(site))
    return {"code": 0, "stdout": "", "stderr": ""}


ns["run_command"] = fake_run_command
if spec.get("preload_fake_module"):
    import types
    module = types.ModuleType("atalla")
    module.__file__ = "/nonexistent/atalla/__init__.py"
    sys.modules["atalla"] = module
out = Path(spec["out"])
result = {}
if spec["call"] == "identity":
    result["identity"] = ns["sdk_identity"](spec.get("expected"), spec.get("strict", False))
else:
    OUT, _ = ns["prepare_output"]("t", out)
    ev = ns["Evidence"]("t", "scope", OUT)
    try:
        ns["require_sdk_vcs"](ev, out)
        result["exit"] = None
    except SystemExit as stop:
        result["exit"] = stop.code
    result["sdk"] = ev.data["sdk"]
    result["errors"] = ev.data["errors"]
    result["status"] = ev.data["status"]
result["calls"] = calls
result["tree"] = sorted(str(p.relative_to(out)) for p in out.rglob("*")) if out.exists() else []
print("HARNESS_RESULT:" + json.dumps(result, default=str))
