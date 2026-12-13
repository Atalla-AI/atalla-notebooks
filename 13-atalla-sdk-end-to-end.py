import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell(hide_code=True)
def _():
    import marimo as mo

    mo.md(
        r"""
        # 13 - Atalla SDK end to end (CPU by default; optional explicit GPU phase)

        One versioned pipeline over synthetic tickets:
        load -> profile -> exact dedup -> normalize -> PII detect+mask -> validate -> export Parquet + JSONL
        -> SHA-256 manifest -> independent integrity re-check -> report.

        * Default (laptop or molab, no GPU needed): CPU path, status `CPU_ONLY` when every check passes.
        * `ATALLA_ENGINE=gpu` (molab only, explicit): additionally runs the SDK worker's CuPy dedupe step and reads the
          **actual** backend recorded per step. Only an observed `rapids-worker-gpu` step (worker backend `cupy-gpu`) with results equal to the CPU
          run can earn `GPU_VALIDATED`; a requested-but-unused or failed GPU is reported as such.
        * The manifest is not trusted to certify itself: outputs are hashed independently, hashes recorded
          outside the manifest are compared, and a tamper test (including a rewritten manifest) must be caught.
        * Outputs for notebook 14 are written to `<output>/13-atalla-sdk-end-to-end/export/`.

        > **GPU (opt-in, molab's own environment).** Nothing GPU-related runs unless you set `ATALLA_ENABLE_GPU=1` (or
        > `ATALLA_ENGINE=gpu`) once before opening the notebook, and never when `ATALLA_CPU_ONLY=1`. With the opt-in, the
        > dependency cell uses the interpreter this notebook already runs in and its own `pip`: no virtual environment, no
        > `--target` folder, no launcher. It reuses every compatible preinstalled package, asks pip's resolver what the extra
        > GPU packages need, **verifies that plan against everything that stays installed** (including pins that arrive through
        > extras, such as torch's `cuda-toolkit==13.0.2`) and installs only the verified additions - or reports
        > `DEPENDENCY_BLOCKED` and installs nothing. GPU work then runs in a fresh worker process of the SDK that imports the GPU
        > libraries, so this kernel never loads them. cuDF, cuML, cuGraph, Dask-cuDF and cuDF-Polars cannot be added to molab's
        > environment without breaking its declared pins; they are not used here. Everything is lost when the session ends:
        > download the evidence ZIPs from the last cell before closing it.
        """
    )
    return (mo,)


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

    import zipfile
    import textwrap
    import base64
    import datetime
    import hashlib
    import inspect
    import traceback
    return (Path, base64, datetime, hashlib, importlib, inspect, json, os, platform, re, shutil, subprocess, sys, tempfile, traceback, zipfile)


@app.cell
def _(Path, datetime, hashlib, importlib, json, os, re, subprocess, sys, tempfile):
    # ---- Atalla native dependency cell (ACTIVE for notebooks 10-13, 16, 18; replaces the venv first cell) ----
    # An ordinary Python cell. No virtual environment, no uv environment, no --target folder, no custom launcher,
    # no library-path edits. It runs in the interpreter the notebook already uses and calls that interpreter's own pip.
    #   1. read what molab preinstalled (importlib.metadata: what `pip list` shows);
    #   2. skip every requested package that is already installed and compatible (reuse);
    #   3. ask pip's real resolver (`pip install --dry-run --report`) what the remaining packages need;
    #   4. VERIFY that plan against the declared requirements of every package that stays installed, including pins
    #      that arrive through extras (torch -> cuda-toolkit[nvjitlink]==13.0.2 -> nvidia-nvjitlink==13.0.88.*),
    #      which pip itself does not check; if a kept package would break, give pip that requirement as a constraint
    #      and resolve again; if pip then has no solution the cell reports DEPENDENCY_BLOCKED with the resolver's own
    #      message and installs NOTHING;
    #   5. install exactly the verified plan (hashes from the resolver report, --no-deps), then `pip check` must not
    #      report anything the baseline did not, then the packages are probed in a fresh process (not imported here).
    # Nothing here installs without ATALLA_ENABLE_GPU=1 / ATALLA_ENGINE=gpu, and nothing runs in CPU-only mode.
    # Recovery needs no special switch: an installed package is reused, so re-running the notebook only repeats the probes.
    RAPIDS_PROFILE = "molab-native-py313"
    DEPS_TIERS = ('cupy',)  # the tiers this notebook needs, in order
    # Verified in a dry run against molab's 2026-12-13 preinstalled set (torch 2.11, polars 2.0, pyarrow 26, numba 0.68):
    #   cupy  -> adds cupy-cuda13x only; changes no preinstalled package.
    #   cuvs  -> adds cuvs-cu13 26.6.* and its libraries; changes no preinstalled package once torch's nvJitLink pin is respected.
    # Not installable without breaking torch's declared pins (so never installed by a notebook): cuDF (nvidia-nvjitlink>=13.3,
    # pandas/pyarrow/numba pins), cuDF-Polars, Dask-cuDF, cuML, cuGraph. See notebook 16 and docs/MOLAB_NATIVE_DEPENDENCIES.md.
    DEPS_TIER_PACKAGES = {"cupy": ["cupy-cuda13x>=14.1.1,<15"], "cuvs": ["cuvs-cu13==26.6.*"]}
    DEPS_PROBES = {
        "cupy": "import cupy as c; assert int(c.arange(10).sum()) == 45; c.cuda.runtime.deviceSynchronize()",
        "cuvs": ("import cupy as c; from cuvs.neighbors import brute_force as b; x=c.asarray([[0.,0.],[0.,1.],[9.,9.],[9.,8.]],dtype=c.float32); "
                 "i=b.build(x,metric='sqeuclidean'); d,n=b.search(i,x,1); c.cuda.runtime.deviceSynchronize(); "
                 "assert c.asarray(n).ravel().tolist()==[0,1,2,3]"),
    }
    DEPS_TIMEOUTS = {"smi": 20, "resolve": 900, "install": 3600, "check": 300, "probe": 600, "freeze": 120}
    DEPS_INDEX_HOSTS = ("pypi.org", "files.pythonhosted.org") + tuple(h for h in os.environ.get("ATALLA_PIP_EXTRA_HOSTS", "").split(",") if h)
    DEPS_PROTECTED = ("polars", "polars-runtime-32", "pyarrow", "pandas", "numpy", "duckdb", "pydantic", "pydantic-core", "pyyaml",
                      "sqlglot", "typer", "packaging", "marimo", "torch", "jax", "jaxlib", "scipy", "scikit-learn")
    rapids_state = {"profile": RAPIDS_PROFILE, "status": "NOT_REQUESTED", "reason": None, "failure_code": None, "tiers": list(DEPS_TIERS),
                    "python": None, "dir": None, "reused": False, "gpu": None, "steps": [], "probes": {}, "versions": {}, "lock": None,
                    "rounds": [], "plan": None, "baseline_pip_check": None, "after_pip_check": None, "same_environment": True,
                    "started_utc": None, "ended_utc": None}


    def deps_canon(name):
        return re.sub(r"[-_.]+", "-", str(name)).lower()


    def deps_clean(text, limit=1500):
        text = re.sub(r"(?:/home|/Users|/root|/tmp|/var|/marimo|/mnt|/media)[^\s'\"]*", "<path>", str(text or ""))
        text = re.sub(r"(?i)(token|secret|password|api[_-]?key)[=: ]+\S+", r"\1=<redacted>", text)
        return text[-limit:]


    def deps_run(label, args, timeout, env=None):
        """Bounded child process, no shell. Records a sanitized step; never raises for a non-zero exit."""
        try:
            done = subprocess.run([str(a) for a in args], capture_output=True, text=True, timeout=timeout, env=env, check=False)
            step = {"label": label, "code": done.returncode, "stderr": deps_clean(done.stderr), "stdout": deps_clean(done.stdout, 500)}
        except subprocess.TimeoutExpired:
            step, done = {"label": label, "code": None, "stderr": f"timeout after {timeout}s", "stdout": ""}, None
        except OSError as error:
            step, done = {"label": label, "code": None, "stderr": f"{type(error).__name__}", "stdout": ""}, None
        rapids_state["steps"].append(step)
        return done


    def deps_env():
        """Environment of the child processes: what pip and the CUDA libraries need, nothing that edits import or library paths."""
        keep = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "CUDA_VISIBLE_DEVICES", "PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "PIP_CONFIG_FILE",
                "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "VIRTUAL_ENV")
        env = {k: os.environ[k] for k in keep if k in os.environ}
        env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
        return env


    def deps_failure_code(text):
        low = str(text).lower()
        for needle, code in (("insufficientdriver", "INSUFFICIENT_DRIVER"), ("driver version is insufficient", "INSUFFICIENT_DRIVER"),
                             ("nvml", "NVML_MISSING"), ("no cuda-capable device", "DEVICE_UNAVAILABLE"),
                             ("cudaerrornodevice", "DEVICE_UNAVAILABLE"), ("undefined symbol", "ABI_CONFLICT"),
                             ("resolutionimpossible", "RESOLVER_FAILURE"), ("no matching distribution", "RESOLVER_FAILURE"),
                             ("could not find a version", "RESOLVER_FAILURE"), ("timeout", "TIMEOUT")):
            if needle in low:
                return code
        return "OPERATION_ERROR"


    def deps_installed(path=None):
        """{canonical name: {"name", "version", "requires", "extras"}} of what is installed right now (path=None: this interpreter)."""
        index = {}
        for dist in importlib.metadata.distributions(path=list(path)) if path else importlib.metadata.distributions():
            name = dist.metadata["Name"]
            if name and deps_canon(name) not in index:
                index[deps_canon(name)] = {"name": name, "version": dist.version, "requires": list(dist.requires or []),
                                           "extras": list(dist.metadata.get_all("Provides-Extra") or [])}
        return index


    def deps_satisfied(index, requirement):
        """Is ``requirement`` (a pip requirement string) already met by an installed distribution?"""
        from packaging.requirements import Requirement
        from packaging.version import InvalidVersion, Version

        req = Requirement(requirement)
        have = index.get(deps_canon(req.name))
        if have is None:
            return False
        try:
            return not req.specifier or req.specifier.contains(Version(have["version"]), prereleases=True)
        except InvalidVersion:
            return False


    def deps_requirement_checks(index, final, kept, marker_env=None):
        """Every declared requirement of every KEPT package against the FINAL set, extras chains expanded.

        Returns violations {"package", "requirement", "needs", "have", "via"}. ``index`` is the installed set, ``final`` maps a
        canonical name to {"version", "requires"} after the plan and ``kept`` is the set of names that stay unchanged. A requirement
        behind a false environment marker is ignored, and so is an optional extra of a kept package unless another package asks for
        it (torch asks for cuda-toolkit[nvjitlink], so the pins of that extra count)."""
        from packaging.markers import default_environment
        from packaging.requirements import Requirement
        from packaging.version import InvalidVersion, Version

        base = dict(default_environment(), **(marker_env or {}))
        violations, seen = [], set()

        def active(req, extra):
            return req.marker is None or bool(req.marker.evaluate({**base, "extra": extra}))

        def satisfied(req, version):
            try:
                return not req.specifier or req.specifier.contains(Version(version), prereleases=True)
            except InvalidVersion:
                return True  # local builds cannot be compared

        def check(owner, text, via, depth):
            req = Requirement(text)
            have = final.get(deps_canon(req.name))
            if have is None or not satisfied(req, have["version"]):
                violations.append({"package": owner, "requirement": text, "needs": str(req.specifier) or "any",
                                   "have": None if have is None else have["version"], "via": list(via)})
                return
            if depth >= 4:
                return
            for extra in sorted(req.extras):
                key = (owner, deps_canon(req.name), extra)
                if key in seen:
                    continue
                seen.add(key)
                for inner_text in have["requires"]:
                    inner = Requirement(inner_text)
                    if inner.marker is not None and active(inner, extra) and not active(inner, ""):
                        plain = Requirement(inner_text)
                        plain.marker = None
                        check(owner, str(plain), via + [f"{req.name}[{extra}]"], depth + 1)

        for name in sorted(kept):
            item = index.get(name)
            if not item:
                continue
            for text in item["requires"]:
                req = Requirement(text)
                if active(req, ""):
                    check(item["name"], text, [], 0)
        return violations


    def deps_apply_plan(index, report):
        """Installed index + a pip --report document -> (final, kept, changed, added)."""
        final = {k: {"version": v["version"], "requires": v["requires"]} for k, v in index.items()}
        changed, added = [], []
        for item in report.get("install", []):
            meta = item["metadata"]
            key = deps_canon(meta["name"])
            final[key] = {"version": meta["version"], "requires": list(meta.get("requires_dist") or [])}
            if key in index:
                if index[key]["version"] != meta["version"]:
                    changed.append({"name": meta["name"], "from": index[key]["version"], "to": meta["version"]})
            else:
                added.append({"name": meta["name"], "version": meta["version"]})
        replaced = {deps_canon(c["name"]) for c in changed}
        return final, {k for k in index if k not in replaced}, changed, added


    def deps_constraint_lines(violations, index, extra=()):
        """Constraints that protect the violated requirements and the protected packages (as installed)."""
        wanted = {}
        for v in violations:
            if v["needs"] != "any":
                wanted.setdefault(deps_canon(re.split(r"[\s;<>=!~\[(]", v["requirement"], maxsplit=1)[0]), set()).add(v["needs"])
        lines = [f"{name}{','.join(sorted(specs))}" for name, specs in sorted(wanted.items())]
        lines += [f"{name}=={index[name]['version']}" for name in DEPS_PROTECTED if name in index]
        return sorted(set(lines) | set(extra))


    def deps_plan(requested, index, work, rounds=8):
        """Resolve with pip, verify against what stays installed, constrain and repeat -> (status, plan or None, message)."""
        constraints = []
        for number in range(1, rounds + 1):
            report_path, constraint_path = work / f"resolution-{number}.json", work / f"constraints-{number}.txt"
            constraint_path.write_text("".join(c + "\n" for c in constraints))
            args = [sys.executable, "-m", "pip", "install", "--dry-run", "--only-binary=:all:", "--no-cache-dir", "--report", report_path]
            if constraints:
                args += ["-c", constraint_path]
            done = deps_run(f"pip dry-run {number}", args + list(requested), DEPS_TIMEOUTS["resolve"], deps_env())
            record = {"round": number, "constraints": len(constraints), "exit": None if done is None else done.returncode}
            rapids_state["rounds"].append(record)
            if done is None or done.returncode != 0:
                record["conflict"] = deps_clean(done.stderr if done else "timeout", 1800)
                return "BLOCKED", None, record["conflict"]
            report = json.loads(report_path.read_text())
            final, kept, changed, added = deps_apply_plan(index, report)
            violations = deps_requirement_checks(index, final, kept)
            record.update(changed=changed, added=[f"{a['name']}=={a['version']}" for a in added], violations=violations[:20])
            if not violations:
                return "OK", {"report": report, "changed": changed, "added": added, "report_file": report_path.name, "rounds": number}, None
            wanted = deps_constraint_lines(violations, index, constraints)
            if wanted == constraints:
                return "BLOCKED", None, "no further constraint can remove: " + "; ".join(f"{v['package']} needs {v['requirement']}" for v in violations[:5])
            constraints = wanted
        return "BLOCKED", None, "the plan did not settle"


    def deps_hashed_lines(report):
        """requirements lines with sha256 from the resolver report; refuses anything but a wheel from an allowed index host."""
        lines, bad = [], []
        for item in report.get("install", []):
            meta, info = item["metadata"], item["download_info"]
            digest = (info.get("archive_info", {}).get("hashes") or {}).get("sha256")
            host = re.sub(r"^https://([^/]+)/.*$", r"\1", info.get("url", ""))
            if not digest or host not in DEPS_INDEX_HOSTS or not info["url"].endswith(".whl"):
                bad.append(f"{meta['name']} ({host or 'no url'})")
            lines.append(f'{meta["name"]}=={meta["version"]} --hash=sha256:{digest}\n')
        return sorted(lines), bad


    def deps_block(status, reason, code=None):
        rapids_state.update(status=status, reason=deps_clean(reason, 600), failure_code=code)
        return status


    def deps_pip_check():
        done = deps_run("pip check", [sys.executable, "-m", "pip", "check"], DEPS_TIMEOUTS["check"], deps_env())
        text = (done.stdout + done.stderr) if done else "timeout"
        return {"code": None if done is None else done.returncode, "lines": sorted(line.strip() for line in text.splitlines() if line.strip()),
                "sha256": hashlib.sha256(text.encode()).hexdigest()}


    rapids_python = None
    rapids_state["started_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    deps_requested = os.environ.get("ATALLA_ENABLE_GPU") == "1" or os.environ.get("ATALLA_ENGINE", "").lower() == "gpu"
    deps_cpu_only = os.environ.get("ATALLA_CPU_ONLY") == "1" or os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1")
    if not deps_requested:
        deps_block("NOT_REQUESTED", "GPU not requested: set ATALLA_ENABLE_GPU=1 once before opening the notebook to opt in")
    elif deps_cpu_only:
        deps_block("CPU_ONLY_MODE", "ATALLA_CPU_ONLY=1 or CUDA_VISIBLE_DEVICES is empty; nothing is installed and no GPU process is started")
    elif sys.version_info[:2] != (3, 13):
        deps_block("INCOMPATIBLE", "Python 3.13 required")
    else:
        deps_smi = deps_run("nvidia-smi", ["nvidia-smi", "--query-gpu=name,driver_version,compute_cap", "--format=csv,noheader"],
                            DEPS_TIMEOUTS["smi"], deps_env())
        if deps_smi is None or deps_smi.returncode != 0 or not deps_smi.stdout.strip():
            deps_block("GPU_UNAVAILABLE", (deps_smi.stderr if deps_smi else "nvidia-smi unavailable") or "no output",
                       deps_failure_code(deps_smi.stderr if deps_smi else "no device"))
        else:
            deps_name, deps_driver, deps_cap = [part.strip() for part in deps_smi.stdout.splitlines()[0].split(",")]
            rapids_state["status"] = "RUNNING"
            rapids_state["gpu"] = {"name": deps_name, "driver": deps_driver, "compute_capability": deps_cap,
                                   "profile_tested_on_this_capability": False}
            deps_work = Path(tempfile.mkdtemp(prefix="atalla-deps-"))  # report files only; NOT an environment
            rapids_state["dir"] = str(deps_work)
            deps_index = deps_installed()
            rapids_state["baseline_pip_check"] = deps_pip_check()
            deps_wanted = [req for tier in DEPS_TIERS for req in DEPS_TIER_PACKAGES[tier]]
            deps_missing = [req for req in deps_wanted if not deps_satisfied(deps_index, req)]
            rapids_state["reused"] = not deps_missing
            if deps_missing:
                deps_status, deps_found, deps_message = deps_plan(deps_missing, deps_index, deps_work)
                if deps_status != "OK":
                    deps_block("DEPENDENCY_BLOCKED", "no installation was made: " + deps_clean(deps_message, 500),
                               "PREINSTALLED_CONFLICT" if "requires" in str(deps_message) or "needs" in str(deps_message) else deps_failure_code(deps_message))
                else:
                    deps_lines, deps_bad = deps_hashed_lines(deps_found["report"])
                    if not deps_lines or deps_bad:
                        deps_block("RESOLUTION_UNVERIFIED", f"the resolver plan has unverifiable artifacts: {deps_bad}", "RESOLVER_FAILURE")
                    else:
                        (deps_work / "requirements-hashed.txt").write_text("".join(deps_lines))
                        rapids_state["lock"] = {"file": "requirements-hashed.txt", "packages": len(deps_lines), "scope": "resolved in this session only",
                                                "sha256": hashlib.sha256("".join(deps_lines).encode()).hexdigest()}
                        rapids_state["plan"] = {"added": [f"{a['name']}=={a['version']}" for a in deps_found["added"]], "changed": deps_found["changed"],
                                                "rounds": deps_found["rounds"]}
                        deps_done = deps_run("pip install (verified plan, hash-pinned)",
                                             [sys.executable, "-m", "pip", "install", "--no-deps", "--no-cache-dir", "--only-binary=:all:",
                                              "--require-hashes", "-r", deps_work / "requirements-hashed.txt"], DEPS_TIMEOUTS["install"], deps_env())
                        importlib.invalidate_caches()
                        rapids_state["after_pip_check"] = deps_pip_check()
                        new_problems = sorted(set(rapids_state["after_pip_check"]["lines"]) - set(rapids_state["baseline_pip_check"]["lines"]))
                        if not (deps_done and deps_done.returncode == 0):
                            deps_block("INSTALL_FAILED", rapids_state["steps"][-3]["stderr"] if len(rapids_state["steps"]) >= 3 else "pip failed",
                                       deps_failure_code(" ".join(s["stderr"] for s in rapids_state["steps"][-3:])))
                        elif new_problems:
                            deps_block("INSTALL_FAILED", "pip check reports new problems after the install: " + "; ".join(new_problems[:3]), "ABI_CONFLICT")
            if rapids_state["status"] == "RUNNING":  # nothing blocked it: probe each tier in a fresh process (also revalidates a reuse)
                for deps_tier in DEPS_TIERS:
                    deps_out = deps_run(f"probe {deps_tier}", [sys.executable, "-c", DEPS_PROBES[deps_tier]], DEPS_TIMEOUTS["probe"], deps_env())
                    rapids_state["probes"][deps_tier] = {"ok": bool(deps_out and deps_out.returncode == 0),
                                                         "stderr": deps_clean(deps_out.stderr if deps_out else "timeout or start failure", 600)}
                    print(deps_tier, "PASS" if rapids_state["probes"][deps_tier]["ok"] else "FAIL", rapids_state["probes"][deps_tier]["stderr"][-200:], flush=True)
                deps_after = deps_installed()
                for deps_dist in ("cupy-cuda13x", "cuvs-cu13", "numpy", "polars", "pyarrow", "pandas", "numba", "torch", "nvidia-nvjitlink", "cuda-toolkit"):
                    rapids_state["versions"][deps_dist] = (deps_after.get(deps_dist) or {}).get("version")
                deps_failed = [t for t, r in rapids_state["probes"].items() if not r["ok"]]
                if deps_failed:
                    deps_code = deps_failure_code(" ".join(rapids_state["probes"][t]["stderr"] for t in deps_failed))
                    deps_block("GPU_VALIDATION_FAILED", f"probes failed: {deps_failed}", deps_code)
                else:
                    rapids_python = "current"
                    rapids_state.update(status="PASS", reason=None, python="current")
            deps_freeze = deps_run("pip freeze", [sys.executable, "-m", "pip", "freeze"], DEPS_TIMEOUTS["freeze"], deps_env())
            if deps_freeze and deps_freeze.returncode == 0:
                (deps_work / "requirements-resolved.txt").write_text(deps_freeze.stdout)
    rapids_state["ended_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    rapids_report = None
    if rapids_state["dir"]:
        rapids_report = Path(rapids_state["dir"]) / "rapids-bootstrap.json"
        rapids_report.write_text(json.dumps({"schema": "atalla.rapids-bootstrap/2", **rapids_state}, indent=2, default=str))
    print("RAPIDS status:", rapids_state["status"], "| profile:", RAPIDS_PROFILE, "| tiers:", list(DEPS_TIERS), "| same environment:", rapids_python is not None)
    if rapids_state["reason"]:
        print("reason:", rapids_state["reason"])
    return (RAPIDS_PROFILE, rapids_python, rapids_state)


@app.cell
def _(Path, RAPIDS_PROFILE, base64, datetime, hashlib, importlib, inspect, json, os, platform, rapids_python, rapids_state, re, shutil, subprocess, sys, traceback, zipfile):
    class NotebookExit(RuntimeError):
        """marimo-safe replacement for SystemExit; an int first argument is the intended exit code."""


    NOTEBOOK = "13-atalla-sdk-end-to-end"

    # ## Shared prelude (identical in notebooks 09-15)
    #
    # Definitions only. Importing or pasting this block installs nothing and touches no GPU.
    # It provides: output-directory confinement, a sanitizer, an evidence writer, and the
    # `atalla-ai` bootstrap that fails with `DEPENDENCY_BLOCKED` instead of a bare ImportError.

    pass  # provided by the imports cell
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    import importlib.machinery as _importlib_machinery
    import importlib.metadata as _importlib_metadata
    import importlib.util as _importlib_util
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    pass  # provided by the imports cell
    pass  # provided by the imports cell

    EVIDENCE_SCHEMA = "atalla.notebook-evidence/1"
    SDK_DISTRIBUTION = "atalla-ai"
    SDK_REPOSITORY_URL = "https://github.com/Atalla-AI/atalla"
    SDK_PIN = "50f241a67b2be1bd91219e1c32c19a39bc388a93"  # immutable commit this notebook set was validated against
    SDK_MIN_VERSION = "0.1.0a1"
    STATUSES = (
        "PASS", "CPU_ONLY", "GPU_VALIDATED", "DEPENDENCY_BLOCKED", "GPU_UNAVAILABLE", "FAILED",
        "INCOMPATIBLE", "PLATFORM_BLOCKED", "NOT_RUN", "PAYLOAD_READY", "EMULATOR_VALIDATED",
        "PAYLOAD_FIXTURE_ONLY",
    )
    MAX_EVIDENCE_ENTRY_BYTES = 8 * 1024 * 1024

    _FORBIDDEN_ROOTS = ("/etc", "/usr", "/bin", "/sbin", "/lib", "/lib64", "/boot", "/proc", "/sys",
                        "/dev", "/root")


    def utc_now() -> str:
        return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


    def sha256_bytes(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()


    def sha256_file(path) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()


    def canonical_json(value) -> bytes:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                          default=str).encode()


    # --- sanitizer: applied to everything that is written into published evidence ----------------
    _SANITIZERS = [
        (re.compile(r"(?i)\b(?:bearer|authorization|api[_-]?key|token|secret|password)\b[\s:=\"']+"
                    r"[A-Za-z0-9._~+/=-]{6,}"), "<credential>"),
        (re.compile(r"\b(?:gh[pousr]_|github_pat_|hf_|sk-|pk_|AKIA|AIza|xox[abp]-)[A-Za-z0-9_-]{8,}"),
         "<token>"),
        (re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s\"'<>)]+"), "<url>"),
        (re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"),
         "<uuid>"),
        (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "<email>"),
        (re.compile(r"(?<![\w.])(?:/home|/Users|/media|/mnt|/root|/marimo|/tmp|/var|/opt|/workspace"
                    r"|/content)(?:/[^\s\"':,;)\]]*)*"), "<path>"),
        (re.compile(r"(?<![\w.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)"
                    r"(?![\w.])"), "<ip>"),
    ]
    _SECRET_KEYS = re.compile(r"(?i)(token|secret|password|passwd|credential|api[_-]?key|authorization)")


    def sanitize(value):
        """Return ``value`` with tokens, URLs, UUIDs, e-mails, home paths and IPs removed."""
        if isinstance(value, str):
            for pattern, replacement in _SANITIZERS:
                value = pattern.sub(replacement, value)
            return value
        if isinstance(value, dict):
            return {str(k): ("<redacted>" if _SECRET_KEYS.search(str(k)) and isinstance(v, str)
                             else sanitize(v)) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [sanitize(v) for v in value]
        return value


    # --- output directory --------------------------------------------------------------------------
    def resolve_output_root() -> Path:
        """Honor ATALLA_OUTPUT_DIR (default ./atalla-output); refuse traversal and system folders."""
        raw = os.environ.get("ATALLA_OUTPUT_DIR", "atalla-output")
        if ".." in Path(raw).parts:
            raise NotebookExit("ATALLA_OUTPUT_DIR must not contain '..'")
        root = Path(raw).expanduser().resolve()
        if root == Path("/") or any(root == Path(f) or Path(f) in root.parents for f in _FORBIDDEN_ROOTS):
            raise NotebookExit(f"refusing to write evidence under system folder {root}")
        root.mkdir(parents=True, exist_ok=True)
        return root


    def safe_join(base: Path, *parts: str) -> Path:
        """``base/parts`` resolved; it must stay inside ``base`` (symlinks followed)."""
        base = Path(base).resolve()
        target = base.joinpath(*parts).resolve()
        if target != base and base not in target.parents:
            raise ValueError(f"path escapes {base.name}: {'/'.join(parts)}")
        return target


    def prepare_output(notebook: str, root: Path | None = None) -> tuple[Path, Path]:
        """Return ``(out_dir, work_dir)``; ``work`` is recreated, final evidence files are overwritten."""
        root = root or resolve_output_root()
        out = root / notebook
        if out.is_symlink():
            raise NotebookExit(f"{out.name} is a symlink; refusing to use it")
        out.mkdir(parents=True, exist_ok=True)
        out = safe_join(root, notebook)
        work = safe_join(out, "work")
        if work.exists():
            shutil.rmtree(work)
        work.mkdir()
        (out / "private").mkdir(exist_ok=True)
        return out, work


    # --- environment ------------------------------------------------------------------------------
    def package_versions(names) -> dict:
        found = {}
        for name in names:
            try:
                found[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                found[name] = None
        return found


    def environment_info() -> dict:
        return {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "interpreter": Path(sys.executable).name,
            "platform": platform.system(),
            "machine": platform.machine(),
            "libc": " ".join(platform.libc_ver()),
            "cuda_visible_devices_set": "CUDA_VISIBLE_DEVICES" in os.environ,
        }


    def run_command(args, timeout=120, env=None, cwd=None) -> dict:
        """Run a child process without a shell. Never raises for a non-zero exit."""
        try:
            done = subprocess.run([str(a) for a in args], capture_output=True, text=True,
                                  timeout=timeout, env=env, cwd=cwd, check=False)
            return {"code": done.returncode, "stdout": done.stdout, "stderr": done.stderr}
        except subprocess.TimeoutExpired as error:
            return {"code": None, "stdout": error.stdout or "", "stderr": f"timeout after {timeout}s"}
        except OSError as error:
            return {"code": None, "stdout": "", "stderr": f"{type(error).__name__}: {error}"}


    def gpu_info() -> dict:
        """Describe the GPU through nvidia-smi. Does not initialize CUDA in this process."""
        done = run_command(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total",
                            "--format=csv,noheader"], timeout=15)
        if done["code"] != 0 or not done["stdout"].strip():
            return {"available": False, "reason": sanitize((done["stderr"] or "no output").strip()[:200])}
        name, driver, capability, memory = [p.strip() for p in done["stdout"].splitlines()[0].split(",")]
        return {"available": True, "name": name, "driver": driver, "compute_capability": capability,
                "memory": memory}


    def own_source_sha256():
        try:
            return sha256_file(__file__)  # absent when a notebook is pasted into molab cells
        except (NameError, OSError):
            return None


    # --- evidence -----------------------------------------------------------------------------------
    class Evidence:
        """Collects checks and artifacts, then writes a sanitized evidence.json and ZIP."""

        def __init__(self, notebook: str, scope: str, out: Path):
            self.notebook, self.out = notebook, out
            self.data = {
                "schema": EVIDENCE_SCHEMA, "notebook": notebook, "scope": scope,
                "started_utc": utc_now(), "ended_utc": None, "environment": environment_info(),
                "notebook_source_sha256": own_source_sha256(), "sdk": None,
                "backend": {"requested": "cpu", "actual": "cpu"}, "gpu": False, "status": "NOT_RUN",
                "checks": [], "skipped": [], "artifacts": [], "inputs": [], "errors": [], "notes": [],
                "limits": [], "extra": {},
            }
            self._private: list[str] = []
            self._zip_files: dict[str, Path] = {}
            self._names: dict[str, Path] = {}

        # recording -------------------------------------------------------------------------------
        def check(self, name: str, condition, **detail) -> bool:
            passed = bool(condition)
            text = json.dumps(detail, default=str, sort_keys=True)[:400] if detail else ""
            self.data["checks"].append({"name": name, "passed": passed, "detail": sanitize(text)})
            return passed

        def skip(self, name: str, reason: str) -> None:
            self.data["skipped"].append({"name": name, "reason": sanitize(reason)})

        def note(self, text: str) -> None:
            self.data["notes"].append(sanitize(text))

        def limit(self, text: str) -> None:
            self.data["limits"].append(sanitize(text))

        def error(self, where: str, exc: BaseException) -> None:
            """Public: type + sanitized message. Private log: the full traceback."""
            self.data["errors"].append({"where": where, "type": type(exc).__name__,
                                        "message": sanitize(str(exc))[:400]})
            self._private.append(f"[{utc_now()}] {where}\n" + "".join(
                traceback.format_exception(type(exc), exc, exc.__traceback__)))

        def guarded(self, where: str, function, *args, **kwargs):
            """Operation boundary: run ``function``; record failure and return None on exception."""
            try:
                return function(*args, **kwargs)
            except Exception as exc:
                self.error(where, exc)
                self.check(f"{where} completes", False, error=type(exc).__name__)
                return None

        def artifact(self, path, kind: str, rows=None, ship: bool = True) -> dict:
            path = Path(path)
            resolved = path.resolve()
            if path.is_symlink() or not resolved.is_file() or self.out.resolve() not in resolved.parents:
                raise ValueError(f"artifact {path.name!r} must be a regular file (not a symlink) inside the notebook output folder")
            if path.name in {"evidence.json", f"{self.notebook}-evidence.zip"}:
                raise ValueError(f"artifact name {path.name!r} is reserved for the evidence bundle")
            if self._names.setdefault(path.name, resolved) != resolved:
                raise ValueError(f"two different artifacts are both named {path.name!r}; they would overwrite each other")
            entry = {"name": path.name, "kind": kind, "bytes": path.stat().st_size,
                     "sha256": sha256_file(path), "rows": rows}
            self.data["artifacts"].append(entry)
            if ship and entry["bytes"] <= MAX_EVIDENCE_ENTRY_BYTES:
                self._zip_files[path.name] = path
            return entry

        def input(self, name: str, path, rows=None) -> dict:
            entry = {"name": name, "bytes": Path(path).stat().st_size, "sha256": sha256_file(path),
                     "rows": rows}
            self.data["inputs"].append(entry)
            return entry

        def set_sdk(self, sdk: dict) -> None:
            self.data["sdk"] = sdk

        def set_backend(self, requested: str, actual: str, gpu: bool = False) -> None:
            self.data["backend"] = {"requested": requested, "actual": actual}
            self.data["gpu"] = bool(gpu)

        # finishing -------------------------------------------------------------------------------
        def failed_checks(self) -> list[str]:
            return [c["name"] for c in self.data["checks"] if not c["passed"]]

        def finalize(self, success_status: str = "PASS", status: str | None = None) -> str:
            """Pick the status. Any failed check beats ``success_status``; no checks means NOT_RUN."""
            if status is None:
                if self.failed_checks():
                    status = "FAILED"
                elif not self.data["checks"]:
                    status = "NOT_RUN"
                else:
                    status = success_status
            if status not in STATUSES:
                raise ValueError(f"unknown status {status!r}")
            self.data["status"] = status
            return status

        def write(self) -> dict:
            data = self.data
            data["ended_utc"] = utc_now()
            data["counts"] = {"checks": len(data["checks"]),
                              "passed": sum(c["passed"] for c in data["checks"]),
                              "failed": len(self.failed_checks()), "skipped": len(data["skipped"])}
            body = sanitize(data)
            body["integrity"] = {
                "algorithm": "sha256 over canonical JSON of this document without 'integrity'",
                "evidence_body_sha256": sha256_bytes(canonical_json(body)),
                "note": "Detects corruption only. It is not a signature.",
            }
            self.out.mkdir(parents=True, exist_ok=True)
            evidence_path = safe_join(self.out, "evidence.json")
            evidence_path.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n")
            archive = safe_join(self.out, f"{self.notebook}-evidence.zip")
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
                for name, path in [("evidence.json", evidence_path), *sorted(self._zip_files.items())]:
                    info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
                    info.compress_type = zipfile.ZIP_DEFLATED
                    bundle.writestr(info, Path(path).read_bytes())
            if self._private:
                (safe_join(self.out, "private") / f"{self.notebook}-private.log").write_text(
                    "\n".join(self._private))
            self.evidence_path, self.archive_path = evidence_path, archive
            return body

        def summary(self) -> str:
            counts = self.data.get("counts") or {}
            lines = [f"{self.notebook}: {self.data['status']}  (scope: {self.data['scope']})",
                     f"  checks passed {counts.get('passed')}/{counts.get('checks')}, "
                     f"skipped {counts.get('skipped')}"]
            lines += [f"  FAILED: {name}" for name in self.failed_checks()]
            lines += [f"  skipped: {s['name']} ({s['reason']})" for s in self.data["skipped"]]
            lines += [f"  evidence: {self.evidence_path.name} / {self.archive_path.name}"]
            return "\n".join(lines)


    # --- artifact integrity ----------------------------------------------------------------------
    def independent_verify(manifest_file: Path, root: Path, recorded: dict | None = None) -> list[str]:
        problems = []
        manifest = json.loads(Path(manifest_file).read_text())
        listed = set()
        for item in manifest.get("artifacts", []):
            relative = item.get("path")
            if not isinstance(relative, str) or relative.startswith("/") or ".." in Path(relative).parts:
                problems.append("unsafe artifact path")
                continue
            try:
                file = safe_join(root, relative)
            except ValueError:
                problems.append("artifact path escapes the root")
                continue
            listed.add(relative)
            if not file.is_file():
                problems.append(f"missing: {relative}")
                continue
            digest = sha256_file(file)
            if digest != item.get("sha256"):
                problems.append(f"manifest hash mismatch: {relative}")
            if file.stat().st_size != item.get("bytes"):
                problems.append(f"size mismatch: {relative}")
            if recorded is not None and relative in recorded and recorded[relative] != digest:
                problems.append(f"recorded hash mismatch: {relative}")
        if recorded is not None:
            problems += [f"not in manifest: {name}" for name in recorded if name not in listed]
        return problems


    # --- atalla-ai bootstrap -------------------------------------------------------------------------
    def _version_tuple(text: str):
        match = re.match(r"(\d+)\.(\d+)\.(\d+)(?:(a|b|rc)(\d+))?", text)
        if not match:
            return (0, 0, 0, 0, 0)
        major, minor, micro, tag, number = match.groups()
        rank = {"a": 1, "b": 2, "rc": 3, None: 4}[tag]
        return (int(major), int(minor), int(micro), rank, int(number or 0))


    # Stable diagnostic codes for the SDK bootstrap (machine-readable; the text is for humans).
    SDK_CODES = ("PYTHON_UNSUPPORTED", "SDK_NOT_IMPORTABLE", "SDK_METADATA_MISSING", "SDK_SHADOWED",
                 "SDK_IMPORT_FAILED", "SDK_API_MISMATCH", "SDK_VERSION_MISMATCH", "SDK_REF_INVALID",
                 "SDK_PROVENANCE_MISMATCH", "SDK_PROVENANCE_UNKNOWN", "SDK_INSTALL_FAILED")
    SDK_REPO_ID = "github.com/atalla-ai/atalla"


    def requested_ref() -> tuple:
        """(reference, code, problem). An absent override selects the built-in pin; a bad one is never ignored."""
        if "ATALLA_SDK_REF" not in os.environ:
            return SDK_PIN, None, None
        raw = os.environ["ATALLA_SDK_REF"]
        if re.fullmatch(r"[0-9a-fA-F]{40}", raw):
            return raw.lower(), None, None
        return None, "SDK_REF_INVALID", ("ATALLA_SDK_REF must be exactly a full 40-character hexadecimal commit "
                                         "SHA (not a branch, tag, short SHA, blank value or path)")


    def _fail(code: str, problem: str, **extra) -> dict:
        return {"ok": False, "code": code, "problem": sanitize(problem), **extra}


    def _record_problems(distribution) -> tuple:
        """Compare installed ``atalla/`` files with the hashes in the wheel's RECORD (corruption/tamper check)."""
        problems, checked = [], 0
        for entry in distribution.files or []:
            parts = entry.parts
            if entry.hash is None or not parts or parts[0] != "atalla" or entry.suffix == ".pyc":
                continue
            try:
                data = Path(distribution.locate_file(entry)).read_bytes()
                digest = hashlib.new(entry.hash.mode, data).digest()
            except (OSError, ValueError):
                problems.append(f"unreadable or unhashable: {entry}")
                continue
            if base64.urlsafe_b64encode(digest).rstrip(b"=").decode() != entry.hash.value:
                problems.append(f"differs from RECORD: {entry}")
            checked += 1
        return problems, checked


    def _direct_url(distribution) -> dict:
        try:
            parsed = json.loads(distribution.read_text("direct_url.json") or "{}")
        except ValueError:
            return {"malformed": True}
        return parsed if isinstance(parsed, dict) else {"malformed": True}


    def _vcs_origin_ok(url: str) -> bool:
        text = str(url or "").lower().removeprefix("git+").removeprefix("https://").removesuffix(".git").rstrip("/")
        return text == SDK_REPO_ID


    def sdk_identity(expected: str | None = None, require_commit: bool = False) -> dict:
        """Decide whether the importable ``atalla`` is the ``atalla-ai`` distribution, WITHOUT running its code first.

        Order matters: (1) locate the package without importing it, (2) match that file against the installed
        distribution's RECORD and hashes, (3) only then import it and check the real API.
        Levels reported under ``provenance``: api_compatible, version_verified, origin_verified, record_verified,
        commit_verified. ``artifact_verified`` is always False: there is no approved build record to check against.
        ``require_commit`` (strict mode, or an explicit ATALLA_SDK_REF) also demands a matching VCS commit.
        Hashes and metadata are local evidence of consistency, not authentication.
        """
        expected = expected or SDK_PIN
        base = {"expected_commit": expected}
        if sys.version_info[:2] != (3, 13):
            return _fail("PYTHON_UNSUPPORTED", f"Python 3.13 is required, found {platform.python_version()}", **base)
        try:
            spec = importlib.machinery.PathFinder.find_spec("atalla", sys.path)
        except (ImportError, ValueError):
            spec = None
        if spec is None:
            return _fail("SDK_NOT_IMPORTABLE", "the 'atalla' package is not importable", **base)
        if not spec.origin or spec.origin in ("namespace", "built-in") or spec.has_location is False:
            return _fail("SDK_SHADOWED", "'atalla' resolves to a namespace package without __init__.py "
                                         "(not the atalla-ai distribution)", **base)
        origin = Path(spec.origin).resolve()
        loaded = sys.modules.get("atalla")
        if loaded is not None and Path(getattr(loaded, "__file__", None) or "/nonexistent").resolve() != origin:
            return _fail("SDK_SHADOWED", "a different 'atalla' module is already imported in this process", **base)
        candidates = list(importlib.metadata.distributions(name=SDK_DISTRIBUTION))
        if not candidates:
            return _fail("SDK_METADATA_MISSING", f"an 'atalla' package is importable but no '{SDK_DISTRIBUTION}' "
                                                 f"distribution metadata exists (possibly an unrelated project)", **base)
        if len({c.version for c in candidates}) > 1:
            return _fail("SDK_PROVENANCE_MISMATCH", "conflicting duplicate atalla-ai metadata "
                         f"({sorted({c.version for c in candidates})})", **base)
        owner = None
        for candidate in candidates:
            recorded = [e for e in (candidate.files or []) if e.parts == ("atalla", "__init__.py")]
            if recorded and Path(candidate.locate_file(recorded[0])).resolve() == origin:
                owner = candidate
                break
        if owner is None:
            has_record = any(c.files for c in candidates)
            if has_record and not any((e.parts == ("atalla", "__init__.py")) for c in candidates for e in (c.files or [])):
                return _fail("SDK_PROVENANCE_UNKNOWN", "metadata does not list atalla/__init__.py "
                             "(unsupported layout, for example an editable install)", **base)
            return _fail("SDK_SHADOWED", "the importable 'atalla' is not the file recorded by the installed "
                                         f"'{SDK_DISTRIBUTION}' metadata; it was not imported", **base)
        direct = _direct_url(owner)
        if direct.get("malformed") or (direct.get("dir_info") or {}).get("editable"):
            return _fail("SDK_PROVENANCE_UNKNOWN", "editable or malformed installation records are not supported",
                         **base)
        record_problems, record_checked = _record_problems(owner)
        if record_problems or record_checked == 0:
            return _fail("SDK_PROVENANCE_MISMATCH", "installed files do not match the distribution RECORD: "
                         + ("; ".join(record_problems[:3]) or "nothing could be checked"), **base)
        vcs = direct.get("vcs_info") or {}
        commit = vcs.get("commit_id") if isinstance(vcs.get("commit_id"), str) else None
        origin_ok = _vcs_origin_ok(direct.get("url")) if direct.get("url") and vcs.get("vcs") == "git" else None
        commit_ok = bool(commit) and commit.lower() == expected and origin_ok is True
        provenance = {"api_compatible": False, "version_verified": False, "origin_verified": True,
                      "record_verified": True, "commit_verified": commit_ok, "artifact_verified": False,
                      "record_files_checked": record_checked, "vcs_origin_ok": origin_ok,
                      "mode": "strict" if require_commit else "compatibility"}
        version = owner.version
        result = {**base, "distribution": SDK_DISTRIBUTION, "version": version, "commit": commit,
                  "pin": SDK_PIN, "pin_matches": (commit == SDK_PIN) if commit else None,
                  "install_kind": "pinned-vcs-install" if commit else "wheel-or-other",
                  "provenance": provenance}
        if require_commit and not commit_ok:
            known = commit is not None or origin_ok is False
            return {**result, "ok": False, "code": "SDK_PROVENANCE_MISMATCH" if known else "SDK_PROVENANCE_UNKNOWN",
                    "problem": ("installed SDK commit/origin does not match the requested immutable commit"
                                if known else "the installed SDK has no verifiable VCS commit record; "
                                              "a requested or strict pin cannot be confirmed")}
        try:
            atalla = importlib.import_module("atalla")  # safe now: this file is the verified distribution's own
            from atalla.quality.assess import assess  # noqa: PLC0415 (verifies the real API)
        except Exception as exc:  # operation boundary: report, do not hide
            return {**result, "ok": False, "code": "SDK_IMPORT_FAILED",
                    "problem": sanitize(f"import failed: {type(exc).__name__}: {exc}")}
        if Path(atalla.__file__).resolve() != origin:
            return {**result, "ok": False, "code": "SDK_SHADOWED", "problem": "imported module is not the verified file"}
        parameters = list(inspect.signature(assess).parameters) if callable(assess) else None
        provenance["api_compatible"] = parameters == ["path", "label_column", "text_column"]
        if not provenance["api_compatible"]:
            return {**result, "ok": False, "code": "SDK_API_MISMATCH", "problem": f"assess() signature is {parameters}"}
        module_version = getattr(atalla, "__version__", None)
        if module_version != version:
            return {**result, "ok": False, "code": "SDK_VERSION_MISMATCH",
                    "problem": f"module version {module_version!r} != metadata {version!r}"}
        if _version_tuple(version) < _version_tuple(SDK_MIN_VERSION):
            return {**result, "ok": False, "code": "SDK_VERSION_MISMATCH",
                    "problem": f"version {version} is older than {SDK_MIN_VERSION}"}
        provenance["version_verified"] = True
        return {**result, "ok": True, "code": None, "problem": None, "assess_parameters": parameters,
                "package_dir": origin.parent.name}


    def _blocked_message(reason: str, code: str, command: list[str] | None = None, reference: str = "") -> str:
        lines = [f"DEPENDENCY_BLOCKED [{code}]: {reason}"]
        if command:
            lines.append("Reproduce / fix with:  " + " ".join(command))
        lines.append("Or set ATALLA_ALLOW_INSTALL=1 (optionally ATALLA_SDK_REF=<40-hex commit>) to let this notebook add the "
                     "pinned SDK to this environment with `pip install --no-deps`; every package it needs that is already "
                     "installed is reused and none is changed.")
        return "\n".join(lines)


    def sdk_unmet_requirements() -> list[str]:
        """Requirements of the installed atalla-ai that this environment does not meet (empty list: all met, none to install)."""
        from packaging.requirements import Requirement
        from packaging.version import InvalidVersion, Version

        try:
            distribution = importlib.metadata.distribution(SDK_DISTRIBUTION)
        except importlib.metadata.PackageNotFoundError:
            return [SDK_DISTRIBUTION]
        unmet = []
        for text in distribution.requires or []:
            requirement = Requirement(text)
            if requirement.marker is not None and not requirement.marker.evaluate({"extra": ""}):
                continue
            try:
                have = importlib.metadata.version(requirement.name)
            except importlib.metadata.PackageNotFoundError:
                unmet.append(text)
                continue
            try:
                if requirement.specifier and not requirement.specifier.contains(Version(have), prereleases=True):
                    unmet.append(f"{text} (installed {have})")
            except InvalidVersion:
                unmet.append(f"{text} (installed {have}, not comparable)")
        return unmet


    def install_pinned_sdk(target_root: Path, reference: str) -> dict:
        """Opt-in only. ``reference`` is an already validated full commit SHA.

        Ordinary, in place, no ``--target`` folder and no ``PYTHONPATH`` edit: ``pip install --no-deps`` of the pinned commit into the
        interpreter this notebook runs in (molab's environment). Because ``--no-deps`` installs nothing else, every preinstalled
        dependency is reused exactly as it is; afterwards the SDK's declared requirements are checked against what is installed and
        any that are not met are reported instead of being forced (the SDK then does not pass verification)."""
        if not re.fullmatch(r"[0-9a-f]{40}", reference or ""):
            return {"ok": False, "code": "SDK_REF_INVALID", "reason": "internal: a validated 40-hex commit is required",
                    "command": [], "exit_code": None, "stderr": ""}
        spec = f"{SDK_DISTRIBUTION} @ git+{SDK_REPOSITORY_URL}@{reference}"
        command = [sys.executable, "-m", "pip", "install", "--no-deps", "--no-input", "--disable-pip-version-check", spec]
        done = run_command(command, timeout=900)
        shown = ["python", "-m", "pip", "install", "--no-deps", "--no-input", spec]
        result = {"ok": False, "command": shown, "exit_code": done["code"], "code": None, "reason": None,
                  "stderr": sanitize(done["stderr"][-600:]), "mode": "in-place, --no-deps, no target folder"}
        if done["code"] != 0:
            return {**result, "code": "SDK_INSTALL_FAILED", "reason": "pip could not install the requested SDK commit"}
        importlib.invalidate_caches()
        for name in [m for m in sys.modules if m == "atalla" or m.startswith("atalla.")]:
            del sys.modules[name]
        unmet = sdk_unmet_requirements()
        if unmet:
            return {**result, "code": "SDK_REQUIREMENTS_UNMET", "unmet": unmet,
                    "reason": "the SDK was installed without dependencies and its requirements are not all met by this environment: "
                              + "; ".join(unmet[:4])}
        return {**result, "ok": True, "unmet": []}


    def require_sdk(ev: Evidence, output_root: Path):
        """Return the verified ``atalla`` module, or write DEPENDENCY_BLOCKED evidence and stop (exit code 2)."""
        reference, code, problem = requested_ref()  # validated FIRST: no import, no install on a bad request
        explicit = "ATALLA_SDK_REF" in os.environ
        strict = os.environ.get("ATALLA_STRICT_PROVENANCE") == "1" or explicit
        install = None
        if code:
            identity = {"ok": False, "code": code, "problem": problem, "expected_commit": None}
        else:
            identity = sdk_identity(reference, require_commit=strict)
            if not identity["ok"] and os.environ.get("ATALLA_ALLOW_INSTALL") == "1":
                install = install_pinned_sdk(output_root, reference)
                if install["ok"]:  # the installed result must itself pass strict, commit-verified identity
                    identity = sdk_identity(reference, require_commit=True)
                else:
                    identity = {"ok": False, "code": install["code"], "problem": install["reason"],
                                "expected_commit": reference}
        keep = {k: v for k, v in identity.items() if k != "ok"}
        ev.set_sdk(keep | {"verified": identity["ok"],
                           "release_verified": bool(identity["ok"] and identity.get("provenance", {}).get("commit_verified"))})
        if identity["ok"]:
            return importlib.import_module("atalla")
        pinned = reference or SDK_PIN
        command = (install or {}).get("command") or [
            "python3.13", "-m", "pip", "install", "--no-deps",
            f"{SDK_DISTRIBUTION} @ git+{SDK_REPOSITORY_URL}@{pinned}"]
        ev.data["errors"].append({"where": "sdk-bootstrap", "type": "DependencyBlocked", "code": identity["code"],
                                  "message": sanitize(identity["problem"] or "unknown"),
                                  "install_exit_code": (install or {}).get("exit_code"),
                                  "install_stderr": (install or {}).get("stderr", ""), "command": command})
        ev.check("atalla-ai SDK is importable and verified", False, problem=identity["problem"], code=identity["code"])
        ev.finalize(status="DEPENDENCY_BLOCKED")
        ev.write()
        print(ev.summary())
        print(_blocked_message(identity["problem"] or "unknown", identity["code"],
                               None if code else command, pinned))
        raise NotebookExit(2)


    REQUESTED_ENGINE = os.environ.get("ATALLA_ENGINE", "cpu").lower()
    if REQUESTED_ENGINE not in {"cpu", "gpu"}:
        raise NotebookExit("ATALLA_ENGINE must be 'cpu' or 'gpu'")
    if REQUESTED_ENGINE == "cpu":
        os.environ.setdefault("ATALLA_CPU_ONLY", "1")
    OUTPUT_ROOT = resolve_output_root()
    OUT, WORK = prepare_output(NOTEBOOK, OUTPUT_ROOT)
    ev = Evidence(NOTEBOOK, f"end-to-end SDK pipeline; requested engine={REQUESTED_ENGINE}", OUT)
    ev.set_backend(REQUESTED_ENGINE, "cpu", gpu=False)
    atalla = require_sdk(ev, OUTPUT_ROOT)

    import csv
    import random

    import polars as pl

    from atalla import Dataset, Pipeline
    from atalla.artifacts.manifest import verify_manifest
    from atalla.exceptions import EngineUnavailableError, ExecutionError

    # ## Synthetic input (deterministic)

    rng = random.Random(20261213)
    syllables = ["ka", "lo", "mi", "ra", "te", "vu", "no", "si", "pe", "da", "fu", "ge"]
    vocabulary = sorted({a + b + c for a in syllables for b in syllables for c in syllables[:6]})
    rng.shuffle(vocabulary)
    rows = []
    for n in range(1, 301):
        rows.append({"ticket_id": n, "category": rng.choice(["billing", "technical", "account"]),
                     "customer_message": " ".join(rng.sample(vocabulary, 12)), "priority": rng.randint(1, 5)})
    order = list(range(300))
    rng.shuffle(order)
    for i in order[:12]:
        rows[i]["customer_message"] += f" write to user{i}@example.org"
    for i in order[12:20]:
        rows[i]["customer_message"] = "   "
    for i in order[20:23]:
        rows[i]["customer_message"] = None
    for i in order[23:27]:
        rows[i]["customer_message"] = "  " + rows[i]["customer_message"].replace(" ", "   ") + "  "
    copies = [dict(rows[i]) for i in order[30:50]]
    rows += copies  # exact duplicates of clean rows

    SOURCE = WORK / "tickets.csv"
    with open(SOURCE, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    ev.input("tickets.csv", SOURCE, rows=len(rows))


    def tidy(value):
        return None if value is None else re.sub(r"[ \t\r\f\v]+", " ", value).strip()


    unique, seen = [], set()
    for r in rows:
        row_key = tuple(r.items())
        if row_key not in seen:
            seen.add(row_key)
            unique.append(r)
    expected_exported = [r["ticket_id"] for r in unique if (tidy(r["customer_message"]) or "") != ""]
    expected_duplicates = len(rows) - len(unique)
    expected_invalid = len(unique) - len(expected_exported)
    print(f"{len(rows)} input rows; expect {len(expected_exported)} exported, {expected_duplicates} duplicates, "
          f"{expected_invalid} invalid")


    # ## The pipeline (CPU)


    def build_pipeline(workspace: Path, engine="cpu", fallback=False, pid="nb13-e2e"):
        return (Pipeline(engine=engine, allow_cpu_fallback=fallback, pipeline_id=pid)
                .load(Dataset.from_csv(workspace / "tickets.csv")).profile()
                .remove_duplicates().normalize_text(["customer_message"])
                .detect_pii(["customer_message"]).redact_pii(["customer_message"], mode="mask")
                .validate([{"column": "customer_message", "rule": "not_blank"}], on_fail="reject")
                .export("clean.parquet").export("clean.jsonl"))


    def run_in(label, engine="cpu", fallback=False):
        workspace = WORK / label
        workspace.mkdir()
        shutil.copy(SOURCE, workspace / "tickets.csv")
        return workspace, build_pipeline(workspace, engine, fallback, f"nb13-{label}").execute(workspace)


    cpu_run = ev.guarded("cpu pipeline", run_in, "cpu")
    SPEC_HASH = None
    if cpu_run:
        workspace, run_result = cpu_run
        spec_json = json.loads((workspace / run_result["manifest"]).read_text())["pipeline"]
        SPEC_HASH = sha256_bytes(canonical_json(spec_json))
        ev.check("pipeline spec is versioned", spec_json["schema_version"] == "1.0" and spec_json["pipeline_id"] == "nb13-cpu")
        frame = pl.read_parquet(workspace / "clean.parquet")
        lines = (workspace / "clean.jsonl").read_text(encoding="utf-8").splitlines()
        ev.check("exported ticket ids equal the independent reference, in order",
                 frame["ticket_id"].to_list() == expected_exported, got=frame.height, expected=len(expected_exported))
        ev.check("Parquet and JSONL hold the same rows", [json.loads(x) for x in lines] == frame.to_dicts())
        ev.check("row accounting: input = exported + duplicates + invalid",
                 len(rows) == frame.height + expected_duplicates + expected_invalid)
        ev.check("report counts match the reference",
                 run_result["original_rows"] == len(rows) and run_result["duplicates_removed"] == expected_duplicates
                 and run_result["rejected_by_reason"].get("exact_duplicate") == expected_duplicates)
        ev.check("e-mail addresses are masked in both outputs",
                 not re.search(r"[\w.+-]+@example\.org", " ".join(frame["customer_message"]) + " ".join(lines)))
        ev.check("whitespace is normalized", all(m == tidy(m) for m in frame["customer_message"]))
        ev.check("every step ran on the CPU backend, as requested",
                 {m["backend"] for m in run_result["history"]} <= {"polars-cpu"}, backends=run_result["backends"])
        ev.check("profile step reported the same duplicate count", list(run_result["profiles"].values())[0]["duplicate_rows"] == expected_duplicates)

    # ## Manifest integrity: independent hashes, recorded hashes, tamper detection


    RECORDED = {}
    if cpu_run:
        workspace, run_result = cpu_run
        manifest_file = workspace / run_result["manifest"]
        RECORDED = {a["path"]: sha256_file(workspace / a["path"]) for a in run_result["artifacts"]}  # taken outside the manifest
        ev.check("independent hashes match the manifest and the separately recorded hashes",
                 independent_verify(manifest_file, workspace, RECORDED) == [])
        ev.check("SDK verify_manifest agrees", verify_manifest(manifest_file, workspace) == [])

        tamper = WORK / "tamper"
        shutil.copytree(workspace, tamper)
        victim = tamper / "clean.parquet"
        victim.write_bytes(victim.read_bytes() + b"\x00")
        t_manifest = tamper / run_result["manifest"]
        ev.check("tamper 1 (file changed): independent verifier detects it",
                 any("mismatch" in p for p in independent_verify(t_manifest, tamper, RECORDED)))
        ev.check("tamper 1 (file changed): SDK verify_manifest detects it", verify_manifest(t_manifest, tamper) != [])
        forged = json.loads(t_manifest.read_text())
        for item in forged["artifacts"]:
            if item["path"] == "clean.parquet":
                item["sha256"], item["bytes"] = sha256_file(victim), victim.stat().st_size
        t_manifest.write_text(json.dumps(forged))
        ev.check("tamper 2 (file AND manifest rewritten): the manifest alone no longer objects",
                 independent_verify(t_manifest, tamper) == [])
        ev.check("tamper 2: the separately recorded hashes still catch it",
                 any("recorded hash mismatch" in p for p in independent_verify(t_manifest, tamper, RECORDED)))
        forged["artifacts"].append({"path": "../outside.txt", "sha256": "0" * 64, "bytes": 0})
        t_manifest.write_text(json.dumps(forged))
        ev.check("tamper 3 (path traversal entry): rejected by the independent verifier",
                 "unsafe artifact path" in independent_verify(t_manifest, tamper))
        ev.data["extra"]["sdk_verify_manifest_rejects_traversal_entry"] = any(
            "outside" in p or "unsafe" in p for p in verify_manifest(t_manifest, tamper))

    # ## Backend selection: deliberate CPU fallback vs hard failure (no GPU needed)


    def with_env(**changes):
        saved = {k: os.environ.get(k) for k in changes}
        for env_key, value in changes.items():
            if value is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = value
        return saved


    def restore_env(saved):
        for env_key, value in saved.items():
            if value is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = value


    saved = with_env(ATALLA_CPU_ONLY="1")
    try:
        try:
            run_in("hardfail", engine="gpu", fallback=False)
            hard_failed = False
        except (EngineUnavailableError, ExecutionError) as error:  # the executor wraps engine errors
            hard_failed = "allow_cpu_fallback" in str(error) and "EngineUnavailableError" in f"{type(error).__name__}{error}"
            hard_failure_text = str(error)
        ev.check("engine=gpu without fallback fails loudly when no GPU is permitted", hard_failed)
        ev.note("Finding: with engine=gpu and no fallback even the 'load' step is refused (it has no GPU "
                "implementation), so a real pipeline needs allow_cpu_fallback=true or engine=auto.")
        fallback_run = ev.guarded("deliberate fallback", run_in, "fallback", "gpu", True)
    finally:
        restore_env(saved)
    if fallback_run:
        history = {m["op"]: m for m in fallback_run[1]["history"]}
        ev.check("allow_cpu_fallback=true completes on the CPU and records why",
                 history["dedupe_exact"]["backend"] == "polars-cpu" and bool(history["dedupe_exact"]["fallback_reason"]),
                 reason=history["dedupe_exact"]["fallback_reason"])
        ev.check("the fallback is also surfaced as a warning in the report", bool(fallback_run[1]["warnings"]))
        ev.check("fallback output equals the CPU output",
                 pl.read_parquet(fallback_run[0] / "clean.parquet").equals(pl.read_parquet(cpu_run[0] / "clean.parquet")) if cpu_run else False)

    # ## Optional GPU phase (explicit `ATALLA_ENGINE=gpu`, molab only)

    STATUS = "CPU_ONLY"
    if REQUESTED_ENGINE == "gpu":
        gpu_hidden = os.environ.get("CUDA_VISIBLE_DEVICES") in {"", "-1"}
        ev.data["environment"]["gpu"] = ({"available": False, "reason": "CUDA_VISIBLE_DEVICES hides all GPUs; not probed"}
                                         if gpu_hidden else gpu_info())
        saved = with_env(ATALLA_CPU_ONLY=None, ATALLA_RAPIDS_PYTHON=rapids_python)  # the first cell's RAPIDS interpreter (None -> unset); an explicit CUDA_VISIBLE_DEVICES="" is still honored by the SDK
        try:
            gpu_run = ev.guarded("gpu pipeline", run_in, "gpu", "gpu", True)
        finally:
            restore_env(saved)
        if gpu_run and cpu_run:
            history = {m["op"]: m for m in gpu_run[1]["history"]}
            GPU_CAPABLE = {"dedupe_exact"}  # the SDK worker's CuPy-only path; filter/profile/aggregate need cuDF, which molab's environment cannot take
            step_records = []
            for step_op, step in history.items():
                requested = ("rapids-worker-gpu" if step_op in GPU_CAPABLE
                             else "polars-cpu (needs cuDF, not installable in this environment)" if step_op in {"filter", "profile", "aggregate"}
                             else "polars-cpu (no GPU implementation)")
                step_records.append({"op": step_op, "requested_backend": requested, "actual_backend": step["backend"],
                                     "worker_backend": (step.get("rapids") or {}).get("backend"),
                                     "same_interpreter": (step.get("rapids") or {}).get("same_interpreter"),
                                     "fallback_reason": step.get("fallback_reason"),
                                     "gpu_verified_fields": (step.get("rapids") or {}).get("gpu_verified_fields"),
                                     "cpu_only_fields": (step.get("rapids") or {}).get("cpu_only_fields"),
                                     "synchronized": (step.get("rapids") or {}).get("synchronized")})
            ev.data["extra"]["gpu_phase_steps"] = step_records
            ev.data["extra"]["gpu_phase_backends"] = {r["op"]: r["actual_backend"] for r in step_records}
            ev.data["extra"]["rapids_bootstrap"] = {"status": rapids_state["status"], "profile": RAPIDS_PROFILE, "tiers": rapids_state.get("tiers"),
                                                    "failure_code": rapids_state.get("failure_code"), "lock": rapids_state.get("lock"),
                                                    "plan": rapids_state.get("plan")}
            gpu_steps = [r for r in step_records if r["actual_backend"] == "rapids-worker-gpu"]
            wrongly_cpu = [r["op"] for r in step_records if r["requested_backend"] == "rapids-worker-gpu" and r["actual_backend"] != "rapids-worker-gpu"]
            same = pl.read_parquet(gpu_run[0] / "clean.parquet").equals(pl.read_parquet(cpu_run[0] / "clean.parquet"))
            if gpu_steps:
                ev.check("mixed pipeline: final Parquet equals the CPU run", same)
                ev.check("mixed pipeline: every GPU step carries synchronized worker evidence", all(r["synchronized"] for r in gpu_steps))
                ev.check("mixed pipeline: CPU-only steps are reported as CPU, never as GPU",
                         all(r["actual_backend"] == "polars-cpu" for r in step_records if r["requested_backend"].startswith("polars-cpu")))
                ev.check("mixed pipeline: every GPU-capable step ran on the GPU (a fallback is a failure here)", not wrongly_cpu, fell_back=wrongly_cpu)
                ev.check("mixed pipeline: the GPU dedupe step names the CuPy backend (cupy-gpu), not cuDF",
                         all(r["worker_backend"] == "cupy-gpu" for r in gpu_steps if r["op"] == "dedupe_exact"))
                ev.check("mixed pipeline: the worker ran in this notebook's own environment (no separate interpreter)",
                         all(r["same_interpreter"] is True for r in gpu_steps))
                ev.check("mixed pipeline: CPU steps that need cuDF say so",
                         all("cudf" in (r["fallback_reason"] or "").lower() for r in step_records if r["op"] in {"filter", "profile", "aggregate"}
                             and r["actual_backend"] == "polars-cpu" and r["op"] in history))
                ev.set_backend("gpu", "rapids-worker-gpu (" + ", ".join(r["op"] for r in gpu_steps) + "); other steps polars-cpu", gpu=True)
                STATUS = "GPU_VALIDATED"
            else:
                ev.set_backend("gpu", "polars-cpu", gpu=False)
                ev.note("GPU was requested but the SDK ran every step on the CPU: " + str(history["dedupe_exact"].get("fallback_reason")))
                STATUS = "GPU_UNAVAILABLE"
        else:
            STATUS = "GPU_UNAVAILABLE"
    else:
        ev.skip("gpu phase", "ATALLA_ENGINE is not 'gpu'; this run validates the CPU path only")

    # ## Hand-off for notebook 14 and evidence

    if cpu_run:
        workspace, run_result = cpu_run
        export_dir = safe_join(OUT, "export")
        if export_dir.exists():
            shutil.rmtree(export_dir)
        shutil.copytree(workspace, export_dir / "workspace")
        handoff = {
            "schema": "atalla.handoff/1", "notebook": NOTEBOOK, "created_utc": utc_now(),
            "manifest": run_result["manifest"], "manifest_sha256": sha256_file(export_dir / "workspace" / run_result["manifest"]),
            "pipeline_spec_sha256": SPEC_HASH, "sdk": {"version": ev.data["sdk"].get("version"), "commit": ev.data["sdk"].get("commit")},
            "artifacts": [{"path": a["path"], "kind": a["kind"], "rows": a["rows"], "bytes": a["bytes"],
                           "sha256": RECORDED[a["path"]]} for a in run_result["artifacts"]],
        }
        (export_dir / "handoff.json").write_text(json.dumps(handoff, indent=2, sort_keys=True) + "\n")
        ev.check("exported workspace verifies against the recorded hashes",
                 independent_verify(export_dir / "workspace" / run_result["manifest"], export_dir / "workspace", RECORDED) == [])
        ev.artifact(export_dir / "handoff.json", "handoff")
        ev.artifact(export_dir / "workspace" / run_result["manifest"], "manifest")
        ev.artifact(export_dir / "workspace" / "runs" / run_result["run_id"] / "report.json", "report", ship=False)  # profile top_values hold dataset text
        ev.artifact(export_dir / "workspace" / "clean.jsonl", "dataset-jsonl", rows=len(expected_exported), ship=False)
        ev.data["extra"].update({"exported_rows": len(expected_exported), "manifest_sha256": handoff["manifest_sha256"]})
    ev.limit("CPU run: synthetic data, pattern-based PII masking (not anonymization), no performance claim.")
    ev.limit("In molab's environment the SDK worker has the CuPy-only dedupe_exact; filter, profile and aggregate need cuDF, which cannot be added without breaking declared pins, so they run on the CPU and are reported as such.")
    ev.finalize(STATUS if not ev.failed_checks() else "FAILED")
    ev.write()
    print(ev.summary())
    return (NOTEBOOK, OUT, ev)


@app.cell
def _(NOTEBOOK, OUT, ev, mo):
    _zip = OUT / f"{NOTEBOOK}-evidence.zip"
    _data = ev.data
    _headline = (
        f"**{NOTEBOOK}: {_data['status']}** | checks {_data['counts']['passed']}/{_data['counts']['checks']}"
        f" | skipped {_data['counts']['skipped']} | GPU used: {_data['gpu']}"
    )
    _limits = "\n".join(f"- {_text}" for _text in _data["limits"]) or "- none recorded"
    _failed = ", ".join(ev.failed_checks()) or "none"
    _parts = []

    mo.vstack([
        mo.callout(mo.md(_headline + f"\n\nScope: {_data['scope']}\n\nFailed checks: {_failed}\n\nLimits:\n{_limits}"),
                   kind="success" if _data["status"] != "FAILED" else "danger"),
        *_parts,
        mo.download(data=_zip.read_bytes(), filename=_zip.name, mimetype="application/zip",
                    label="Download evidence ZIP (lost when the session ends)"),
    ])


@app.cell
def _(ev):
    if ev.data["status"] == "FAILED":
        raise RuntimeError("notebook status FAILED; see the evidence cell above: " + ", ".join(ev.failed_checks()))


if __name__ == "__main__":
    app.run()
