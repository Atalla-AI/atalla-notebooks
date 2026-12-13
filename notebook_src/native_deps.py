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
DEPS_TIERS = @@DEPS_TIERS@@  # the tiers this notebook needs, in order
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
