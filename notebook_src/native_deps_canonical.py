# ---- Atalla native dependency step (notebooks 10-13, 16, 18): runs right AFTER the SDK is release-verified; uses the SDK's own engine ----
# No second policy engine: a FRESH canonical plan (atalla.compatibility.resolver.plan_profile: pip dry run against this exact environment, full
# requirement graph, extras, markers, wheel tags, hashes, protected baseline) and, only when that plan is ACCEPT and you opted in, the SDK's guarded
# installer (atalla.compatibility.executor.install: freshness + artifact re-verification, pip --no-deps --require-hashes --only-binary, post-install
# check). Nothing here creates an environment, uses a --target folder, edits library paths or forces a package. A BLOCKED plan installs nothing.
# One exception: ATALLA_RAPIDS_OVERLAY names a RAPIDS folder YOU already installed beside the platform (pip/uv --target --require-hashes). Then
# nothing is resolved or installed; the SDK validates the folder, its worker imports from it, and each tier is still probed in a fresh process.
# Without ATALLA_ENABLE_GPU=1 nothing runs; without ATALLA_ALLOW_GPU_INSTALL=1 an ACCEPT plan is only reported (run notebook 23/24 to validate first).
RAPIDS_PROFILE = "molab-native-py313"
DEPS_TIERS = @@DEPS_TIERS@@  # the tiers this notebook needs, in order
DEPS_PROFILE = "molab-native-cuvs" if "cuvs" in DEPS_TIERS else "molab-native-cupy"
DEPS_PROBES = {
    "cupy": "import cupy as c; assert int(c.arange(10).sum()) == 45; c.cuda.runtime.deviceSynchronize()",
    "cuvs": ("import cupy as c; from cuvs.neighbors import brute_force as b; x=c.asarray([[0.,0.],[0.,1.],[9.,9.],[9.,8.]],dtype=c.float32); "
             "i=b.build(x,metric='sqeuclidean'); d,n=b.search(i,x,1); c.cuda.runtime.deviceSynchronize(); "
             "assert c.asarray(n).ravel().tolist()==[0,1,2,3]"),
}
rapids_state = {"profile": RAPIDS_PROFILE, "engine": "atalla.compatibility (canonical)", "canonical_profile": DEPS_PROFILE, "status": "NOT_REQUESTED", "reason": None,
                "failure_code": None, "tiers": list(DEPS_TIERS), "python": None, "dir": None, "reused": False, "gpu": None, "steps": [], "probes": {},
                "versions": {}, "lock": None, "rounds": [], "plan": None, "baseline_pip_check": None, "after_pip_check": None, "same_environment": True,
                "started_utc": utc_now(), "ended_utc": None}
rapids_python = None


def deps_block(status, reason, code=None):
    rapids_state.update(status=status, reason=sanitize(str(reason))[:600], failure_code=code)
    return status


deps_requested = os.environ.get("ATALLA_ENABLE_GPU") == "1" or os.environ.get("ATALLA_ENGINE", "").lower() == "gpu"
deps_cpu_only = os.environ.get("ATALLA_CPU_ONLY") == "1" or os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1")
if not deps_requested:
    deps_block("NOT_REQUESTED", "GPU not requested: set ATALLA_ENABLE_GPU=1 once before opening the notebook to opt in")
elif deps_cpu_only:
    deps_block("CPU_ONLY_MODE", "ATALLA_CPU_ONLY=1 or CUDA_VISIBLE_DEVICES is empty; nothing is installed and no GPU process is started")
elif sys.version_info[:2] != (3, 13):
    deps_block("INCOMPATIBLE", "Python 3.13 required")
elif os.environ.get("ATALLA_RAPIDS_OVERLAY"):
    from atalla.engines import rapids as deps_rapids

    deps_check = getattr(deps_rapids, "checked_overlay", None)   # SDK 0.1.0a13 and later
    if deps_check is None:
        deps_block("INCOMPATIBLE", "this SDK cannot use ATALLA_RAPIDS_OVERLAY (needs 0.1.0a13 or later); unset it to use the canonical plan")
    else:
        try:
            deps_overlay = str(deps_check(os.environ["ATALLA_RAPIDS_OVERLAY"]))
        except Exception as deps_error:
            deps_block("INCOMPATIBLE", deps_error)
        else:
            rapids_state.update(status="RUNNING", canonical_profile="user-overlay", same_environment=False,
                                plan={"added": [], "changed": [], "rounds": 0, "status": "NOT_PLANNED_USER_OVERLAY", "plan_id": None})
            try:   # the SDK's own worker imports from the folder and runs a synchronized operation per tier
                deps_probe = deps_rapids.RapidsWorker(python=sys.executable, overlay=deps_overlay, timeout=600).probe(tuple(DEPS_TIERS), detect=())
                rapids_state["probes"] = {t: {"ok": bool((deps_probe.get("result") or {}).get("available", {}).get(t)), "stderr": ""} for t in DEPS_TIERS}
            except Exception as deps_error:
                rapids_state["probes"] = {t: {"ok": False, "stderr": sanitize(str(deps_error)[-600:])} for t in DEPS_TIERS}
            deps_failed = [t for t, r in rapids_state["probes"].items() if not r["ok"]]
            for deps_tier in DEPS_TIERS:
                print(deps_tier, "FAIL" if deps_tier in deps_failed else "PASS", flush=True)
            if deps_failed:
                deps_block("GPU_VALIDATION_FAILED", f"probes failed from the overlay: {deps_failed}", "ABI_CONFLICT")
            else:
                rapids_python = "current"
                rapids_state.update(status="PASS", reason=None, python="current")
else:
    from atalla.compatibility import executor as deps_executor
    from atalla.compatibility import inventory as deps_inventory
    from atalla.compatibility import resolver as deps_resolver

    deps_smi = run_command(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap", "--format=csv,noheader"], timeout=20)
    if deps_smi["code"] != 0 or not str(deps_smi["stdout"]).strip():
        deps_block("GPU_UNAVAILABLE", deps_smi["stderr"] or "nvidia-smi unavailable", "DEVICE_UNAVAILABLE")
    else:
        deps_name, deps_driver, deps_cap = [part.strip() for part in deps_smi["stdout"].splitlines()[0].split(",")]
        rapids_state["status"] = "RUNNING"
        rapids_state["gpu"] = {"name": deps_name, "driver": deps_driver, "compute_capability": deps_cap, "profile_tested_on_this_capability": False}
        deps_before = deps_inventory.collect_live(with_gpu=False, with_pip_check=True)
        rapids_state["baseline_pip_check"] = deps_before.get("pip_check")
        deps_plan_result = deps_resolver.plan_profile(deps_before, DEPS_PROFILE, nvidia_index=False)
        deps_additions = [f"{a['name']}=={a['version']}" for a in (deps_plan_result.get("verdict") or {}).get("additions", [])]
        rapids_state["plan"] = {"added": deps_additions, "changed": [], "rounds": 1, "status": deps_plan_result["status"],
                                "plan_id": (deps_plan_result.get("plan_record") or {}).get("plan_id")}
        rapids_state["reused"] = deps_plan_result["status"] == "ACCEPT" and not deps_additions
        if deps_plan_result["status"] != "ACCEPT":
            deps_block("DEPENDENCY_BLOCKED", "no installation was made: the fresh canonical plan is " + deps_plan_result["status"] + " ("
                       + "; ".join(str(x) for x in (deps_plan_result.get("explanation") or [])[:3]) + ")", "RESOLVER_FAILURE")
        elif deps_additions and not (os.environ.get("ATALLA_ALLOW_GPU_INSTALL") == "1"):
            deps_block("DEPENDENCY_BLOCKED", "the fresh plan is ACCEPT (" + ", ".join(deps_additions) + ") but nothing was installed: set ATALLA_ALLOW_GPU_INSTALL=1, "
                       "or run notebook 23/24 first, which validates the profile and installs it with the same guarded installer", "INSTALL_NOT_ALLOWED")
        elif deps_additions:
            deps_outcome = deps_executor.install(deps_plan_result["plan_record"], deps_plan_result["report"], deps_plan_result["requirements"], confirm=True)
            importlib.invalidate_caches()
            rapids_state["lock"] = {"plan_id": rapids_state["plan"]["plan_id"], "install_status": deps_outcome["status"], "scope": "resolved in this session only"}
            rapids_state["after_pip_check"] = (deps_outcome.get("post") or {})
            if deps_outcome["status"] != "INSTALLED":
                deps_block("INSTALL_FAILED", "the guarded installer reported " + deps_outcome["status"] + ": " + "; ".join(deps_outcome.get("problems", [])[:3] or [str(deps_outcome.get("advice", ""))]),
                           "ABI_CONFLICT" if deps_outcome["status"] == "DIRTY" else "RESOLVER_FAILURE")
        if rapids_state["status"] == "RUNNING":  # nothing blocked it: probe each tier in a fresh process (also revalidates a reuse)
            for deps_tier in DEPS_TIERS:
                deps_out = run_command([sys.executable, "-c", DEPS_PROBES[deps_tier]], timeout=600)
                rapids_state["probes"][deps_tier] = {"ok": deps_out["code"] == 0, "stderr": sanitize(str(deps_out["stderr"])[-600:])}
                print(deps_tier, "PASS" if deps_out["code"] == 0 else "FAIL", flush=True)
            deps_after = deps_inventory.collect_live(with_gpu=False)
            deps_names = {d["name"].lower().replace("_", "-"): d["version"] for d in deps_after["distributions"]}
            for deps_dist in ("cupy-cuda13x", "cuvs-cu13", "numpy", "polars", "pyarrow", "pandas", "numba", "torch", "nvidia-nvjitlink", "cuda-toolkit"):
                rapids_state["versions"][deps_dist] = deps_names.get(deps_dist)
            deps_failed = [t for t, r in rapids_state["probes"].items() if not r["ok"]]
            if deps_failed:
                deps_block("GPU_VALIDATION_FAILED", f"probes failed: {deps_failed}", "ABI_CONFLICT")
            else:
                rapids_python = "current"
                rapids_state.update(status="PASS", reason=None, python="current")
rapids_state["ended_utc"] = utc_now()
rapids_report = None
if rapids_state["status"] not in ("NOT_REQUESTED", "CPU_ONLY_MODE"):
    deps_dir = Path(tempfile.mkdtemp(prefix="atalla-deps-report-"))  # a report file only; NOT an environment
    rapids_state["dir"] = str(deps_dir)
    rapids_report = deps_dir / "rapids-bootstrap.json"
    rapids_report.write_text(json.dumps({"schema": "atalla.rapids-bootstrap/3", **rapids_state}, indent=2, default=str))
print("RAPIDS status:", rapids_state["status"], "| profile:", DEPS_PROFILE, "| tiers:", list(DEPS_TIERS), "| engine: atalla.compatibility")
if rapids_state["reason"]:
    print("reason:", rapids_state["reason"])
