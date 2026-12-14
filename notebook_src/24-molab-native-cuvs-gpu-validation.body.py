# %% [markdown]
# # 24 - molab native cuVS GPU validation
#
# Run in a **fresh, separate** GPU session after reviewing notebook 23. It plans the combined `molab-native-cuvs` profile (CuPy + cuVS 26.6 with
# its RAFT/RMM libraries) freshly against this environment, installs only the missing additions through the SDK's guarded installer if the plan
# is `ACCEPT` and you opt in, then runs Atalla's released cuVS top-k search on the GPU against an exact float64 NumPy reference.
# No cuDF, cuML, cuGraph or Dask is installed; nothing preinstalled changes; nothing is forced.
#
# **Flags:** `ENABLE_GPU = True` (or `ATALLA_ENABLE_GPU=1`), `ALLOW_SDK_INSTALL = True` (only if the SDK is missing), `ALLOW_GPU_INSTALL = True`
# (or `ATALLA_ALLOW_GPU_INSTALL=1`, only after the plan is ACCEPT).
#
# `GPU_VALIDATED` requires Atalla's own `cuvs-gpu` worker evidence plus tie-aware agreement with the CPU reference. An RMM/cuVS import smoke
# is recorded separately and never sets the GPU result.

# %%
NOTEBOOK = "24-molab-native-cuvs-gpu-validation"

# @@PRELUDE@@

# %%
ENABLE_GPU = False          # visible opt-in: run the GPU stages
ALLOW_SDK_INSTALL = False   # visible opt-in: add ONLY the verified atalla-ai release wheel (--no-deps)
ALLOW_GPU_INSTALL = False   # visible opt-in: install the freshly planned CuPy/cuVS wheels through the SDK's guarded installer
OUTPUT_ROOT = resolve_output_root()
OUT, WORK = prepare_output(NOTEBOOK, OUTPUT_ROOT)
ev = Evidence(NOTEBOOK, "Native cuVS GPU validation of the released Atalla SDK (fresh canonical plan, guarded install, exact-reference top-k)", OUT)
ev.set_backend("cuvs-gpu", "cpu", gpu=False)
cv_stamp = utc_now().replace(":", "").replace("-", "")
cv_gpu, cv_reason = gv_gpu_requested(ev, gv_flag(ENABLE_GPU, "ATALLA_ENABLE_GPU"))
if not cv_gpu:
    os.environ.setdefault("ATALLA_CPU_ONLY", "1")
atalla = require_sdk(ev, OUTPUT_ROOT, ALLOW_SDK_INSTALL)

from atalla.compatibility import inventory as cv_inventory
from atalla.compatibility import schema as cv_schema

# %% [markdown]
# ## 1. Read-only inventory and independent PyTorch smoke

# %%
cv_before = cv_inventory.collect_live(with_gpu=True, with_pip_check=True)
ev.check("the live snapshot is valid", cv_schema.validate_snapshot(cv_before) == [])
ev.check("pip check baseline recorded", cv_before["pip_check"] is not None, exit=(cv_before["pip_check"] or {}).get("exit"))
cv_snapshot_file = OUT / f"environment-snapshot-before-{cv_stamp}.json"
cv_snapshot_file.write_text(json.dumps(cv_before, indent=1, sort_keys=True) + "\n")
ev.artifact(cv_snapshot_file, "environment-snapshot", rows=len(cv_before["distributions"]))
cv_class = {"inventory": "PASS", "sdk_bootstrap": "PASS" if ev.data["sdk"] and ev.data["sdk"].get("verified") else "FAILED"}
cv_torch_before = gv_child_json(GV_SMOKE_TORCH) if cv_gpu else {"status": "NOT_RUN", "reason": cv_reason}
ev.data["extra"]["independent_smoke_before"] = {"torch": cv_torch_before}
if cv_gpu:
    ev.check("independent PyTorch GPU smoke before the install", cv_torch_before.get("status") == "PASS", status=cv_torch_before.get("status"))
else:
    ev.skip("independent PyTorch GPU smoke", cv_reason)

# %% [markdown]
# ## 2. Fresh canonical plan for the combined native-cuvs profile, guarded install

# %%
cv_historical = {"cupy-cuda13x": "5b79a606f6639d9bed74ef7072f36756a95a804c86d7adb367b39307ac771600",
                 "cuvs-cu13": "365185a7199c8f29696d05760cd21fa14b7668541f8b34cfa418e154e81f0077",
                 "libcuvs-cu13": "32f4b705a8f261c310af0e7624d32e68190b071b148021c20bae793ba1ddec22",
                 "libraft-cu13": "945d3e40adb3d47f5dade5fe7819d1331b6ed9e22799cbcb215281946f94b858",
                 "librmm-cu13": "58dd98261f74ed0df523a93c063d182b8f1a8ee6b8afb46566e08f8829f28e13",
                 "pylibraft-cu13": "e48c84a328d27dda84c4ecde8e0d5a49e3a908019fc8da0c74fa1f9a7c24e46b",
                 "rapids-logger": "7fe67ef4049c5d8ba6154746325dcf7cc0f327f0efa8f2611fc8f64e67510f60",
                 "rmm-cu13": "ead63feae409efaa9f092b586b6dc723ec35ef4d73b93f0230777ae386940366"}  # 2026-12-13 live plan: comparison only, never permission
if cv_gpu:
    cv_plan, cv_install = gv_plan_and_install(ev, cv_before, "molab-native-cuvs", gv_flag(ALLOW_GPU_INSTALL, "ATALLA_ALLOW_GPU_INSTALL"), cv_stamp, cv_historical)
    ev.data["extra"]["plan"] = cv_install
    ev.check("the plan is one of the defined states", cv_plan["status"] in {"ACCEPT", "BLOCKED", "UNVERIFIED", "RESOLVER_FAILED"}, status=cv_plan["status"])
    ev.check("the plan never touches a preinstalled package", cv_plan["status"] != "ACCEPT" or (cv_plan["verdict"].get("baseline_unchanged") is True))
    ev.check("the plan installs no cuDF, cuML, cuGraph or Dask package",
             not any(a.split("==")[0].startswith(("cudf", "cuml", "cugraph", "dask-cudf")) for a in cv_install["additions"]), additions=cv_install["additions"])
    if cv_install["install"]["status"] == "INSTALLED":
        ev.check("the guarded install reported a clean post-install check", cv_install["install"]["post"]["status"] == "CLEAN")
    cv_class.update(planning=cv_plan["status"], install=cv_install["install"]["status"])
else:
    cv_plan, cv_install = None, {"install": {"status": "NOT_ATTEMPTED", "reason": cv_reason}}
    ev.skip("fresh plan and install", cv_reason)

# %% [markdown]
# ## 3. Independent RMM/cuVS smoke, and PyTorch again

# %%
cv_after_ready = cv_gpu and cv_install["install"]["status"] in {"INSTALLED", "NOT_NEEDED"}
cv_cupy_smoke = gv_child_json(GV_SMOKE_CUPY) if cv_after_ready else {"status": "NOT_RUN", "reason": "not installed and verified by this run"}
cv_rmm_smoke = gv_child_json(GV_SMOKE_RMM_CUVS) if cv_after_ready else {"status": "NOT_RUN", "reason": "not installed and verified by this run"}
cv_torch_after = gv_child_json(GV_SMOKE_TORCH) if cv_after_ready else {"status": "NOT_RUN", "reason": "no install to re-check"}
ev.data["extra"]["independent_smoke_after"] = {"cupy": cv_cupy_smoke, "rmm_cuvs": cv_rmm_smoke, "torch": cv_torch_after}
if cv_after_ready:
    ev.check("independent CuPy smoke passes", cv_cupy_smoke.get("status") == "PASS", status=cv_cupy_smoke.get("status"))
    ev.check("independent RMM allocation and cuVS brute-force smoke passes", cv_rmm_smoke.get("status") == "PASS", status=cv_rmm_smoke.get("status"))
    ev.check("PyTorch still works after the install (fresh child process)", cv_torch_after.get("status") in {"PASS", "NOT_RUN"}, status=cv_torch_after.get("status"))
cv_class["independent_smoke"] = "PASS" if cv_rmm_smoke.get("status") == "PASS" and cv_cupy_smoke.get("status") == "PASS" else cv_rmm_smoke.get("status", "NOT_RUN")

# %% [markdown]
# ## 4. Atalla cuVS search versus an exact float64 reference

# %%
import numpy as cv_np
from atalla.engines import rapids as cv_rapids
from atalla.exceptions import EngineUnavailableError as CvUnavailable
from atalla.exceptions import ExecutionError as CvExecutionError

cv_results = []
if cv_gpu and cv_rmm_smoke.get("status") == "PASS":
    os.environ["ATALLA_RAPIDS_PYTHON"] = "current"
    os.environ.pop("ATALLA_CPU_ONLY", None)
    cv_worker = cv_rapids.RapidsWorker(timeout=600)
    cv_probe = ev.guarded("worker probe", cv_worker.probe, ("cupy",), ("cudf", "cuvs"))
    ev.check("the Atalla worker probe reports CuPy and detects cuVS", bool(cv_probe) and bool(cv_worker.capabilities) and cv_worker.capabilities.get("cupy") is True
             and cv_worker.capabilities.get("cuvs") is True, capabilities=cv_worker.capabilities)
    cv_rng = cv_np.random.default_rng(20261214)
    cv_base = cv_rng.standard_normal((512, 16)).astype("float32")
    cv_queries = cv_rng.standard_normal((16, 16)).astype("float32")
    cv_base[100] = cv_base[7]  # an exact tie: neighbors may legitimately swap, the TRUE distance may not
    for cv_metric in ("sqeuclidean", "inner_product"):
        cv_got = ev.guarded(f"cuvs_search {cv_metric}", cv_rapids.cuvs_search, cv_base, cv_queries, 5, cv_metric, cv_worker)
        if cv_got is None:
            cv_results.append({"metric": cv_metric, "ok": False})
            continue
        cv_summary, cv_evidence = cv_got
        cv_ok = bool(cv_summary["ok"]) and cv_summary["recall_at_k"] >= 0.99 and gv_atalla_evidence_ok(cv_evidence, "cuvs-gpu")
        cv_results.append({"metric": cv_metric, "ok": cv_ok, "recall_at_k": cv_summary["recall_at_k"], "max_relative_distance_error": cv_summary["max_relative_distance_error"],
                           "queries": cv_summary["queries"], "k": cv_summary["k"], "evidence": cv_evidence["rapids"]})
        ev.check(f"Atalla cuVS {cv_metric} top-5: tie-aware agreement with the float64 reference, finite, unique, cuvs-gpu worker evidence", cv_ok,
                 recall=cv_summary["recall_at_k"], error=cv_summary["max_relative_distance_error"])
    cv_bad = cv_base.copy()
    cv_bad[0, 0] = float("nan")
    cv_rejected = 0
    for cv_args in ((cv_bad, cv_queries, 5, "sqeuclidean"), (cv_base, cv_queries, 0, "sqeuclidean"), (cv_base, cv_queries, 5, "cosine"), (cv_base, cv_queries[:, :8], 5, "sqeuclidean")):
        try:
            cv_rapids.cuvs_search(*cv_args, cv_worker)
        except (CvUnavailable, CvExecutionError):
            cv_rejected += 1
    ev.check("invalid input (NaN, k=0, unsupported metric, dimension mismatch) is rejected before the GPU", cv_rejected == 4, rejected=cv_rejected)
    cv_class["atalla_gpu_computation"] = "PASS" if cv_results and all(r["ok"] for r in cv_results) and not ev.failed_checks() else "FAILED"
else:
    ev.skip("Atalla cuVS worker operations", cv_reason or "cuVS is not installed and verified in this session")
ev.data["extra"]["atalla_operations"] = cv_results
ev.data["extra"]["classification"] = gv_classification(**cv_class)

# %% [markdown]
# ## 5. Result

# %%
if cv_class.get("atalla_gpu_computation") == "PASS":
    ev.set_backend("cuvs-gpu", "cuvs-gpu", gpu=True)
    cv_status = ev.finalize(status="GPU_VALIDATED")
elif not cv_gpu:
    cv_status = ev.finalize(status="CPU_ONLY")
elif (cv_plan is not None and cv_plan["status"] != "ACCEPT") or cv_install["install"]["status"] == "NOT_ATTEMPTED":
    cv_status = ev.finalize(status="DEPENDENCY_BLOCKED")
else:
    cv_status = ev.finalize(status="FAILED")
ev.limit("GPU_VALIDATED covers ONLY cuVS brute-force top-5 (sqeuclidean and inner_product) on one small synthetic set, in this session and package set.")
ev.limit("No speedup is claimed; cuDF, cuML, cuGraph and full RAPIDS are not part of this notebook and stay blocked by the Numba constraints.")
ev.limit("Dependency resolution and import/RMM smoke tests are not Atalla GPU evidence; only the worker operations above are.")
ev.write()
print(ev.summary())
print("classification:", json.dumps(ev.data["extra"]["classification"]))
if cv_status != "GPU_VALIDATED":
    print("NEXT ACTION:", (cv_reason or "see the evidence; if the plan is ACCEPT and no install was attempted, set ALLOW_GPU_INSTALL = True and run again"))
