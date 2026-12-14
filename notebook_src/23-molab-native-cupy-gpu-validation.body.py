# %% [markdown]
# # 23 - molab native CuPy GPU validation
#
# The first real GPU validation of the Atalla SDK on molab. It does **one** thing: add CuPy to molab's own Python 3.13 (only if a *fresh*
# canonical plan is `ACCEPT` and you opt in), then run Atalla's released CuPy operations on the GPU and compare every result with an
# independent CPU reference. cuVS (notebook 24) and full RAPIDS are not touched; nothing preinstalled is changed.
#
# **Flags (set in the next cell, or as environment variables before the session starts)**
# * `ENABLE_GPU = True` (or `ATALLA_ENABLE_GPU=1`): run the GPU stages. Without it only the read-only stages run.
# * `ALLOW_SDK_INSTALL = True`: add ONLY the verified `atalla-ai` release wheel if the SDK is missing.
# * `ALLOW_GPU_INSTALL = True` (or `ATALLA_ALLOW_GPU_INSTALL=1`): let the SDK's guarded installer add the planned CuPy wheel(s).
#
# **What counts.** `GPU_VALIDATED` only when Atalla's own worker reports backend `cupy-gpu`, a device name, synchronization, the same
# interpreter and a worker hash, and every result equals the CPU reference. A PyTorch or CuPy smoke test is recorded separately and never
# sets the GPU result. Timings are not recorded here (notebook 18 measures synchronized timings).

# %%
NOTEBOOK = "23-molab-native-cupy-gpu-validation"

# @@PRELUDE@@

# %%
ENABLE_GPU = False          # visible opt-in: run the GPU stages
ALLOW_SDK_INSTALL = False   # visible opt-in: add ONLY the verified atalla-ai release wheel (--no-deps)
ALLOW_GPU_INSTALL = False   # visible opt-in: install the freshly planned CuPy wheel through the SDK's guarded installer
OUTPUT_ROOT = resolve_output_root()
OUT, WORK = prepare_output(NOTEBOOK, OUTPUT_ROOT)
ev = Evidence(NOTEBOOK, "Native CuPy GPU validation of the released Atalla SDK (fresh canonical plan, guarded install, CPU-referenced GPU operations)", OUT)
ev.set_backend("cupy-gpu", "cpu", gpu=False)
cu_stamp = utc_now().replace(":", "").replace("-", "")
cu_gpu, cu_reason = gv_gpu_requested(ev, gv_flag(ENABLE_GPU, "ATALLA_ENABLE_GPU"))
if not cu_gpu:
    os.environ.setdefault("ATALLA_CPU_ONLY", "1")
atalla = require_sdk(ev, OUTPUT_ROOT, ALLOW_SDK_INSTALL)

from atalla.compatibility import inventory as cu_inventory
from atalla.compatibility import schema as cu_schema

# %% [markdown]
# ## 1. Read-only inventory and the independent PyTorch smoke (before anything is installed)

# %%
cu_before = cu_inventory.collect_live(with_gpu=True, with_pip_check=True)
ev.check("the live snapshot is valid", cu_schema.validate_snapshot(cu_before) == [])
ev.check("pip check baseline recorded", cu_before["pip_check"] is not None, exit=(cu_before["pip_check"] or {}).get("exit"))
cu_snapshot_file = OUT / f"environment-snapshot-before-{cu_stamp}.json"
cu_snapshot_file.write_text(json.dumps(cu_before, indent=1, sort_keys=True) + "\n")
ev.artifact(cu_snapshot_file, "environment-snapshot", rows=len(cu_before["distributions"]))
cu_class = {"inventory": "PASS", "sdk_bootstrap": "PASS" if ev.data["sdk"] and ev.data["sdk"].get("verified") else "FAILED"}
cu_torch_before = gv_child_json(GV_SMOKE_TORCH) if cu_gpu else {"status": "NOT_RUN", "reason": cu_reason}
ev.data["extra"]["independent_smoke_before"] = {"torch": cu_torch_before}
if cu_gpu:
    ev.check("independent PyTorch GPU smoke before the install (integer reference 357389824)", cu_torch_before.get("status") == "PASS", status=cu_torch_before.get("status"))
else:
    ev.skip("independent PyTorch GPU smoke", cu_reason)

# %% [markdown]
# ## 2. Fresh canonical plan for the native-cupy profile, and the guarded install

# %%
cu_historical = {"cupy-cuda13x": "5b79a606f6639d9bed74ef7072f36756a95a804c86d7adb367b39307ac771600"}  # 2026-12-13 live plan: comparison only, never permission
if cu_gpu:
    cu_plan, cu_install = gv_plan_and_install(ev, cu_before, "molab-native-cupy", gv_flag(ALLOW_GPU_INSTALL, "ATALLA_ALLOW_GPU_INSTALL"), cu_stamp, cu_historical)
    ev.data["extra"]["plan"] = cu_install
    ev.check("the plan is one of the defined states", cu_plan["status"] in {"ACCEPT", "BLOCKED", "UNVERIFIED", "RESOLVER_FAILED"}, status=cu_plan["status"])
    ev.check("the plan never touches a preinstalled package", cu_plan["status"] != "ACCEPT" or (cu_plan["verdict"].get("baseline_unchanged") is True))
    if cu_install["install"]["status"] in {"INSTALLED"}:
        ev.check("the guarded install reported a clean post-install check", cu_install["install"]["post"]["status"] == "CLEAN")
    cu_class.update(planning=cu_plan["status"], install=cu_install["install"]["status"])
else:
    cu_plan, cu_install = None, {"install": {"status": "NOT_ATTEMPTED", "reason": cu_reason}}
    ev.skip("fresh plan and install", cu_reason)

# %% [markdown]
# ## 3. Independent CuPy smoke, and PyTorch again after the install

# %%
cu_after_ready = cu_gpu and cu_install["install"]["status"] in {"INSTALLED", "NOT_NEEDED"}
cu_cupy_smoke = gv_child_json(GV_SMOKE_CUPY) if cu_after_ready else {"status": "NOT_RUN", "reason": "CuPy is not installed and verified by this run"}
cu_torch_after = gv_child_json(GV_SMOKE_TORCH) if cu_after_ready else {"status": "NOT_RUN", "reason": "no install to re-check"}
ev.data["extra"]["independent_smoke_after"] = {"cupy": cu_cupy_smoke, "torch": cu_torch_after}
if cu_after_ready:
    ev.check("independent CuPy smoke: exact integer sums for 0/1/7/1024 elements, repeatable, synchronized", cu_cupy_smoke.get("status") == "PASS", status=cu_cupy_smoke.get("status"))
    ev.check("PyTorch still works after the install (fresh child process)", cu_torch_after.get("status") in {"PASS", "NOT_RUN"}, status=cu_torch_after.get("status"))
cu_class["independent_smoke"] = "PASS" if cu_cupy_smoke.get("status") == "PASS" else cu_cupy_smoke.get("status", "NOT_RUN")

# %% [markdown]
# ## 4. The released Atalla CuPy operations versus an independent CPU reference

# %%
import polars as cu_pl
from atalla.engines import rapids as cu_rapids
from atalla.exceptions import EngineUnavailableError as CuUnavailable


def cu_frame() -> "cu_pl.DataFrame":
    return cu_pl.DataFrame({
        "i": [1, 2, 2, None, None, 3, 1, 9_223_372_036_854_775_807, 9_223_372_036_854_775_807, -5],
        "s": ["a", "b", "b", None, None, "é", "a", "日本", "日本", ""],
        "b": [True, False, False, None, None, True, True, False, False, True],
        "d": [datetime.date(2026, 1, 1), datetime.date(2026, 1, 2), datetime.date(2026, 1, 2), None, None, datetime.date(1970, 1, 1), datetime.date(2026, 1, 1),
              datetime.date(2026, 12, 14), datetime.date(2026, 12, 14), datetime.date(2000, 2, 29)],
    })


def cu_reference(frame, columns):
    indexed = frame.with_row_index("__row")
    keep = indexed.unique(subset=columns, keep="first", maintain_order=True)["__row"].to_list()
    mask = cu_pl.Series([r in set(keep) for r in range(frame.height)], dtype=cu_pl.Boolean)
    return frame.filter(mask), frame.filter(~mask)


cu_results = []
cu_worker = None
cu_atalla_ready = cu_gpu and cu_cupy_smoke.get("status") == "PASS"
if cu_atalla_ready:
    os.environ["ATALLA_RAPIDS_PYTHON"] = "current"  # the worker is a fresh process of THIS interpreter; no other environment exists
    os.environ.pop("ATALLA_CPU_ONLY", None)
    cu_worker = cu_rapids.RapidsWorker(timeout=300)
    cu_probe = ev.guarded("worker probe", cu_worker.probe, ("cupy",), ("cudf", "cuvs"))
    ev.check("the Atalla worker probe reports a usable CuPy", bool(cu_probe) and cu_worker.capabilities is not None and cu_worker.capabilities.get("cupy") is True,
             capabilities=cu_worker.capabilities)
    cu_cases = {"all columns": ["i", "s", "b", "d"], "int": ["i"], "string": ["s"], "bool": ["b"], "date": ["d"], "int+string": ["i", "s"]}
    for cu_name, cu_columns in cu_cases.items():
        cu_data = cu_frame()
        cu_got = ev.guarded(f"dedupe_exact on {cu_name}", cu_rapids.dedupe_exact, cu_data, cu_columns, cu_worker, "cupy")
        if cu_got is None:
            cu_results.append({"case": cu_name, "ok": False})
            continue
        (cu_kept, cu_dropped), cu_evidence = cu_got
        cu_kept_ref, cu_dropped_ref = cu_reference(cu_data, cu_columns)
        cu_ok = cu_kept.equals(cu_kept_ref) and cu_dropped.equals(cu_dropped_ref) and gv_atalla_evidence_ok(cu_evidence, "cupy-gpu")
        cu_results.append({"case": cu_name, "ok": cu_ok, "kept": cu_kept.height, "dropped": cu_dropped.height, "evidence": cu_evidence["rapids"]})
        ev.check(f"Atalla GPU dedupe_exact ({cu_name}) equals the CPU reference, row order included, with cupy-gpu worker evidence", cu_ok)
    # The released GPU worker documents "rows must be 1..N": an empty frame is an explicit, bounded rejection (not a silent CPU fallback).
    cu_empty = cu_frame().clear()
    try:
        cu_rapids.dedupe_exact(cu_empty, ["i"], cu_worker, "cupy")
        cu_empty_rejected = False
    except CuUnavailable as cu_error:
        cu_empty_rejected = "rows must be" in str(cu_error)
    ev.check("an empty frame is rejected explicitly by the GPU worker (documented 1..N rows), not silently computed", cu_empty_rejected)
    try:
        cu_rapids.dedupe_exact(cu_pl.DataFrame({"f": [1.0, 1.0]}), ["f"], cu_worker, "cupy")
        cu_float_rejected = False
    except CuUnavailable:
        cu_float_rejected = True
    ev.check("float keys are refused, not silently computed", cu_float_rejected)
    cu_texts = ["the quick brown fox", "the quick brown fox!", "completely different text", "the quick brown fox", "日本語のテキスト", "日本語のテキスト。"]
    cu_pairs_ref = sorted(cu_rapids.jaccard_pairs_cpu(cu_texts, 1, 2))
    cu_pairs_got = ev.guarded("jaccard_pairs", cu_rapids.jaccard_pairs, cu_texts, 1, 2, cu_worker)
    cu_pairs_ok = cu_pairs_got is not None and sorted(cu_pairs_got[0]) == cu_pairs_ref and gv_atalla_evidence_ok(cu_pairs_got[1], "cupy-gpu")
    ev.check("Atalla GPU Jaccard pairs equal the CPU reference with cupy-gpu worker evidence", cu_pairs_ok, pairs=len(cu_pairs_ref))
    cu_results.append({"case": "jaccard", "ok": cu_pairs_ok})
    cu_class["atalla_gpu_computation"] = "PASS" if cu_results and all(r["ok"] for r in cu_results) and not ev.failed_checks() else "FAILED"
else:
    ev.skip("Atalla CuPy worker operations", cu_reason or "CuPy is not installed and verified in this session")
ev.data["extra"]["atalla_operations"] = cu_results
ev.data["extra"]["classification"] = gv_classification(**cu_class)

# %% [markdown]
# ## 5. Result

# %%
if cu_class.get("atalla_gpu_computation") == "PASS":
    ev.set_backend("cupy-gpu", "cupy-gpu", gpu=True)
    cu_status = ev.finalize(status="GPU_VALIDATED")
elif not cu_gpu:
    cu_status = ev.finalize(status="CPU_ONLY")
elif cu_plan is not None and cu_plan["status"] != "ACCEPT":
    cu_status = ev.finalize(status="DEPENDENCY_BLOCKED")
elif cu_install["install"]["status"] == "NOT_ATTEMPTED":
    cu_status = ev.finalize(status="DEPENDENCY_BLOCKED")
else:
    cu_status = ev.finalize(status="FAILED")
ev.limit("GPU_VALIDATED covers ONLY dedupe_exact (cupy engine), Jaccard pairs and the exact-sum smoke on this one session, device and package set.")
ev.limit("No speedup is claimed. cuVS, cuDF and full RAPIDS are not part of this notebook.")
ev.limit("Dependency resolution and a PyTorch/CuPy smoke are not Atalla GPU evidence; only the worker operations above are.")
ev.write()
print(ev.summary())
print("classification:", json.dumps(ev.data["extra"]["classification"]))
if cu_status != "GPU_VALIDATED":
    print("NEXT ACTION:", (cu_reason or "see the evidence; if the plan is ACCEPT and no install was attempted, set ALLOW_GPU_INSTALL = True and run again"))
