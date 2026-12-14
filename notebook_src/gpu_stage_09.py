# ---- GPU stage 09: duplicate-row cross-check on CuPy and a small controlled RMM allocation, through the SDK worker (no cuDF needed) ----------
# Scope: the SAME synthetic fixture the CPU checks above used (linked by dataset SHA-256). Not a benchmark, not a data-quality claim about real data, and NOT
# the cuDF profile cross-check: cuDF is not installable beside this environment's managed packages, so that part is reported as the fresh plan's verdict.
def gpu09_run():
    stage = gpu_new_stage("SDK RAPIDS worker on CuPy: the exact-duplicate rows of the CPU-validated fixture, and one small controlled RMM allocation. "
                          "The cuDF profile cross-check is reported as the canonical plan verdict, not run. Not a benchmark.", "sdk_worker")
    plan_for_cudf = None
    try:  # the verdict for the cuDF profile in THIS environment, from the canonical planner (read-only dry run; installs nothing)
        from atalla.compatibility import inventory as cudf_inventory
        from atalla.compatibility import resolver as cudf_resolver

        cudf_result = cudf_resolver.plan_profile(cudf_inventory.collect_live(with_gpu=False, with_pip_check=False), "rapids-cudf", nvidia_index=False)
        plan_for_cudf = {"profile": "rapids-cudf", "status": cudf_result["status"], "plan_id": (cudf_result.get("plan_record") or {}).get("plan_id"),
                         "explanation": [str(x)[:200] for x in (cudf_result.get("explanation") or [])[:3]], "installed_nothing": True}
    except Exception as error:
        plan_for_cudf = {"profile": "rapids-cudf", "status": "PLAN_UNAVAILABLE", "reason": sanitize(f"{type(error).__name__}: {error}")[:200]}
    stage["cudf_profile_plan"] = plan_for_cudf
    if rapids_python is None or ev.data["status"] != "PASS":
        stage["reason"] = rapids_state.get("reason") or "the CPU validation of this notebook did not PASS"
        return gpu_finish(stage)
    import polars as pl
    from atalla.engines import rapids as sdk_rapids
    from atalla.transforms import tabular

    stage["worker_source_sha256"] = sdk_rapids.worker_sha256()
    saved = gpu_worker_env()
    try:
        worker = sdk_rapids.RapidsWorker()
        worker.probe(("cupy",), detect=())
        gpu_check(stage, "CuPy smoke ran in a fresh worker process of this environment", True)
        frame = pl.read_csv(DATA, infer_schema_length=10_000).with_columns(pl.Series(tabular.ROW_ID, list(range(pl.read_csv(DATA, infer_schema_length=10_000).height))))
        keys = ["category", "customer_message"]
        cpu_kept, cpu_dropped = tabular.dedupe_exact(frame, keys)
        gpu_check(stage, "the fixture contains exact duplicates for the cross-check to find", cpu_dropped.height > 0, duplicates=cpu_dropped.height)
        gpu_operation(stage, "dedupe_exact_cupy", lambda: sdk_rapids.dedupe_exact(frame, keys, worker, engine="cupy"),
                      lambda got: got[0].equals(cpu_kept) and got[1].equals(cpu_dropped))
        for op in stage["operations"]:
            if op["op"] == "dedupe_exact_cupy" and op["status"] == "PASS":
                op["actual_backend"] = "cupy-gpu"
        try:
            rmm_result = sdk_rapids.diagnostic("rmm", {"bytes": 1 << 20}, worker)
            ok = rmm_result["result"].get("allocated_bytes") == (1 << 20)
            stage["operations"].append({"op": "diag_rmm", "requested_backend": "rapids-worker-gpu", "actual_backend": rmm_result["rapids"].get("backend") or "rapids-diagnostic-gpu",
                                        "status": "PASS" if ok else "FAILED", "same_as_cpu": None, "rapids": sanitize(rmm_result["rapids"])})
            gpu_check(stage, "RMM allocated and synchronized exactly 1 MiB through the worker", ok, allocated=rmm_result["result"].get("allocated_bytes"))
        except Exception as error:
            stage["operations"].append({"op": "diag_rmm", "requested_backend": "rapids-worker-gpu", "actual_backend": None,
                                        "status": "UNAVAILABLE" if type(error).__name__ == "EngineUnavailableError" else "FAILED", "same_as_cpu": None,
                                        "reason": sanitize(f"{type(error).__name__}: {error}")[:300]})
            gpu_check(stage, "RMM allocated and synchronized exactly 1 MiB through the worker", False, reason=sanitize(str(error))[:200])
        stage["backend"]["actual"] = "rapids-worker (cupy-gpu dedupe_exact_cupy, rmm allocation diagnostic)"
        gpu_check(stage, "every worker request was synchronized", all((o.get("rapids") or {}).get("synchronized") for o in stage["operations"] if o["status"] == "PASS"))
    finally:
        gpu_restore_env(saved)
    return gpu_finish(stage)


gpu_stage = gpu09_run()
