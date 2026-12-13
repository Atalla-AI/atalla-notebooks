# ---- GPU stage 18: end-to-end worker timings for the operations molab's environment supports (CuPy dedupe) -----------------
def gpu18_run():
    stage = gpu_new_stage("SDK RAPIDS worker, end to end (process start, Parquet transfers, GPU work, synchronization, result checks) versus the "
                          "CPU reference on synthetic data. A measurement; no speed claim is made. Only operations that this environment supports "
                          "are timed: filter and aggregate need cuDF, which cannot be added to molab's environment, and are listed as not run.", "benchmark")
    stage["benchmark"] = {"rows": BENCH_ROWS, "reps": BENCH_REPS, "cpu": cpu_timings, "gpu_end_to_end": {}, "caveat": "single machine and session; includes fixed worker start-up and transfer costs"}
    stage["not_run"] = [{"op": "filter", "reason": "needs cudf, which is not installable in this environment"},
                        {"op": "aggregate", "reason": "needs cudf, which is not installable in this environment"}]
    if rapids_python is None or ev.data["status"] != "CPU_ONLY":
        stage["reason"] = rapids_state.get("reason") or "the CPU reference run did not complete cleanly"
        return gpu_finish(stage)
    from atalla.engines import rapids as sdk_rapids

    stage["worker_source_sha256"] = sdk_rapids.worker_sha256()
    saved = gpu_worker_env()
    try:
        worker = sdk_rapids.RapidsWorker(timeout=1200.0)
        worker.probe(("cupy",), detect=())
        calls = {
            "dedupe_exact_cupy": (lambda: sdk_rapids.dedupe_exact(bench_frame, ["key"], worker, engine="cupy"),
                                  lambda got: got[0].equals(cpu_results["dedupe_exact"][0]) and got[1].equals(cpu_results["dedupe_exact"][1])),
        }
        for name, (call, same) in calls.items():
            seconds, worker_seconds = [], []
            record = gpu_operation(stage, name, call, same)
            if record["status"] != "PASS":
                continue
            for _ in range(BENCH_REPS):
                started = time.perf_counter()
                _, extra = call()
                seconds.append(time.perf_counter() - started)
                worker_seconds.append(extra["rapids"].get("seconds"))
            stage["benchmark"]["gpu_end_to_end"][name] = summarize(seconds) | {
                "worker_reported_median_s": statistics.median([s for s in worker_seconds if isinstance(s, (int, float))] or [0.0]),
                "result_equals_cpu": True, "synchronized": bool(record["rapids"].get("synchronized"))}
        stage["backend"]["actual"] = "rapids-worker (cupy-gpu dedupe_exact_cupy)"
    finally:
        gpu_restore_env(saved)
    return gpu_finish(stage)


gpu_stage = gpu18_run()
