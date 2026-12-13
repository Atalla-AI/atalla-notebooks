# ---- GPU stage 12: optional GPU preprocessing (exact duplicate removal of tidy instruction/response pairs) ----------
# Everything else in this notebook (tokenization, SFT/RAG formatting, grouped splits) stays on the CPU on purpose.
def gpu12_run():
    stage = gpu_new_stage("SDK RAPIDS worker on CuPy: exact duplicate removal of tidy (instruction, response) pairs before the split, vs the CPU result. "
                          "Formatting, splitting and RAG chunking remain CPU-only by design.", "sdk_worker")
    if rapids_python is None or ev.data["status"] != "PASS":
        stage["reason"] = rapids_state.get("reason") or "the CPU validation of this notebook did not PASS"
        return gpu_finish(stage)
    import polars as pl
    from atalla.engines import rapids as sdk_rapids
    from atalla.transforms import tabular

    stage["worker_source_sha256"] = sdk_rapids.worker_sha256()
    frame = pl.DataFrame({"ticket_id": [r["ticket_id"] for r in rows],
                          "instruction": [tidy(r["instruction"]) for r in rows], "response": [tidy(r["response"]) for r in rows]})
    cpu_kept, cpu_dropped = tabular.dedupe_exact(frame, ["instruction", "response"])
    gpu_check(stage, "the CPU result matches the notebook's independent duplicate count", cpu_dropped.height == expected_duplicates,
              cpu=cpu_dropped.height, expected=expected_duplicates)
    saved = gpu_worker_env()
    try:
        worker = sdk_rapids.RapidsWorker()
        worker.probe(("cupy",), detect=())
        gpu_check(stage, "CuPy smoke ran in a fresh worker process of this environment", True)
        gpu_operation(stage, "dedupe_exact_cupy", lambda: sdk_rapids.dedupe_exact(frame, ["instruction", "response"], worker, engine="cupy"),
                      lambda got: got[0].equals(cpu_kept) and got[1].equals(cpu_dropped))
        stage["backend"]["actual"] = "rapids-worker (cupy-gpu dedupe_exact_cupy)"
    finally:
        gpu_restore_env(saved)
    return gpu_finish(stage)


gpu_stage = gpu12_run()
