# ---- GPU stage 10: exact deduplication and bounded lexical Jaccard through the SDK worker -------------------------
def gpu10_run():
    stage = gpu_new_stage("SDK RAPIDS worker: exact dedupe (null/NaN-free text keys, Unicode) and exact lexical Jaccard vs CPU references. "
                          "Not a benchmark; no privacy or semantic-similarity claim.", "sdk_worker")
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
        values = list(texts) + list(texts[:20]) + ["Ünïcode ключ 你好", "Ünïcode ключ 你好", ""]
        frame = pl.DataFrame({"id": list(range(len(values))), "text": values})
        gpu_operation(stage, "dedupe_exact", lambda: sdk_rapids.dedupe_exact(frame, ["text"], worker),
                      lambda got: got[0].equals(tabular.dedupe_exact(frame, ["text"])[0]) and got[1].equals(tabular.dedupe_exact(frame, ["text"])[1]))
        reference = sdk_rapids.jaccard_pairs_cpu(texts, 4, 5)
        gpu_check(stage, "the CPU Jaccard reference finds near-duplicate pairs on this fixture", len(reference) > 0, pairs=len(reference))
        gpu_operation(stage, "jaccard_pairs", lambda: sdk_rapids.jaccard_pairs(texts, 4, 5, worker), lambda pairs: pairs == reference)
        for op in stage["operations"]:
            if op["op"] == "jaccard_pairs":
                op["actual_backend"] = "cupy-gpu" if op["status"] == "PASS" else op["actual_backend"]
        stage["backend"]["actual"] = "rapids-worker (cudf-gpu dedupe_exact, cupy-gpu jaccard_pairs)"
        gpu_check(stage, "every worker request was synchronized", all((o.get("rapids") or {}).get("synchronized") for o in stage["operations"] if o["status"] == "PASS"))
    finally:
        gpu_restore_env(saved)
    return gpu_finish(stage)


gpu_stage = gpu10_run()
