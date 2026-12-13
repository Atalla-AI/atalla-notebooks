# ---- GPU stage 11: isolated cuVS brute-force search through the SDK worker, checked against the NumPy reference ----
def gpu11_run():
    stage = gpu_new_stage("SDK RAPIDS worker: cuVS brute-force top-k (inner product on unit vectors = cosine) vs an exact float64 NumPy "
                          "reference. Synthetic vectors only; says nothing about language-embedding quality or speed.", "cuvs")
    if rapids_python is None or np is None:
        stage["reason"] = rapids_state.get("reason") or "NumPy is not installed"
        return gpu_finish(stage)
    from atalla.engines import rapids as sdk_rapids

    stage["worker_source_sha256"] = sdk_rapids.worker_sha256()
    unit_vectors = lambda m: (m / np.linalg.norm(m, axis=1, keepdims=True)).astype(np.float32)
    base_unit = unit_vectors(np.asarray(base_list, dtype=np.float64))
    query_unit = base_unit[:40]
    saved = gpu_worker_env()
    try:
        worker = sdk_rapids.RapidsWorker()
        worker.probe(("cupy", "cuvs"), detect=())
        gpu_check(stage, "cuVS smoke search ran in a fresh worker process of this environment", True)
        report, extra = sdk_rapids.cuvs_search(base_unit, query_unit, K, "inner_product", worker)
        operation = {"op": "cuvs_search", "requested_backend": "cuvs-gpu", "actual_backend": extra["rapids"].get("backend") or "cuvs-gpu",
                     "status": "PASS" if report["ok"] else "FAILED", "same_as_cpu": report["ok"], "rapids": sanitize(extra["rapids"])}
        stage["operations"].append(operation)
        gpu_check(stage, "GPU neighbors are within tolerance of the exact reference (tie-aware)", report["all_neighbors_within_tolerance"])
        gpu_check(stage, "recall@k against the exact reference is at least 0.99", report["recall_at_k"] >= 0.99, recall=round(report["recall_at_k"], 4))
        gpu_check(stage, "returned scores match the reference scores", report["max_relative_distance_error"] <= 1e-3, error=report["max_relative_distance_error"])
        gpu_check(stage, "every query returned k distinct neighbors", report["unique_neighbors_per_query"])
        gpu_check(stage, "the search was synchronized", bool(extra["rapids"].get("synchronized")))
        gpu_check(stage, "tie handling: duplicate vectors 3/10/11 are all returned for query 3",
                  {3, 10, 11} <= set(report["neighbors"][3].tolist()), got=report["neighbors"][3].tolist())
        stage["backend"]["actual"] = "cuvs-gpu"
        stage["recall_at_k"] = report["recall_at_k"]
    except Exception as error:
        gpu_check(stage, "cuVS search completes", False, error=f"{type(error).__name__}: {str(error)[:300]}")
        stage["status"] = "GPU_UNAVAILABLE" if type(error).__name__ == "EngineUnavailableError" else "GPU_INTEGRATION_FAILED"
        stage["reason"] = sanitize(str(error))[:300]
    finally:
        gpu_restore_env(saved)
    return gpu_finish(stage)


gpu_stage = gpu11_run()
