# ---- GPU stage 16: explicit diagnostics through the SDK worker ----------------------------------------------------
def gpu16_run():
    stage = gpu_new_stage("SDK RAPIDS worker diagnostics: cuDF-Polars, Dask-cuDF (single GPU), RMM, cuML KMeans, cuGraph PageRank and a cuVS "
                          "smoke search, each against a CPU-computed expectation. Diagnostics, not benchmarks, not pipeline steps.", "diagnostic")
    if rapids_python is None:
        stage["reason"] = rapids_state.get("reason") or "no RAPIDS interpreter"
        return gpu_finish(stage)
    from atalla.engines import rapids as sdk_rapids

    stage["worker_source_sha256"] = sdk_rapids.worker_sha256()
    saved = gpu_worker_env()
    try:
        worker = sdk_rapids.RapidsWorker()
        try:
            worker.probe(("cuvs",))
            gpu_check(stage, "cuVS brute-force smoke search ran in the isolated interpreter", True)
        except Exception as error:
            gpu_check(stage, "cuVS brute-force smoke search ran in the isolated interpreter", False, error=f"{type(error).__name__}: {str(error)[:200]}")
        cases = [
            ("cudf_polars", {"column": "g"}, diag_frame, lambda r: r["counts"] == diag_expected_counts),
            ("dask_cudf", {"column": "g", "partitions": 4}, diag_frame, lambda r: r["counts"] == diag_expected_counts),
            ("rmm", {"bytes": 1 << 20}, None, lambda r: r["allocated_bytes"] == 1 << 20),
            ("cuml_kmeans", {"column": "x", "clusters": 3}, diag_frame, lambda r: sum(r["cluster_sizes"]) == diag_rows and len(r["centers"]) == 3),
            ("cugraph_pagerank", {}, diag_edges, lambda r: r["vertices"] == diag_vertices and abs(r["mass"] - 1.0) < 1e-3),
        ]
        for name, params, frame, verify in cases:
            gpu_operation(stage, f"diag_{name}", lambda name=name, params=params, frame=frame: _diag_call(sdk_rapids, name, params, worker, frame),
                          verify)
        stage["backend"]["actual"] = "rapids-diagnostic-gpu"
    finally:
        gpu_restore_env(saved)
    return gpu_finish(stage)


def _diag_call(sdk_rapids, name, params, worker, frame):
    out = sdk_rapids.diagnostic(name, params, worker, frame)
    return out["result"], {"rapids": out["rapids"]}


gpu_stage = gpu16_run()
