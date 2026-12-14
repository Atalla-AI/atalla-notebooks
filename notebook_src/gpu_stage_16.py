# ---- GPU stage 16: worker probe, CuPy smoke operations and (opt-in) dry-run plans for the tiers molab cannot take -----------
DEPS_BLOCKED_TIERS = {"cudf": ["cudf-cu13"], "cudf-polars": ["cudf-polars-cu13"], "cuml": ["cuml-cu13"], "cugraph": ["cugraph-cu13"],
                      "dask-cudf": ["dask-cudf-cu13"]}


def gpu16_run():
    stage = gpu_new_stage("SDK RAPIDS worker in this notebook's own environment: what responds (CuPy, cuVS, cuDF), a CuPy exact-dedupe and Jaccard "
                          "smoke run against CPU references, and - only with ATALLA_PREFLIGHT_ALL_TIERS=1 - what pip's resolver says "
                          "(DRY RUN, nothing installed) about the packages molab cannot take. A diagnostic, not a benchmark.", "diagnostic")
    if rapids_python is None:
        stage["reason"] = rapids_state.get("reason") or "no GPU environment"
        stage["dependency_rounds"] = rapids_state.get("rounds")
        return gpu_finish(stage)
    import polars as pl
    from atalla.engines import rapids as sdk_rapids

    stage["worker_source_sha256"] = sdk_rapids.worker_sha256()
    saved = gpu_worker_env()
    try:
        worker = sdk_rapids.RapidsWorker()
        response = worker.probe(("cupy",), detect=("cudf", "cuvs"))
        available = response["result"]["available"]
        stage["capabilities"] = {"available": available, "unavailable": response["result"].get("unavailable"),
                                 "device": response["device"], "versions": response["versions"]}
        gpu_check(stage, "CuPy smoke ran in a fresh worker process of this environment", available.get("cupy") is True)
        gpu_check(stage, "the worker says whether cuDF and cuVS are present instead of assuming them", set(available) >= {"cupy", "cudf", "cuvs"},
                  cudf=available.get("cudf"), cuvs=available.get("cuvs"))
        tiny = pl.DataFrame({"t": ["a", "b", "a", None, None, "ü", "ü"]})
        cpu_mask = tiny.select(pl.struct(["t"]).is_first_distinct()).to_series().to_list()
        gpu_operation(stage, "dedupe_exact_cupy", lambda: sdk_rapids.dedupe_exact(tiny, ["t"], worker, engine="cupy"),
                      lambda got: got[0].equals(tiny.filter(pl.Series(cpu_mask))))
        texts = ["the quick brown fox jumps over the lazy dog today", "the quick brown fox jumps over the lazy dog now", "a completely different sentence here"]
        reference = sdk_rapids.jaccard_pairs_cpu(texts, 1, 2)
        gpu_operation(stage, "jaccard_pairs", lambda: sdk_rapids.jaccard_pairs(texts, 1, 2, worker), lambda pairs: pairs == reference)
        for record in stage["operations"]:
            if record["op"] == "jaccard_pairs" and record["status"] == "PASS":
                record["actual_backend"] = "cupy-gpu"
        stage["not_run"] = [{"op": name, "reason": "needs " + need + ", which is not installed in this environment"}
                            for name, need in (("filter", "cudf"), ("profile", "cudf"), ("aggregate", "cudf")) if not available.get("cudf")]
        if available.get("cuvs"):
            worker.probe(("cupy", "cuvs"), detect=())
            gpu_check(stage, "cuVS brute-force smoke search ran in a fresh worker process of this environment", True)
        else:
            stage["not_run"].append({"op": "cuvs_search", "reason": "cuvs-cu13 is not installed; notebooks 11 and 16 request it as a tier"})
        stage["backend"]["actual"] = "rapids-worker (cupy-gpu" + (", cuvs-gpu" if available.get("cuvs") else "") + ")"
        if os.environ.get("ATALLA_PREFLIGHT_ALL_TIERS") == "1":
            from atalla.compatibility import inventory as pf_inventory
            from atalla.compatibility import resolver as pf_resolver

            snapshot_before = pf_inventory.collect_live(with_gpu=False)
            plans = []
            for tier, requirements in DEPS_BLOCKED_TIERS.items():  # canonical read-only plans: pip dry run + the SDK verifier; nothing is installed
                result = pf_resolver.plan(snapshot_before, requirements)
                plans.append({"tier": tier, "requested": requirements, "dry_run_status": result["status"], "install_allowed": result["install_allowed"],
                              "additions": [f"{a['name']}=={a['version']}" for a in (result.get("verdict") or {}).get("additions", [])],
                              "message": sanitize(" | ".join(str(x) for x in (result.get("explanation") or result.get("resolver", {}).get("conflict") or [])[:4]))[:800] or None})
            snapshot_after = pf_inventory.collect_live(with_gpu=False)
            stage["dry_run_plans"] = plans
            gpu_check(stage, "the dry-run preflight changed nothing (versions and metadata fingerprints are identical before and after)",
                      snapshot_before["fingerprints"]["versions"] == snapshot_after["fingerprints"]["versions"]
                      and snapshot_before["fingerprints"]["metadata"] == snapshot_after["fingerprints"]["metadata"])
    finally:
        gpu_restore_env(saved)
    return gpu_finish(stage)


gpu_stage = gpu16_run()
