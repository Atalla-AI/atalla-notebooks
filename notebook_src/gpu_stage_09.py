# ---- GPU stage 09: independent RAPIDS cross-check of the CPU-validated fixture + SDK worker dispatch ----
# Scope: GPU operations on the SAME synthetic fixture (linked by dataset SHA-256), run in the RAPIDS interpreter
# prepared by the first cell. The cross-check is not the SDK's GPU backend, not a benchmark, not cuVS and not
# real-data validation. The SDK worker dispatch below IS the SDK backend (needs atalla-ai >= 0.1.0a3).
def gpu09_run():
    child_source = "@@GPU_CHILD@@"
    gpu_dir = OUT / "rapids-integration"
    gpu_dir.mkdir(parents=True, exist_ok=True)
    stage = {"schema": "atalla.rapids-integration/2", "notebook": NOTEBOOK, "scope": (
        "Independent RAPIDS operations on Atalla's CPU-validated synthetic fixture, plus SDK worker dispatch. "
        "Not a benchmark, not cuVS, not real-data validation."),
        "status": "GPU_NOT_RUN", "reason": None, "bootstrap_status": rapids_state["status"],
        "backend": {"requested": "gpu" if rapids_state["status"] != "NOT_REQUESTED" else "cpu", "actual": None},
        "sdk": None, "dataset_sha256": sha256_file(DATA), "cpu_evidence_sha256": sha256_file(OUT / "evidence.json"),
        "child_sha256": sha256_bytes(child_source.encode()), "bootstrap": None, "checks": [], "dispatch": [], "files": []}
    if rapids_report is not None and Path(rapids_report).is_file():
        stage["bootstrap"] = {"sha256": sha256_file(rapids_report), "profile": RAPIDS_PROFILE,
                              "lock": rapids_state.get("lock"), "versions": rapids_state.get("versions"),
                              "reused": rapids_state.get("reused"), "gpu": rapids_state.get("gpu")}
    if rapids_python is None:
        stage["reason"] = rapids_state.get("reason") or "no RAPIDS interpreter"
        stage["failure_code"] = rapids_state.get("failure_code")
        stage["files"] = [{"name": p.name, "sha256": sha256_file(p), "bytes": p.stat().st_size} for p in gpu_collect_lock_files(gpu_dir)]
        (gpu_dir / "rapids-integration.json").write_text(json.dumps(sanitize(stage), indent=2))
        print("GPU stage not run:", stage["status"], stage["reason"])
        return stage
    if ev.data["status"] != "PASS":
        stage.update(status="GPU_NOT_RUN", reason="the CPU validation of this notebook did not PASS; GPU stage refuses to run")
        (gpu_dir / "rapids-integration.json").write_text(json.dumps(sanitize(stage), indent=2))
        return stage
    sdk_data = ev.data["sdk"] or {}
    stage["sdk"] = {"version": sdk_data.get("version"), "commit": sdk_data.get("commit"), "pin": sdk_data.get("pin"),
                    "commit_verified": (sdk_data.get("provenance") or {}).get("commit_verified")}
    reference = {
        "rows": expected["rows"], "duplicate_rows": expected["duplicate_rows"], "null_message": expected["null_message"],
        "null_reply": expected["null_reply"], "blank_reply": expected["blank_reply"], "outliers": expected["outliers"],
        "classes": expected["classes"], "emails": expected["emails"], "phones": expected["phones"],
        "near_pairs": sorted([list(pair) for pair in expected["near_pairs"]]),
        "sdk_rows": report["profile"]["rows"], "sdk_duplicates": report["profile"]["duplicate_rows"],
        "sdk_commit": sdk_data.get("commit"), "sdk_version": sdk_data.get("version"),
        "sdk_commit_verified": (sdk_data.get("provenance") or {}).get("commit_verified"),
        "dataset_sha256": stage["dataset_sha256"]}
    (gpu_dir / "cpu-reference.json").write_text(json.dumps(reference, indent=2))
    (gpu_dir / "gpu_child.py").write_text(child_source)
    before = sha256_file(DATA)
    try:
        done = subprocess.run([rapids_python, "-I", str(gpu_dir / "gpu_child.py"), str(DATA),
                               str(gpu_dir / "cpu-reference.json"), str(gpu_dir / "gpu-results.json")],
                              capture_output=True, text=True, timeout=1800, env=rapids_env(), cwd=str(gpu_dir))
        child = {"returncode": done.returncode, "stderr": rapids_clean(done.stderr, 800)}
    except subprocess.TimeoutExpired:
        child = {"returncode": None, "stderr": "timeout after 1800s"}
    results_path = gpu_dir / "gpu-results.json"
    if child["returncode"] != 0 or not results_path.is_file():
        stage.update(status="GPU_INTEGRATION_FAILED", reason="the RAPIDS child process failed", child=child,
                     failure_code=rapids_failure_code(child["stderr"]))
    else:
        raw = json.loads(results_path.read_text())
        stage["checks"] = raw.get("checks", [])
        stage["counts"] = raw.get("counts")
        stage["gpu"] = raw.get("gpu")
        stage["packages"] = raw.get("packages")
        stage["child"] = child
        stage["child_status"] = raw.get("status")
        stage["backend"]["actual"] = "standalone-rapids-child"
        linked = (raw.get("dataset_sha256") == stage["dataset_sha256"] and raw.get("sdk_commit") == reference["sdk_commit"]
                  and sha256_file(DATA) == before)
        stage["linked_to_cpu_evidence"] = bool(linked)
        stage["status"] = "GPU_INTEGRATION_PASS" if raw.get("status") == "GPU_INTEGRATION_PASS" and linked else "GPU_INTEGRATION_FAILED"
    # --- SDK worker dispatch: the real SDK backend, compared with the same pipeline on the CPU --------------
    stage["dispatch"] = gpu09_dispatch()
    sdk_data = ev.data["sdk"] or {}
    stage["validation_kind"] = ["standalone_rapids", "sdk_worker"]
    stage["sdk"] = {"version": sdk_data.get("version"), "commit": sdk_data.get("commit"), "pin": sdk_data.get("pin"),
                    "commit_verified": (sdk_data.get("provenance") or {}).get("commit_verified")}
    stage["notebook_source_sha256"] = ev.data.get("notebook_source_sha256")
    stage["inputs"] = [{"name": i.get("name"), "sha256": i.get("sha256"), "rows": i.get("rows")} for i in ev.data.get("inputs", [])]
    stage["operations"] = [{"op": d["op"], "requested_backend": "rapids-worker-gpu", "actual_backend": d.get("backend"),
                            "status": d["status"], "same_as_cpu": d["status"] == "PASS"}
                           for d in stage["dispatch"] if d["op"] != "dispatch"]
    try:
        from atalla.engines import rapids as _sdk_rapids
        stage["worker_source_sha256"] = _sdk_rapids.worker_sha256()
    except Exception:
        stage["worker_source_sha256"] = None
    if any(d.get("status") == "FAILED" for d in stage["dispatch"]) and stage["status"] == "GPU_INTEGRATION_PASS":
        stage["status"] = "GPU_INTEGRATION_FAILED"
    gpu_collect_lock_files(gpu_dir)
    stage["files"] = [{"name": p.name, "sha256": sha256_file(p), "bytes": p.stat().st_size}
                      for p in sorted(gpu_dir.iterdir()) if p.is_file() and p.name != "rapids-integration.json"]
    (gpu_dir / "rapids-integration.json").write_text(json.dumps(sanitize(stage), indent=2))
    with zipfile.ZipFile(gpu_dir / "rapids-integration-evidence.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
        for name in ["rapids-integration.json", "gpu-results.json", "cpu-reference.json"] + ["lock-" + n for n in LOCK_FILES]:
            if (gpu_dir / name).is_file():
                bundle.write(gpu_dir / name, name)
    print("GPU stage:", stage["status"], stage.get("counts"), "| dispatch:", [(d["op"], d["status"], d.get("backend")) for d in stage["dispatch"]])
    return stage


def gpu09_dispatch():
    """Run filter + dedupe_exact through the SDK's RAPIDS worker and through the CPU; compare rejections."""
    try:
        from atalla.core import executor
        from atalla.engines import rapids as sdk_rapids
    except ImportError as error:
        return [{"op": "dispatch", "status": "SDK_WORKER_UNAVAILABLE", "reason": f"installed atalla-ai has no RAPIDS worker ({error.name})"}]
    spec = {"pipeline_id": "nb09-gpu-dispatch", "datasets": [{"id": "src", "path": DATA.name}],
            "nodes": [{"id": "load", "op": "load", "params": {"dataset": "src"}},
                      {"id": "dedupe", "op": "dedupe_exact", "params": {"columns": ["ticket_id", "category"]}},
                      {"id": "limit", "op": "filter", "params": {"column": "priority_score", "op": "lt", "value": 1000}}],
            "edges": [{"source": "load", "target": "dedupe"}, {"source": "dedupe", "target": "limit"}]}
    saved = {k: os.environ.get(k) for k in ("ATALLA_RAPIDS_PYTHON", "ATALLA_CPU_ONLY")}
    outcome = []
    try:
        runs = {}
        for label, preference in (("cpu", "cpu"), ("gpu", "gpu")):
            os.environ.pop("ATALLA_CPU_ONLY", None)
            if label == "gpu":
                os.environ["ATALLA_RAPIDS_PYTHON"] = rapids_python
            else:
                os.environ.pop("ATALLA_RAPIDS_PYTHON", None)
                os.environ["ATALLA_CPU_ONLY"] = "1"
            runs[label] = executor.execute({**spec, "engine": {"preference": preference, "allow_cpu_fallback": True}}, WORK)
        rejected = {}
        for label, run in runs.items():
            lines = (WORK / "runs" / run["run_id"] / "rejections.jsonl").read_text().splitlines()
            rejected[label] = sorted((r["node_id"], r["row_id"]) for r in map(json.loads, lines))
        steps = {m["node_id"]: m for m in runs["gpu"]["history"]}
        for node_id, op in (("dedupe", "dedupe_exact"), ("limit", "filter")):
            step = steps[node_id]
            on_gpu = step["backend"] == "rapids-worker-gpu"
            same = [r for r in rejected["gpu"] if r[0] == node_id] == [r for r in rejected["cpu"] if r[0] == node_id]
            outcome.append({"op": op, "backend": step["backend"], "status": "PASS" if on_gpu and same else ("FAILED" if on_gpu else "FALLBACK"),
                            "same_rejections_as_cpu": same, "fallback_reason": sanitize(step.get("fallback_reason")),
                            "rapids": sanitize(step.get("rapids")), "rows_out": step["rows_out"]})
    except Exception as error:
        outcome.append({"op": "dispatch", "status": "FAILED", "reason": sanitize(f"{type(error).__name__}: {error}")[:300]})
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return outcome


gpu_stage = gpu09_run()
