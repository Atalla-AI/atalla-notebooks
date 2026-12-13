LOCK_FILES = ("rapids-bootstrap.json", "requirements-hashed.txt", "requirements-resolved.txt", "constraints.txt", "resolution.json")  # notebook 09
LOCK_PATTERNS = ("rapids-bootstrap.json", "requirements-hashed.txt", "requirements-resolved.txt", "constraints*.txt", "resolution*.json")


def gpu_collect_lock_files(gpu_dir):
    """Copy the first cell's session records (<= 3 MiB each) next to the evidence so they can be downloaded.
    They describe THIS session's resolution; they are not a lock that works in other sessions."""
    copied = []
    source = Path(rapids_state["dir"]) if rapids_state.get("dir") else None
    if source is None or not source.is_dir():
        return copied
    for pattern in LOCK_PATTERNS:
        for item in sorted(source.glob(pattern)):
            if item.is_file() and not item.is_symlink() and item.stat().st_size <= 3 * 1024 * 1024:
                target = gpu_dir / ("lock-" + item.name)
                target.write_bytes(item.read_bytes())
                copied.append(target)
    return copied


# ---- shared helpers of the GPU stage cells (notebooks 10, 11, 12): evidence schema atalla.rapids-integration/2 ----
def gpu_new_stage(scope, kind):
    """A /2 evidence document. ``kind`` says what is being validated (see notebook 15 for how it is read)."""
    requested = rapids_state["status"] not in ("NOT_REQUESTED", "CPU_ONLY_MODE")
    sdk_data = ev.data["sdk"] or {}
    stage = {"schema": "atalla.rapids-integration/2", "notebook": NOTEBOOK, "validation_kind": kind, "scope": scope,
             "status": "GPU_NOT_RUN", "reason": None, "bootstrap_status": rapids_state["status"],
             "failure_code": rapids_state.get("failure_code"),
             "backend": {"requested": "gpu" if requested else "cpu", "actual": None},
             "sdk": {"version": sdk_data.get("version"), "commit": sdk_data.get("commit"), "pin": sdk_data.get("pin"),
                     "commit_verified": (sdk_data.get("provenance") or {}).get("commit_verified")},
             "cpu_evidence_sha256": sha256_file(OUT / "evidence.json") if (OUT / "evidence.json").is_file() else None,
             "notebook_source_sha256": ev.data.get("notebook_source_sha256"),
             "inputs": [{"name": i.get("name"), "sha256": i.get("sha256"), "rows": i.get("rows")} for i in ev.data.get("inputs", [])],
             "worker_source_sha256": None, "bootstrap": None, "checks": [], "operations": [], "files": []}
    if rapids_report is not None and Path(rapids_report).is_file():
        stage["bootstrap"] = {"sha256": sha256_file(rapids_report), "profile": RAPIDS_PROFILE, "lock": rapids_state.get("lock"),
                              "versions": rapids_state.get("versions"), "reused": rapids_state.get("reused"), "gpu": rapids_state.get("gpu"),
                              "tiers": rapids_state.get("tiers"), "plan": rapids_state.get("plan"),
                              "same_environment": rapids_state.get("same_environment"),
                              "pip_check_before": (rapids_state.get("baseline_pip_check") or {}).get("sha256"),
                              "pip_check_after": (rapids_state.get("after_pip_check") or {}).get("sha256")}
    return stage


def gpu_check(stage, name, condition, **observed):
    stage["checks"].append({"name": name, "passed": bool(condition), "observed": sanitize(observed) if observed else None})
    return bool(condition)


def gpu_worker_env():
    """Point the SDK at the worker interpreter for the duration of a stage: "current" (this notebook's own environment) after the
    native dependency cell, or the venv interpreter of notebook 09's first cell. Returns the saved values."""
    saved = {k: os.environ.get(k) for k in ("ATALLA_RAPIDS_PYTHON", "ATALLA_CPU_ONLY")}
    os.environ["ATALLA_RAPIDS_PYTHON"] = rapids_python
    os.environ.pop("ATALLA_CPU_ONLY", None)
    return saved


def gpu_restore_env(saved):
    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def gpu_finish(stage, extra_files=()):
    """Compute the status from the checks (never from 'no exception'), write the JSON and a ZIP, return the stage."""
    gpu_dir = OUT / "rapids-integration"
    gpu_dir.mkdir(parents=True, exist_ok=True)
    passed = sum(c["passed"] for c in stage["checks"])
    stage["counts"] = {"checks": len(stage["checks"]), "passed": passed, "failed": len(stage["checks"]) - passed}
    if stage["status"] == "GPU_NOT_RUN" and stage["checks"]:
        stage["status"] = "GPU_INTEGRATION_PASS" if passed == len(stage["checks"]) else "GPU_INTEGRATION_FAILED"
    if stage["status"] == "GPU_INTEGRATION_PASS" and any(op.get("actual_backend") not in ("rapids-worker-gpu", "cupy-gpu", "cuvs-gpu", "cudf-gpu", "rapids-diagnostic-gpu") for op in stage["operations"]):
        stage["status"] = "GPU_INTEGRATION_FAILED"  # something ran on the CPU: that is never a GPU pass
        stage["reason"] = "an operation did not run on the GPU"
    extra_files = list(extra_files) + gpu_collect_lock_files(gpu_dir)
    stage["files"] = [{"name": p.name, "sha256": sha256_file(p), "bytes": p.stat().st_size} for p in map(Path, extra_files)]
    target = gpu_dir / "rapids-integration.json"
    target.write_text(json.dumps(sanitize(stage), indent=2))
    with zipfile.ZipFile(gpu_dir / "rapids-integration-evidence.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.write(target, target.name)
        for item in map(Path, extra_files):
            bundle.write(item, item.name)
    print("GPU stage:", stage["status"], stage.get("counts"), "|", [(o["op"], o.get("actual_backend"), o["status"]) for o in stage["operations"]])
    return stage


def gpu_operation(stage, op, call, compare):
    """Run one SDK worker call; record requested/actual backend and whether it equals the CPU reference."""
    record = {"op": op, "requested_backend": "rapids-worker-gpu", "actual_backend": None, "status": "FAILED", "same_as_cpu": None}
    try:
        outcome, extra = call()
        record.update(actual_backend=extra["rapids"].get("backend") or "rapids-worker-gpu", rapids=sanitize(extra["rapids"]))
        record["same_as_cpu"] = bool(compare(outcome))
        record["status"] = "PASS" if record["same_as_cpu"] else "FAILED"
    except Exception as error:
        record.update(status="UNAVAILABLE" if type(error).__name__ == "EngineUnavailableError" else "FAILED",
                      reason=sanitize(f"{type(error).__name__}: {error}")[:300])
    stage["operations"].append(record)
    gpu_check(stage, f"{op}: GPU result equals the CPU reference", record["status"] == "PASS", status=record["status"], reason=record.get("reason"))
    return record
