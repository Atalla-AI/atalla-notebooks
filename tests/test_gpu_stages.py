"""Run the GPU stage cells of notebooks 10-12 against a FAKE worker interpreter (CPU, no GPU).

This proves the stage code: argument handling, evidence schema, status logic and the refusal to call an operation that
ran on the CPU a GPU pass. It validates nothing about real GPU behavior.
"""

import hashlib
import json
import os
import re
import stat
import sys
import types
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("atalla.engines.rapids")
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebook_src"

FAKE_WORKER = '''
import hashlib, json, sys
from pathlib import Path
sys.path[:0] = {paths!r}
import numpy as np
import polars as pl
from atalla.engines import rapids
MODE = {mode!r}
request = json.loads(Path(sys.argv[1]).read_text())
workdir = Path(sys.argv[3])
op, params = request["op"], request.get("params") or {{}}
response = {{"protocol": "atalla.rapids-worker/1", "worker_version": "fake", "request_id": request["request_id"], "status": "ok", "op": op,
            "backend": rapids.backend_for(op), "synchronized": True,
            "device": {{"name": "FAKE (test)", "compute_capability": "120", "driver_version": 13020, "runtime_version": 13020}}, "versions": {{}}, "seconds": 0.0}}
def out(df, name):
    df.write_parquet(workdir / name)
    response["output"] = {{"path": name, "sha256": hashlib.sha256((workdir / name).read_bytes()).hexdigest(), "rows": df.height}}
if "input" in request:
    response["input_sha256"] = request["input"]["sha256"]
    frame = pl.read_parquet(workdir / request["input"]["path"])
if op in ("dedupe_exact", "dedupe_exact_cupy"):
    keep = frame.with_columns((pl.int_range(pl.len()).over(frame.columns) == 0).alias("k"))["k"]
    if MODE == "wrong_dedupe":
        keep = pl.Series([True] * frame.height)
    out(pl.DataFrame({{"keep": keep}}), "mask.parquet")
elif op == "filter":
    out(pl.DataFrame({{"keep": frame[params["column"]] > params["value"]}}), "mask.parquet")
elif op == "aggregate":
    exprs = [(pl.len() if a["function"] == "count" else getattr(pl.col(a["column"]), a["function"])()).alias(a["alias"]) for a in params["aggregations"]]
    res = frame.group_by(params["group_by"], maintain_order=True).agg(exprs)
    out(res.with_columns([pl.col(c).cast(pl.Int64) for c in res.columns if c not in params["group_by"]]), "result.parquet")
elif op == "probe":
    response["result"] = {{"available": {{"cupy": True, "cudf": MODE == "with_cudf", "cuvs": True}}, "unavailable": {{}}}}
elif op.startswith("diag_"):
    col = params.get("column")
    if op in ("diag_cudf_polars", "diag_dask_cudf"):
        response["result"] = {{"counts": {{str(k): int(v) for k, v in frame.group_by(col).len().rows()}}}}
    elif op == "diag_rmm":
        response["result"] = {{"allocated_bytes": params["bytes"]}}
    elif op == "diag_cuml_kmeans":
        response["result"] = {{"cluster_sizes": [frame.height - 2, 1, 1][: params["clusters"]], "centers": [0.0] * params["clusters"]}}
    elif op == "diag_cugraph_pagerank":
        response["result"] = {{"vertices": len(set(frame["src"].to_list()) | set(frame["dst"].to_list())), "mass": 1.0}}
    if MODE == "diag_broken" and op == "diag_rmm":
        response["result"] = {{"allocated_bytes": 1}}
elif op == "jaccard_pairs":
    sets = {{r: set(h) for r, h in frame.group_by("row").agg(pl.col("h")).iter_rows()}}
    res = []
    for a in sorted(sets):
        for b in sorted(sets):
            if a < b:
                s = len(sets[a] & sets[b]); u = len(sets[a]) + len(sets[b]) - s
                if s * params["threshold_den"] >= params["threshold_num"] * u:
                    res.append((a, b, s, u))
    out(pl.DataFrame(res, schema=["i", "j", "shared", "union"], orient="row"), "result.parquet")
elif op == "cuvs_search":
    q = pl.read_parquet(workdir / request["input2"]["path"])
    names = [f"v{{n}}" for n in range(params["dimensions"])]
    base, qs = frame.select(names).to_numpy().astype("float64"), q.select(names).to_numpy().astype("float64")
    d = rapids._reference_scores(base, qs, params["metric"])
    order = np.argsort(d if params["metric"] == "sqeuclidean" else -d, axis=1, kind="stable")[:, : params["k"]]
    out(pl.DataFrame({{"q": np.repeat(np.arange(len(qs)), params["k"]), "rank": np.tile(np.arange(params["k"]), len(qs)),
                      "neighbor": order.ravel(), "distance": np.take_along_axis(d, order, axis=1).ravel()}}), "result.parquet")
Path(sys.argv[2]).write_text(json.dumps(response))
'''


def fake_python(tmp_path, mode="ok"):
    """An executable that stands in for the RAPIDS interpreter: `fakepy -I <worker> req resp work` runs the fake worker."""
    worker = tmp_path / f"fake_worker_{mode}.py"
    worker.write_text(FAKE_WORKER.format(paths=[p for p in sys.path if p], mode=mode))
    launcher = tmp_path / f"fakepy_{mode}"
    launcher.write_text(f'#!/bin/sh\nshift 2\nexec "{sys.executable}" "{worker}" "$@"\n')
    launcher.chmod(launcher.stat().st_mode | stat.S_IEXEC)
    return launcher


class Evidence:
    def __init__(self, status="PASS"):
        self.data = {"status": status, "sdk": {"version": "test", "commit": None, "pin": "x", "provenance": {}}}


def stage_namespace(tmp_path, launcher, body):
    common = (SRC / "gpu_stage_common.py").read_text()
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    (out / "evidence.json").write_text("{}")
    from atalla.engines import rapids

    namespace = {"os": os, "json": json, "zipfile": zipfile, "Path": Path, "OUT": out, "NOTEBOOK": "test-notebook", "ev": Evidence(),
                 "sha256_file": lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(), "sanitize": lambda v: json.loads(json.dumps(v, default=str)),
                 "rapids_state": {"status": "READY", "lock": None, "versions": None, "reused": False, "gpu": None},
                 "rapids_python": str(launcher), "rapids_report": None, "RAPIDS_PROFILE": "test", **body}
    return namespace, common


def run_stage(stage_file, tmp_path, monkeypatch, body, mode="ok"):
    monkeypatch.delenv("ATALLA_CPU_ONLY", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    launcher = fake_python(tmp_path, mode)
    namespace, common = stage_namespace(tmp_path, launcher, body)
    exec(compile(common + "\n" + (SRC / stage_file).read_text(), stage_file, "exec"), namespace)
    document = json.loads((tmp_path / "out" / "rapids-integration" / "rapids-integration.json").read_text())
    assert document == json.loads(json.dumps(document))
    return namespace["gpu_stage"], document


TEXTS = ["the quick brown fox jumps over the lazy dog", "the quick brown fox jumps over the lazy dog again",
         "alpha beta gamma delta epsilon zeta eta theta", None, "", "completely unrelated sentence about nothing at all"] * 3


def test_stage_10_passes_on_matching_results_and_labels_the_backends(tmp_path, monkeypatch):
    stage, doc = run_stage("gpu_stage_10.py", tmp_path, monkeypatch, {"texts": TEXTS})
    assert doc["schema"] == "atalla.rapids-integration/2" and doc["status"] == "GPU_INTEGRATION_PASS", doc
    ops = {o["op"]: o for o in doc["operations"]}
    assert ops["dedupe_exact_cupy"]["actual_backend"] == "cupy-gpu" and ops["jaccard_pairs"]["actual_backend"] == "cupy-gpu"
    assert all(o["same_as_cpu"] for o in ops.values()) and doc["worker_source_sha256"]


def test_stage_10_a_wrong_gpu_result_fails_instead_of_passing(tmp_path, monkeypatch):
    stage, doc = run_stage("gpu_stage_10.py", tmp_path, monkeypatch, {"texts": TEXTS}, mode="wrong_dedupe")
    assert doc["status"] == "GPU_INTEGRATION_FAILED"
    assert [o["status"] for o in doc["operations"] if o["op"] == "dedupe_exact_cupy"] == ["FAILED"]


def test_stage_is_not_run_when_the_cpu_checks_did_not_pass_or_no_interpreter(tmp_path, monkeypatch):
    namespace, common = stage_namespace(tmp_path, fake_python(tmp_path), {"texts": TEXTS})
    namespace["ev"] = Evidence("FAILED")
    exec(compile(common + "\n" + (SRC / "gpu_stage_10.py").read_text(), "s", "exec"), namespace)
    assert namespace["gpu_stage"]["status"] == "GPU_NOT_RUN" and namespace["gpu_stage"]["operations"] == []
    namespace2, common = stage_namespace(tmp_path, fake_python(tmp_path), {"texts": TEXTS})
    namespace2["rapids_python"] = None
    namespace2["rapids_state"] = {"status": "CPU_ONLY_MODE", "reason": "no gpu"}
    exec(compile(common + "\n" + (SRC / "gpu_stage_10.py").read_text(), "s", "exec"), namespace2)
    assert namespace2["gpu_stage"]["status"] == "GPU_NOT_RUN" and namespace2["gpu_stage"]["reason"] == "no gpu"


def test_stage_11_checks_cuvs_against_the_reference(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    gen = np.random.default_rng(3)
    vectors = gen.normal(size=(80, 8)).astype("float32")
    vectors[10], vectors[11] = vectors[3], vectors[3]
    stage, doc = run_stage("gpu_stage_11.py", tmp_path, monkeypatch, {"np": np, "base_list": vectors.tolist(), "K": 5})
    assert doc["status"] == "GPU_INTEGRATION_PASS" and doc["validation_kind"] == "cuvs", doc
    assert doc["operations"][0]["actual_backend"] == "cuvs-gpu" and doc["recall_at_k"] >= 0.99


def test_stage_12_exact_dedupe_matches_the_cpu_result(tmp_path, monkeypatch):
    rows = [{"ticket_id": i, "instruction": f" Q{i % 4} ", "response": f"A{i % 3}"} for i in range(30)]
    tidy = lambda v: v.strip() if v is not None else None
    from atalla.transforms import tabular
    import polars as pl

    frame = pl.DataFrame({"ticket_id": [r["ticket_id"] for r in rows], "instruction": [tidy(r["instruction"]) for r in rows],
                          "response": [tidy(r["response"]) for r in rows]})
    expected = tabular.dedupe_exact(frame, ["instruction", "response"])[1].height
    stage, doc = run_stage("gpu_stage_12.py", tmp_path, monkeypatch, {"rows": rows, "tidy": tidy, "expected_duplicates": expected})
    assert doc["status"] == "GPU_INTEGRATION_PASS" and doc["operations"][0]["actual_backend"] == "cupy-gpu", doc


def test_the_stage_files_have_no_dangerous_constructs():
    for name in ("gpu_stage_common.py", "gpu_stage_10.py", "gpu_stage_11.py", "gpu_stage_12.py"):
        text = (SRC / name).read_text()
        assert not re.search(r"\bsubprocess\b|os\.system|pip install|\binput\(", text), name


def test_stage_16_probes_components_and_runs_the_cupy_smoke_operations(tmp_path, monkeypatch):
    stage, doc = run_stage("gpu_stage_16.py", tmp_path, monkeypatch, {})
    assert doc["status"] == "GPU_INTEGRATION_PASS" and doc["validation_kind"] == "diagnostic", doc
    assert {o["op"]: o["actual_backend"] for o in doc["operations"]} == {"dedupe_exact_cupy": "cupy-gpu", "jaccard_pairs": "cupy-gpu"}
    assert doc["capabilities"]["available"] == {"cupy": True, "cudf": False, "cuvs": True}
    assert {n["op"] for n in doc["not_run"]} == {"filter", "profile", "aggregate"} and all("cudf" in n["reason"] for n in doc["not_run"])
    assert "dry_run_plans" not in doc  # the resolver dry run is opt-in
    stage, doc = run_stage("gpu_stage_16.py", tmp_path / "bad", monkeypatch, {}, mode="wrong_dedupe") if (tmp_path / "bad").mkdir() is None else (None, None)
    assert doc["status"] == "GPU_INTEGRATION_FAILED"


def test_stage_18_records_timings_only_for_results_that_match_the_cpu(tmp_path, monkeypatch):
    import polars as pl
    import statistics
    import time

    from atalla.transforms import tabular

    frame = pl.DataFrame({"key": [i % 40 for i in range(400)], "grp": [i % 4 for i in range(400)], "value": [(i * 7) % 21 - 10 for i in range(400)]})
    aggs = [{"function": "count"}, {"function": "sum", "column": "value"}, {"function": "max", "column": "value"}]
    cpu = {"filter": tabular.filter_rows(frame, "value", "gt", 0), "dedupe_exact": tabular.dedupe_exact(frame, ["key"]),
           "aggregate": tabular.aggregate(frame, ["grp"], aggs)}
    summarize = lambda s: {"median_s": statistics.median(s), "p95_s": max(s), "min_s": min(s), "runs": len(s)}
    body = {"BENCH_ROWS": 400, "BENCH_REPS": 3, "cpu_timings": {k: summarize([0.1, 0.1, 0.1]) for k in cpu}, "cpu_results": cpu, "bench_frame": frame,
            "BENCH_AGGREGATIONS": aggs, "summarize": summarize, "time": time, "statistics": statistics, "ev": Evidence("CPU_ONLY")}
    stage, doc = run_stage("gpu_stage_18.py", tmp_path, monkeypatch, body)
    assert doc["status"] == "GPU_INTEGRATION_PASS" and doc["validation_kind"] == "benchmark", doc
    timings = doc["benchmark"]["gpu_end_to_end"]
    assert set(timings) == {"dedupe_exact_cupy"} and {n["op"] for n in doc["not_run"]} == {"filter", "aggregate"}
    assert all(v["result_equals_cpu"] and v["runs"] == 3 for v in timings.values())
    assert set(timings) == {"dedupe_exact_cupy"} and all(v["result_equals_cpu"] and v["runs"] == 3 for v in timings.values())
    assert "faster" not in json.dumps(doc).lower() and "speedup" not in json.dumps(doc["benchmark"]).lower().replace("no speed claim", "")


def test_session_lock_files_travel_with_the_evidence_even_when_nothing_ran(tmp_path, monkeypatch):
    session = tmp_path / "session"
    session.mkdir()
    for name in ("rapids-bootstrap.json", "requirements-hashed.txt", "constraints.txt"):
        (session / name).write_text(f"{name}\n")
    (session / "resolution.json").write_text("x" * (4 * 1024 * 1024))  # over the 3 MiB cap: not copied
    (session / "requirements-resolved.txt").symlink_to(session / "constraints.txt")  # symlinks are never followed
    namespace, common = stage_namespace(tmp_path, fake_python(tmp_path), {"texts": TEXTS})
    namespace["rapids_python"], namespace["rapids_state"] = None, {"status": "BLOCKED", "reason": "an earlier install failed", "dir": str(session)}
    exec(compile(common + "\n" + (SRC / "gpu_stage_10.py").read_text(), "s", "exec"), namespace)
    doc = json.loads((tmp_path / "out" / "rapids-integration" / "rapids-integration.json").read_text())
    assert doc["status"] == "GPU_NOT_RUN" and doc["reason"] == "an earlier install failed"
    assert sorted(f["name"] for f in doc["files"]) == ["lock-constraints.txt", "lock-rapids-bootstrap.json", "lock-requirements-hashed.txt"]
    with zipfile.ZipFile(tmp_path / "out" / "rapids-integration" / "rapids-integration-evidence.zip") as bundle:
        assert "lock-requirements-hashed.txt" in bundle.namelist() and "rapids-integration.json" in bundle.namelist()
