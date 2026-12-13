# %% [markdown]
# # 13 - Atalla SDK end to end (CPU by default; optional explicit GPU phase)
#
# One versioned pipeline over synthetic tickets:
# load -> profile -> exact dedup -> normalize -> PII detect+mask -> validate -> export Parquet + JSONL
# -> SHA-256 manifest -> independent integrity re-check -> report.
#
# * Default (laptop or molab, no GPU needed): CPU path, status `CPU_ONLY` when every check passes.
# * `ATALLA_ENGINE=gpu` (molab only, explicit): additionally runs the SDK worker's CuPy dedupe step and reads the
#   **actual** backend recorded per step. Only an observed `rapids-worker-gpu` step (worker backend `cupy-gpu`) with results equal to the CPU
#   run can earn `GPU_VALIDATED`; a requested-but-unused or failed GPU is reported as such.
# * The manifest is not trusted to certify itself: outputs are hashed independently, hashes recorded
#   outside the manifest are compared, and a tamper test (including a rewritten manifest) must be caught.
# * Outputs for notebook 14 are written to `<output>/13-atalla-sdk-end-to-end/export/`.

# %%
NOTEBOOK = "13-atalla-sdk-end-to-end"

# @@PRELUDE@@

# %%
REQUESTED_ENGINE = os.environ.get("ATALLA_ENGINE", "cpu").lower()
if REQUESTED_ENGINE not in {"cpu", "gpu"}:
    raise SystemExit("ATALLA_ENGINE must be 'cpu' or 'gpu'")
if REQUESTED_ENGINE == "cpu":
    os.environ.setdefault("ATALLA_CPU_ONLY", "1")
ALLOW_SDK_INSTALL = False  # visible opt-in: set True to let this notebook add ONLY the verified atalla-ai release wheel (--no-deps) to this environment
OUTPUT_ROOT = resolve_output_root()
OUT, WORK = prepare_output(NOTEBOOK, OUTPUT_ROOT)
ev = Evidence(NOTEBOOK, f"end-to-end SDK pipeline; requested engine={REQUESTED_ENGINE}", OUT)
ev.set_backend(REQUESTED_ENGINE, "cpu", gpu=False)
atalla = require_sdk(ev, OUTPUT_ROOT, ALLOW_SDK_INSTALL)

import csv
import random

import polars as pl

from atalla import Dataset, Pipeline
from atalla.artifacts.manifest import verify_manifest
from atalla.exceptions import EngineUnavailableError, ExecutionError

# %% [markdown]
# ## Synthetic input (deterministic)

# %%
rng = random.Random(20261213)
syllables = ["ka", "lo", "mi", "ra", "te", "vu", "no", "si", "pe", "da", "fu", "ge"]
vocabulary = sorted({a + b + c for a in syllables for b in syllables for c in syllables[:6]})
rng.shuffle(vocabulary)
rows = []
for n in range(1, 301):
    rows.append({"ticket_id": n, "category": rng.choice(["billing", "technical", "account"]),
                 "customer_message": " ".join(rng.sample(vocabulary, 12)), "priority": rng.randint(1, 5)})
order = list(range(300))
rng.shuffle(order)
for i in order[:12]:
    rows[i]["customer_message"] += f" write to user{i}@example.org"
for i in order[12:20]:
    rows[i]["customer_message"] = "   "
for i in order[20:23]:
    rows[i]["customer_message"] = None
for i in order[23:27]:
    rows[i]["customer_message"] = "  " + rows[i]["customer_message"].replace(" ", "   ") + "  "
copies = [dict(rows[i]) for i in order[30:50]]
rows += copies  # exact duplicates of clean rows

SOURCE = WORK / "tickets.csv"
with open(SOURCE, "w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
ev.input("tickets.csv", SOURCE, rows=len(rows))


def tidy(value):
    return None if value is None else re.sub(r"[ \t\r\f\v]+", " ", value).strip()


unique, seen = [], set()
for r in rows:
    row_key = tuple(r.items())
    if row_key not in seen:
        seen.add(row_key)
        unique.append(r)
expected_exported = [r["ticket_id"] for r in unique if (tidy(r["customer_message"]) or "") != ""]
expected_duplicates = len(rows) - len(unique)
expected_invalid = len(unique) - len(expected_exported)
print(f"{len(rows)} input rows; expect {len(expected_exported)} exported, {expected_duplicates} duplicates, "
      f"{expected_invalid} invalid")


# %% [markdown]
# ## The pipeline (CPU)


# %%
def build_pipeline(workspace: Path, engine="cpu", fallback=False, pid="nb13-e2e"):
    return (Pipeline(engine=engine, allow_cpu_fallback=fallback, pipeline_id=pid)
            .load(Dataset.from_csv(workspace / "tickets.csv")).profile()
            .remove_duplicates().normalize_text(["customer_message"])
            .detect_pii(["customer_message"]).redact_pii(["customer_message"], mode="mask")
            .validate([{"column": "customer_message", "rule": "not_blank"}], on_fail="reject")
            .export("clean.parquet").export("clean.jsonl"))


def run_in(label, engine="cpu", fallback=False):
    workspace = WORK / label
    workspace.mkdir()
    shutil.copy(SOURCE, workspace / "tickets.csv")
    return workspace, build_pipeline(workspace, engine, fallback, f"nb13-{label}").execute(workspace)


cpu_run = ev.guarded("cpu pipeline", run_in, "cpu")
SPEC_HASH = None
if cpu_run:
    workspace, run_result = cpu_run
    spec_json = json.loads((workspace / run_result["manifest"]).read_text())["pipeline"]
    SPEC_HASH = sha256_bytes(canonical_json(spec_json))
    ev.check("pipeline spec is versioned", spec_json["schema_version"] == "1.0" and spec_json["pipeline_id"] == "nb13-cpu")
    frame = pl.read_parquet(workspace / "clean.parquet")
    lines = (workspace / "clean.jsonl").read_text(encoding="utf-8").splitlines()
    ev.check("exported ticket ids equal the independent reference, in order",
             frame["ticket_id"].to_list() == expected_exported, got=frame.height, expected=len(expected_exported))
    ev.check("Parquet and JSONL hold the same rows", [json.loads(x) for x in lines] == frame.to_dicts())
    ev.check("row accounting: input = exported + duplicates + invalid",
             len(rows) == frame.height + expected_duplicates + expected_invalid)
    ev.check("report counts match the reference",
             run_result["original_rows"] == len(rows) and run_result["duplicates_removed"] == expected_duplicates
             and run_result["rejected_by_reason"].get("exact_duplicate") == expected_duplicates)
    ev.check("e-mail addresses are masked in both outputs",
             not re.search(r"[\w.+-]+@example\.org", " ".join(frame["customer_message"]) + " ".join(lines)))
    ev.check("whitespace is normalized", all(m == tidy(m) for m in frame["customer_message"]))
    ev.check("every step ran on the CPU backend, as requested",
             {m["backend"] for m in run_result["history"]} <= {"polars-cpu"}, backends=run_result["backends"])
    ev.check("profile step reported the same duplicate count", list(run_result["profiles"].values())[0]["duplicate_rows"] == expected_duplicates)

# %% [markdown]
# ## Manifest integrity: independent hashes, recorded hashes, tamper detection


# %%
RECORDED = {}
if cpu_run:
    workspace, run_result = cpu_run
    manifest_file = workspace / run_result["manifest"]
    RECORDED = {a["path"]: sha256_file(workspace / a["path"]) for a in run_result["artifacts"]}  # taken outside the manifest
    ev.check("independent hashes match the manifest and the separately recorded hashes",
             independent_verify(manifest_file, workspace, RECORDED) == [])
    ev.check("SDK verify_manifest agrees", verify_manifest(manifest_file, workspace) == [])

    tamper = WORK / "tamper"
    shutil.copytree(workspace, tamper)
    victim = tamper / "clean.parquet"
    victim.write_bytes(victim.read_bytes() + b"\x00")
    t_manifest = tamper / run_result["manifest"]
    ev.check("tamper 1 (file changed): independent verifier detects it",
             any("mismatch" in p for p in independent_verify(t_manifest, tamper, RECORDED)))
    ev.check("tamper 1 (file changed): SDK verify_manifest detects it", verify_manifest(t_manifest, tamper) != [])
    forged = json.loads(t_manifest.read_text())
    for item in forged["artifacts"]:
        if item["path"] == "clean.parquet":
            item["sha256"], item["bytes"] = sha256_file(victim), victim.stat().st_size
    t_manifest.write_text(json.dumps(forged))
    ev.check("tamper 2 (file AND manifest rewritten): the manifest alone no longer objects",
             independent_verify(t_manifest, tamper) == [])
    ev.check("tamper 2: the separately recorded hashes still catch it",
             any("recorded hash mismatch" in p for p in independent_verify(t_manifest, tamper, RECORDED)))
    forged["artifacts"].append({"path": "../outside.txt", "sha256": "0" * 64, "bytes": 0})
    t_manifest.write_text(json.dumps(forged))
    ev.check("tamper 3 (path traversal entry): rejected by the independent verifier",
             "unsafe artifact path" in independent_verify(t_manifest, tamper))
    ev.data["extra"]["sdk_verify_manifest_rejects_traversal_entry"] = any(
        "outside" in p or "unsafe" in p for p in verify_manifest(t_manifest, tamper))

# %% [markdown]
# ## Backend selection: deliberate CPU fallback vs hard failure (no GPU needed)


# %%
def with_env(**changes):
    saved = {k: os.environ.get(k) for k in changes}
    for env_key, value in changes.items():
        if value is None:
            os.environ.pop(env_key, None)
        else:
            os.environ[env_key] = value
    return saved


def restore_env(saved):
    for env_key, value in saved.items():
        if value is None:
            os.environ.pop(env_key, None)
        else:
            os.environ[env_key] = value


saved = with_env(ATALLA_CPU_ONLY="1")
try:
    try:
        run_in("hardfail", engine="gpu", fallback=False)
        hard_failed = False
    except (EngineUnavailableError, ExecutionError) as error:  # the executor wraps engine errors
        hard_failed = "allow_cpu_fallback" in str(error) and "EngineUnavailableError" in f"{type(error).__name__}{error}"
        hard_failure_text = str(error)
    ev.check("engine=gpu without fallback fails loudly when no GPU is permitted", hard_failed)
    ev.note("Finding: with engine=gpu and no fallback even the 'load' step is refused (it has no GPU "
            "implementation), so a real pipeline needs allow_cpu_fallback=true or engine=auto.")
    fallback_run = ev.guarded("deliberate fallback", run_in, "fallback", "gpu", True)
finally:
    restore_env(saved)
if fallback_run:
    history = {m["op"]: m for m in fallback_run[1]["history"]}
    ev.check("allow_cpu_fallback=true completes on the CPU and records why",
             history["dedupe_exact"]["backend"] == "polars-cpu" and bool(history["dedupe_exact"]["fallback_reason"]),
             reason=history["dedupe_exact"]["fallback_reason"])
    ev.check("the fallback is also surfaced as a warning in the report", bool(fallback_run[1]["warnings"]))
    ev.check("fallback output equals the CPU output",
             pl.read_parquet(fallback_run[0] / "clean.parquet").equals(pl.read_parquet(cpu_run[0] / "clean.parquet")) if cpu_run else False)

# %% [markdown]
# ## Optional GPU phase (explicit `ATALLA_ENGINE=gpu`, molab only)

# %%
STATUS = "CPU_ONLY"
if REQUESTED_ENGINE == "gpu":
    gpu_hidden = os.environ.get("CUDA_VISIBLE_DEVICES") in {"", "-1"}
    ev.data["environment"]["gpu"] = ({"available": False, "reason": "CUDA_VISIBLE_DEVICES hides all GPUs; not probed"}
                                     if gpu_hidden else gpu_info())
    saved = with_env(ATALLA_CPU_ONLY=None, ATALLA_RAPIDS_PYTHON=rapids_python)  # the first cell's RAPIDS interpreter (None -> unset); an explicit CUDA_VISIBLE_DEVICES="" is still honored by the SDK
    try:
        gpu_run = ev.guarded("gpu pipeline", run_in, "gpu", "gpu", True)
    finally:
        restore_env(saved)
    if gpu_run and cpu_run:
        history = {m["op"]: m for m in gpu_run[1]["history"]}
        GPU_CAPABLE = {"dedupe_exact"}  # the SDK worker's CuPy-only path; filter/profile/aggregate need cuDF, which molab's environment cannot take
        step_records = []
        for step_op, step in history.items():
            requested = ("rapids-worker-gpu" if step_op in GPU_CAPABLE
                         else "polars-cpu (needs cuDF, not installable in this environment)" if step_op in {"filter", "profile", "aggregate"}
                         else "polars-cpu (no GPU implementation)")
            step_records.append({"op": step_op, "requested_backend": requested, "actual_backend": step["backend"],
                                 "worker_backend": (step.get("rapids") or {}).get("backend"),
                                 "same_interpreter": (step.get("rapids") or {}).get("same_interpreter"),
                                 "fallback_reason": step.get("fallback_reason"),
                                 "gpu_verified_fields": (step.get("rapids") or {}).get("gpu_verified_fields"),
                                 "cpu_only_fields": (step.get("rapids") or {}).get("cpu_only_fields"),
                                 "synchronized": (step.get("rapids") or {}).get("synchronized")})
        ev.data["extra"]["gpu_phase_steps"] = step_records
        ev.data["extra"]["gpu_phase_backends"] = {r["op"]: r["actual_backend"] for r in step_records}
        ev.data["extra"]["rapids_bootstrap"] = {"status": rapids_state["status"], "profile": RAPIDS_PROFILE, "tiers": rapids_state.get("tiers"),
                                                "failure_code": rapids_state.get("failure_code"), "lock": rapids_state.get("lock"),
                                                "plan": rapids_state.get("plan")}
        gpu_steps = [r for r in step_records if r["actual_backend"] == "rapids-worker-gpu"]
        wrongly_cpu = [r["op"] for r in step_records if r["requested_backend"] == "rapids-worker-gpu" and r["actual_backend"] != "rapids-worker-gpu"]
        same = pl.read_parquet(gpu_run[0] / "clean.parquet").equals(pl.read_parquet(cpu_run[0] / "clean.parquet"))
        if gpu_steps:
            ev.check("mixed pipeline: final Parquet equals the CPU run", same)
            ev.check("mixed pipeline: every GPU step carries synchronized worker evidence", all(r["synchronized"] for r in gpu_steps))
            ev.check("mixed pipeline: CPU-only steps are reported as CPU, never as GPU",
                     all(r["actual_backend"] == "polars-cpu" for r in step_records if r["requested_backend"].startswith("polars-cpu")))
            ev.check("mixed pipeline: every GPU-capable step ran on the GPU (a fallback is a failure here)", not wrongly_cpu, fell_back=wrongly_cpu)
            ev.check("mixed pipeline: the GPU dedupe step names the CuPy backend (cupy-gpu), not cuDF",
                     all(r["worker_backend"] == "cupy-gpu" for r in gpu_steps if r["op"] == "dedupe_exact"))
            ev.check("mixed pipeline: the worker ran in this notebook's own environment (no separate interpreter)",
                     all(r["same_interpreter"] is True for r in gpu_steps))
            ev.check("mixed pipeline: CPU steps that need cuDF say so",
                     all("cudf" in (r["fallback_reason"] or "").lower() for r in step_records if r["op"] in {"filter", "profile", "aggregate"}
                         and r["actual_backend"] == "polars-cpu" and r["op"] in history))
            ev.set_backend("gpu", "rapids-worker-gpu (" + ", ".join(r["op"] for r in gpu_steps) + "); other steps polars-cpu", gpu=True)
            STATUS = "GPU_VALIDATED"
        else:
            ev.set_backend("gpu", "polars-cpu", gpu=False)
            ev.note("GPU was requested but the SDK ran every step on the CPU: " + str(history["dedupe_exact"].get("fallback_reason")))
            STATUS = "GPU_UNAVAILABLE"
    else:
        STATUS = "GPU_UNAVAILABLE"
else:
    ev.skip("gpu phase", "ATALLA_ENGINE is not 'gpu'; this run validates the CPU path only")

# %% [markdown]
# ## Hand-off for notebook 14 and evidence

# %%
if cpu_run:
    workspace, run_result = cpu_run
    export_dir = safe_join(OUT, "export")
    if export_dir.exists():
        shutil.rmtree(export_dir)
    shutil.copytree(workspace, export_dir / "workspace")
    handoff = {
        "schema": "atalla.handoff/1", "notebook": NOTEBOOK, "created_utc": utc_now(),
        "manifest": run_result["manifest"], "manifest_sha256": sha256_file(export_dir / "workspace" / run_result["manifest"]),
        "pipeline_spec_sha256": SPEC_HASH, "sdk": {"version": ev.data["sdk"].get("version"), "commit": ev.data["sdk"].get("commit")},
        "artifacts": [{"path": a["path"], "kind": a["kind"], "rows": a["rows"], "bytes": a["bytes"],
                       "sha256": RECORDED[a["path"]]} for a in run_result["artifacts"]],
    }
    (export_dir / "handoff.json").write_text(json.dumps(handoff, indent=2, sort_keys=True) + "\n")
    ev.check("exported workspace verifies against the recorded hashes",
             independent_verify(export_dir / "workspace" / run_result["manifest"], export_dir / "workspace", RECORDED) == [])
    ev.artifact(export_dir / "handoff.json", "handoff")
    ev.artifact(export_dir / "workspace" / run_result["manifest"], "manifest")
    ev.artifact(export_dir / "workspace" / "runs" / run_result["run_id"] / "report.json", "report", ship=False)  # profile top_values hold dataset text
    ev.artifact(export_dir / "workspace" / "clean.jsonl", "dataset-jsonl", rows=len(expected_exported), ship=False)
    ev.data["extra"].update({"exported_rows": len(expected_exported), "manifest_sha256": handoff["manifest_sha256"]})
ev.limit("CPU run: synthetic data, pattern-based PII masking (not anonymization), no performance claim.")
ev.limit("In molab's environment the SDK worker has the CuPy-only dedupe_exact; filter, profile and aggregate need cuDF, which cannot be added without breaking declared pins, so they run on the CPU and are reported as such.")
ev.finalize(STATUS if not ev.failed_checks() else "FAILED")
ev.write()
print(ev.summary())
