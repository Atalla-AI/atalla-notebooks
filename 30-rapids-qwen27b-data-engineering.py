# %% 01 — imports, paths and interpreter preflight
# Notebook 30: AI/LLM data engineering on one molab GPU: Atalla SDK + its built-in vLLM + NVIDIA RAPIDS 26.12 + Qwen3.5-27B (FP8), explained in Atalla Studio.
# Python 3.13. Paste each "# %%" block into its own molab cell and run top to bottom. No main(), no new environment.
# Only synthetic data is used. No token belongs in any cell.
import csv
import hashlib
import json
import random
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from importlib import metadata
from pathlib import Path

import marimo as mo

MIN_SDK = "0.1.0a21"   # the first SDK whose allowlist names the 27B model
MODEL = "Qwen/Qwen3.5-27B-FP8"
HOME = Path("/marimo/atalla-nb30")
DATA = HOME / "data"
EXPORTS = HOME / "evidence"
CLOUD = Path("/marimo/atalla-cloud/workspace")
for _folder in (DATA, EXPORTS, CLOUD):
    _folder.mkdir(parents=True, exist_ok=True)


def save_json(name, value):
    (EXPORTS / name).write_text(json.dumps(value, indent=1, default=str))


def installed(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def shell(*command, timeout=120):
    return subprocess.run(list(command), capture_output=True, text=True, timeout=timeout).stdout.strip()


if sys.version_info[:2] != (3, 13) or not installed("atalla-ai"):
    raise RuntimeError("Need molab Python 3.13 with atalla-ai installed (add it to the notebook's packages).")
SDK = installed("atalla-ai")
from atalla.inference import models as _models
if MODEL not in _models.allowed_models():
    raise RuntimeError(f"atalla-ai {SDK} does not list {MODEL} (needs {MIN_SDK} or newer). Nothing was loaded; the notebook will not substitute another model.")
preflight = {
    "python": sys.version.split()[0], "atalla-ai": installed("atalla-ai"), "vllm": installed("vllm"), "torch": installed("torch"),
    "gpu": shell("nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total,memory.used", "--format=csv,noheader"),
    "pip_check": shell(sys.executable, "-m", "pip", "--disable-pip-version-check", "--no-cache-dir", "check"),
}
save_json("preflight.json", preflight)
preflight

# %% 02 — trusted RAPIDS overlay and the SM120 vLLM build
from atalla.runtime import molab_setup

_candidates = [None, "/marimo/atalla-rapids-26.12-d22", *map(str, sorted(Path("/marimo/atalla-nb28-recovery").glob("overlay-*"))),
               *map(str, sorted(Path("/marimo/atalla-nb26-manual/rapids-recovery").glob("overlay-*")))]
rapids_env = next((s for s in (molab_setup.status(c) for c in _candidates) if s["state"] == "READY"), None)
if rapids_env is None:
    _job = molab_setup.start()
    mo.stop(True, mo.md(f"RAPIDS setup is **{_job['state']}** (a detached installer). Wait until it is READY, then rerun this cell."))
mo.stop(installed("vllm") != "0.25.1+atalla.sm120.1", mo.md(
    "The Atalla SM120 vLLM build is not installed. Run notebook 26, cell 10 (hash-verified install), then rerun this cell."))
mo.md(f"RAPIDS overlay **READY**: `{rapids_env['overlay']}` · extras: {rapids_env.get('extras')} · vLLM `{installed('vllm')}`")

# %% 03 — persistent GPU session: the cuDF/cuML/cuVS/CuPy data worker stays resident
from atalla.session import GpuSession, SessionError

session = GpuSession.start(overlay=rapids_env["overlay"], extras=rapids_env.get("extras") or [],
                           data_folders=[DATA, CLOUD], model_fraction=0.5, data_gib=30.0)   # 27B-FP8 weights are 31 GB: the model share is the maximum the session allows
_state = session.status()
if _state["state"] not in ("READY", "BUSY") or _state["data"]["backend"] != "rapids":
    raise RuntimeError(f"The session is not a ready RAPIDS session: {_state['state']}")
{"state": _state["state"], "session_id": _state["session_id"], "data_worker": _state["data"], "budget_mib": _state["budget"]}

# %% 04 — every RAPIDS library exercised on the GPU against a CPU reference
from atalla.engines import gpu_suite, rapids

_suite_file = EXPORTS / "gpu-analytics-suite.json"
if _suite_file.is_file():
    suite = json.loads(_suite_file.read_text())
else:
    _worker = rapids.RapidsWorker(python=sys.executable, overlay=rapids_env["overlay"],
                                  extra_overlays=tuple(rapids_env.get("extras") or ()), timeout=600)
    _report = gpu_suite.run_suite(_worker, rows=20_000, seed=42, run_id="nb30-suite", source="IMPORTED_NOTEBOOK_EVIDENCE", sdk_version=SDK)
    suite = json.loads(_report.model_dump_json(by_alias=True))
    gpu_suite.validate_report(suite)
    _suite_file.write_text(json.dumps(suite, indent=1))
mo.vstack([mo.md(f"**RAPIDS component suite:** {suite['summary']}"),
           mo.ui.table([{"library": o["library"], "operation": o["operation"], "status": o["status"], "seconds": o["seconds"],
                         "error": o["error_code"]} for o in suite["operations"]], selection=None, page_size=15)])

# %% 05 — synthetic support-sales data (20,000 rows, 500 exact duplicates) and a region dimension
REGIONS = ("north", "south", "east", "west", "central")
PRODUCTS = ("atlas", "beacon", "comet", "delta")
ISSUES = {"billing": ("invoice total looks wrong", "was charged twice this month", "refund has not arrived"),
          "shipping": ("parcel is late", "tracking page shows no update", "box arrived damaged"),
          "account": ("cannot sign in", "password reset link expired", "need to change the account owner"),
          "product": ("app crashes on startup", "export button does nothing", "dashboard loads slowly")}


def make_rows(rows=20_000, duplicates=500, seed=42):
    rng = random.Random(seed)
    start = datetime(2026, 11, 1, tzinfo=timezone.utc)
    out = []
    for n in range(rows - duplicates):
        category = rng.choice(sorted(ISSUES))
        product = rng.choice(PRODUCTS)
        review = rng.random() < 0.02
        text = f"{rng.choice(ISSUES[category])} for {product}" + (" SYNTHETIC-REVIEW-CASE" if review else "")
        out.append({"ticket_id": f"T{n:06d}", "created_at": (start + timedelta(minutes=rng.randrange(60 * 24 * 14))).isoformat(),
                    "region": "" if rng.random() < 0.01 else rng.choice(REGIONS), "product": product, "category": category,
                    "revenue_cents": rng.randrange(500, 250_000), "text": "" if rng.random() < 0.005 else text,
                    "needs_review": int(review)})
    out += [dict(rng.choice(out)) for _i in range(duplicates)]
    rng.shuffle(out)
    return out


def write_csv(path, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


records = make_rows()
write_csv(DATA / "support_sales.csv", records)
write_csv(DATA / "regions.csv", [{"region": r, "territory": "coastal" if r in ("east", "west") else "inland"} for r in REGIONS])
with open(DATA / "kb.jsonl", "w") as _handle:
    for _category, _issues in sorted(ISSUES.items()):
        for _n, _issue in enumerate(_issues):
            _handle.write(json.dumps({"doc_id": f"{_category}-{_n}", "category": _category,
                                      "body": f"Help article about {_category}. When a customer says {_issue}, confirm the details, "
                                              f"check the {_category} record, explain the next step and follow up within one day."}) + "\n")
mo.md(f"**{len(records):,}** synthetic rows written to `{DATA}`.")

# %% 06 — cuDF data engineering: load, deduplicate, filter, join and aggregate, all kept in VRAM
def ensure(name, make):
    """A rerun reuses the object already on the GPU instead of computing it again."""
    return next((o for o in session.objects() if o.name == name), None) or make()


sales_raw = ensure("sales_raw", lambda: session.data.load(DATA / "support_sales.csv", name="sales_raw"))
sales_clean = ensure("sales_clean", lambda: session.data.deduplicate(sales_raw, name="sales_clean"))
regions_dim = ensure("regions_dim", lambda: session.data.load(DATA / "regions.csv", name="regions_dim"))
knowledge = ensure("kb", lambda: session.data.load(DATA / "kb.jsonl", name="kb"))
high_value = ensure("high_value_sales", lambda: session.data.filter(sales_clean, column="revenue_cents", op=">=", value=100_000,
                                                                    name="high_value_sales"))
sales_joined = ensure("sales_with_territory", lambda: session.data.join(sales_clean, regions_dim, on="region", how="left",
                                                                        name="sales_with_territory"))
revenue_by_region = ensure("revenue_by_region", lambda: session.data.aggregate(
    sales_clean, group_by=["region"], metrics={"revenue_cents": "sum"}, name="revenue_by_region"))
revenue_by_day = ensure("revenue_by_day", lambda: session.data.aggregate(
    sales_clean, group_by=["created_at:day"], metrics={"revenue_cents": "sum"}, name="revenue_by_day"))
revenue_by_territory = ensure("revenue_by_territory", lambda: session.data.aggregate(
    sales_joined, group_by=["territory"], metrics={"revenue_cents": "sum"}, name="revenue_by_territory"))
quality = session.data.profile(sales_raw)
region_rows = session.data.sample(revenue_by_region, 20)["rows"]
day_rows = session.data.sample(revenue_by_day, 20)["rows"]
territory_rows = session.data.sample(revenue_by_territory, 20)["rows"]
[sales_raw, sales_clean, high_value, sales_joined, revenue_by_region, revenue_by_day, revenue_by_territory]

# %% 07 — independent plain-Python check of every GPU figure
unique_records = list({tuple(r.values()): r for r in records}.values())
reference = {"rows": len(records), "unique_rows": len(unique_records), "duplicates": len(records) - len(unique_records),
             "high_value_rows": sum(r["revenue_cents"] >= 100_000 for r in unique_records),
             "null_region": sum(r["region"] == "" for r in records), "by_region": {}, "by_day": {}, "by_territory": {}}
for _r in unique_records:
    for _key, _value in (("by_region", _r["region"] or "(missing)"), ("by_day", _r["created_at"][:10]),
                         ("by_territory", "coastal" if _r["region"] in ("east", "west") else "inland" if _r["region"] else "(missing)")):
        reference[_key][_value] = reference[_key].get(_value, 0) + _r["revenue_cents"]
gpu_checks = {
    "rows": sales_raw.rows_count == reference["rows"],
    "unique_rows": sales_clean.rows_count == reference["unique_rows"],
    "duplicates": quality["duplicate_rows"] == reference["duplicates"],
    "missing_region": quality["columns"]["region"]["missing"] == reference["null_region"],
    "filter_rows": high_value.rows_count == reference["high_value_rows"],
    "left_join_keeps_rows": sales_joined.rows_count == reference["unique_rows"],
    "by_region": {r["region"]: r["revenue_cents_sum"] for r in region_rows} == reference["by_region"],
    "by_day": {r["created_at_day"]: r["revenue_cents_sum"] for r in day_rows} == reference["by_day"],
    "by_territory": {r["territory"] or "(missing)": r["revenue_cents_sum"] for r in territory_rows} == reference["by_territory"],
}
save_json("gpu-checks.json", {"checks": gpu_checks, "reference": reference, "quality": quality})
if not all(gpu_checks.values()):
    raise RuntimeError(f"GPU and CPU reference disagree: {gpu_checks}")
mo.md(f"**{sum(gpu_checks.values())}/{len(gpu_checks)} GPU results equal the plain-Python reference.** {gpu_checks}")

# %% 08 — cuML classifier and cuVS vector index, retained in VRAM
classifier = ensure("category_model", lambda: session.data.train_classifier(sales_clean, "text", "category", name="category_model"))
kb_index = ensure("kb_index", lambda: session.data.vector_index(knowledge, "body", name="kb_index"))
_queries = {"customer was charged twice": "billing", "parcel is late and tracking shows no update": "shipping",
            "cannot sign in to the account": "account", "export button does nothing": "product"}
retrieval = {q: session.data.search(kb_index, q, 3)["hits"] for q in _queries}
retrieval_top1 = sum(retrieval[q][0]["category"] == want for q, want in _queries.items())
predicted = session.data.predict(classifier, ["was charged twice this month", "parcel is late"])["labels"]
ml_report = {"classifier": classifier.info, "index": kb_index.info, "retrieval_top1": f"{retrieval_top1}/{len(_queries)}",
             "predictions": predicted, "note": "templated synthetic text: a correctness check, not real-world accuracy"}
save_json("ml.json", ml_report)
ml_report

# %% 09 — Atalla CPU SDK tools: Dataset, Pipeline and quality assessment
import shutil
import uuid

from atalla import Dataset, Pipeline
from atalla.quality.assess import assess

_workspace = HOME / ("cpu-" + uuid.uuid4().hex[:8])
(_workspace / "exports").mkdir(parents=True)
shutil.copy(DATA / "support_sales.csv", _workspace / "support_sales.csv")
shutil.copy(DATA / "kb.jsonl", _workspace / "kb.jsonl")
_started = time.perf_counter()
(Pipeline(pipeline_id="support-clean").load(Dataset.from_csv(_workspace / "support_sales.csv")).profile()
 .remove_duplicates().export("exports/clean.parquet").execute(_workspace))
(Pipeline(pipeline_id="support-rag").load(Dataset.from_jsonl(_workspace / "kb.jsonl"))
 .rag_chunk("body", id_column="doc_id", max_words=40, overlap=5, metadata=["category"])
 .export("exports/rag.parquet").execute(_workspace))
cpu_report = {
    "seconds": round(time.perf_counter() - _started, 3),
    "clean_rows": Dataset.from_parquet(_workspace / "exports/clean.parquet").to_polars().height,
    "rag_chunks": Dataset.from_parquet(_workspace / "exports/rag.parquet").to_polars().height,
    "quality": assess(_workspace / "support_sales.csv", None, "text"),
}
if cpu_report["clean_rows"] != sales_clean.rows_count:
    raise RuntimeError("The CPU pipeline and the GPU de-duplication disagree.")
save_json("cpu-sdk.json", cpu_report)
mo.md(f"**CPU SDK:** {cpu_report['clean_rows']:,} clean rows (equal to the GPU) · {cpu_report['rag_chunks']} RAG chunks · {cpu_report['seconds']} s")

# %% 10 — load Qwen3.5-27B-FP8 into VRAM beside the RAPIDS data (one load, reused afterwards; the first load downloads about 31 GB)
loaded = session.model.load(MODEL)
_status = session.status()
if (_status.get("model") or {}).get("model_id") != MODEL:
    raise RuntimeError("Qwen is not the loaded model.")
model_report = {"model": loaded["model_id"], "load_s": loaded.get("load_s"), "reused": bool(loaded.get("already_loaded")),
                "model_loads": _status["model_loads"], "gpu": _status["gpu"], "data_worker": _status["data"]}
save_json("model.json", model_report)
model_report

# %% 11 — put the measured operations themselves on the GPU, so Qwen can describe them in Studio
_library = {"load": "cuDF", "deduplicate": "cuDF", "filter": "cuDF", "join": "cuDF", "aggregate": "cuDF", "profile": "cuDF",
            "sample": "cuDF", "train_classifier": "cuML", "predict": "cuML", "vector_index": "cuML TF-IDF + cuVS",
            "search": "cuVS", "release": "RMM", "checkpoint": "cuDF", "model_load": "Atalla vLLM + Qwen"}
_log_file = DATA / f"atalla_ops_log-{session.status()['session_id']}.jsonl"
if not _log_file.is_file():
    with open(_log_file, "w") as _handle:
        for _step, _job in enumerate(session.status()["jobs"], 1):
            _handle.write(json.dumps({"step": _step, "operation": _job["job"], "library": _library.get(_job["job"], "Atalla"),
                                      "seconds": _job["seconds"], "gpu_peak_mib": _job["gpu_peak_mib"] or 0}) + "\n")

_passed = ", ".join(sorted({o["library"] for o in suite["operations"] if o["status"] == "PASS"}))
_blocked = ", ".join(f"{o['library']} ({o['error_code']})" for o in suite["operations"] if o["status"] != "PASS") or "none"
_top_region = max(reference["by_region"].items(), key=lambda item: item[1])
guide = [
    ("overview", f"Overview of the RAPIDS and Atalla AI data engineering operations in this session: cuDF loaded, de-duplicated, "
                 f"filtered, joined and aggregated support sales data on the GPU; cuML trained a text classifier; cuVS indexed a help "
                 f"knowledge base; Atalla AI kept the datasets, the classifier and the indexes resident in VRAM beside the {MODEL} model."),
    ("atalla", "Atalla AI SDK data engineering: GpuSession starts a supervisor with a separate RAPIDS data worker and a vLLM model "
               "worker. Objects are addressed by handles, transforms create new objects, memory is admitted against a budget, and "
               "Atalla Studio reaches the session through an encrypted relay with typed operations only."),
    ("ingestion", f"cuDF ingestion and data quality: RAPIDS cuDF read {reference['rows']} rows of support sales CSV into GPU memory and "
                  f"profiled missing values; {reference['null_region']} rows have a missing region."),
    ("deduplication", f"cuDF de-duplication: {reference['duplicates']} exact duplicate rows were removed, leaving "
                      f"{reference['unique_rows']} unique rows, the same count as the Atalla CPU pipeline."),
    ("transforms", f"cuDF filter, join and group-by: {reference['high_value_rows']} rows have revenue_cents of at least 100000; a left "
                   f"join added the territory dimension; the top region by revenue_cents is {_top_region[0]} with {_top_region[1]}."),
    ("cuml", f"cuML machine learning: a TF-IDF and logistic regression classifier for ticket category, test accuracy "
             f"{classifier.info['test_accuracy']} against a majority baseline of {classifier.info['majority_baseline']} on templated "
             f"synthetic text."),
    ("cuvs", f"cuVS vector search: exact nearest neighbour index over {kb_index.info['vectors']} help articles with "
             f"{kb_index.info['dimensions']} TF-IDF dimensions; top result category was right for {ml_report['retrieval_top1']} queries."),
    ("rapids_suite", f"RAPIDS library verification on this GPU, each compared with a CPU reference. Passed: {_passed}. Not passed: "
                     f"{_blocked}. Dask-cuDF, cuDF-Polars, cuGraph, CuPy, RMM and cuCIM ran in a short-lived worker and then freed memory."),
]
with open(DATA / "atalla_ops_guide.jsonl", "w") as _handle:
    for _topic, _body in guide:
        _handle.write(json.dumps({"topic": _topic, "body": _body}) + "\n")

# these three objects are rebuilt on a rerun so that they always describe the current run
for _old in session.objects():
    if _old.name in ("atalla_ops_log", "atalla_ops_guide", "atalla_ops_index"):
        session.data.release(_old)
ops_log = session.data.load(_log_file, name="atalla_ops_log")
ops_guide = session.data.load(DATA / "atalla_ops_guide.jsonl", name="atalla_ops_guide")
ops_index = session.data.vector_index(ops_guide, "body", name="atalla_ops_index")
mo.vstack([mo.md(f"Operations log ({ops_log.rows_count} measured jobs), guide and cuVS index are on the GPU."),
           mo.ui.table(session.data.sample(ops_log, 20)["rows"], selection=None, page_size=20)])

# %% 12 — Qwen narrates the measured RAPIDS and Atalla AI operations
from atalla.session.assistant import unverified_numbers

_facts = "\n".join(f"- {_body}" for _topic, _body in guide)
_prompt = ("Describe the data engineering operations below to a data engineer. Use two short headed sections, RAPIDS and Atalla AI, "
           "with bullet points. Use only these facts, copy numbers exactly and add none.\n" + _facts)
narration = session.model.generate(_prompt, max_tokens=700, temperature=0.0)
narration_unverified = unverified_numbers(narration["text"], [{"facts": _facts}], _prompt)
mo.vstack([mo.md(narration["text"]),
           mo.md(f"_finish: {narration['finish_reason']} · {narration['total_s']:.1f} s · figures not found in the facts: "
                 f"{narration_unverified or 'none'}_")])

# %% 13 — the same grounded "Ask" that Atalla Studio's GPU workspace calls
_questions = [
    ("Using the operations index, describe the RAPIDS and Atalla AI data engineering operations in this session.", [ops_guide]),
    ("Using the operations index, what did cuML and cuVS do in this session?", [ops_guide]),
    ("How many exact duplicate rows does sales_raw contain?", [sales_raw]),
    ("Rank the regions by total revenue_cents in sales_clean. Which region is first and with what total?", [sales_clean]),
]
grounded = []
for _question, _datasets in _questions:
    _answer = session.assistant.ask(_question, datasets=_datasets)
    grounded.append({"question": _question, "answer": _answer.answer, "tools": [c["tool"] for c in _answer.calls],
                     "objects": [c["object"] for c in _answer.calls], "refused": _answer.refused,
                     "unverified_numbers": _answer.unverified_numbers, "timing": _answer.timing})
save_json("grounded.json", {"narration": narration["text"], "results": grounded})
mo.vstack([mo.md(f"**Q:** {g['question']}\n\n{g['answer']}\n\n_tools: {g['tools']} · unverified figures: {g['unverified_numbers'] or 'none'}_")
           for g in grounded])

# %% 14 — charts from the GPU aggregates
import altair as alt
import polars as pl

_regions = pl.DataFrame(region_rows)
_days = pl.DataFrame(day_rows).sort("created_at_day")
_memory = pl.DataFrame([{"object": o.name, "MiB": o.bytes / 2**20} for o in session.objects()])
dashboard = mo.vstack([
    alt.Chart(_regions).mark_bar().encode(x=alt.X("region:N", sort="-y"), y="revenue_cents_sum:Q", tooltip=_regions.columns)
    .properties(title="Revenue (cents) by region", width=450),
    alt.Chart(_days).mark_line(point=True).encode(x="created_at_day:T", y="revenue_cents_sum:Q")
    .properties(title="Revenue (cents) by day", width=450),
    alt.Chart(_memory).mark_bar().encode(y=alt.Y("object:N", sort="-x"), x="MiB:Q").properties(title="GPU objects (MiB)", width=450),
])
dashboard

# %% 15 — Atalla Studio connect form (paste the Studio connect code here, never into a cell)
connect_code = mo.ui.text(kind="password", label="Atalla Studio connect code", full_width=True)
connect = mo.ui.run_button(label="Connect Studio")
mo.vstack([mo.md("Open https://atalla-ai-studio.web.app/app, sign in, press **Connect molab GPU**, copy the code, paste it below and press "
                 "**Connect Studio**. Then open **GPU workspace** and ask, for example:\n\n"
                 "- *Using the operations index, describe the RAPIDS and Atalla AI data engineering operations in this session.*\n"
                 "- *Using the operations index, what did cuML and cuVS do in this session?*\n"
                 "- *Which operation in atalla_ops_log took the most seconds?*\n\n"
                 "Tick a table to limit a question to it. The side **Assistant** panel chats with the same Qwen model and knows the session (model, GPU, "
                 "objects, job times), so it can describe the work; only **GPU workspace → Ask** computes figures from the data."),
           connect_code, connect])

# %% 16 — start the Studio relay worker when the button is pressed
from atalla.runtime import cloud_worker

if connect.value:
    mo.stop(not connect_code.value, mo.md("Paste the connect code first."))
    try:
        cloud_worker.start(connect_code.value)
    except cloud_worker.CloudError as _problem:
        mo.stop(True, mo.md(f"Not connected: {_problem}"))
mo.md(f"**Studio relay:** {cloud_worker.status()['state']}")

# %% 17 — residency check and downloadable evidence (nothing is unloaded)
_final = session.status()
summary = {
    "observed_at": datetime.now(timezone.utc).isoformat(), "sdk": SDK, "model": MODEL, "synthetic": True,
    "session_id": _final["session_id"], "state": _final["state"], "model_loads": _final["model_loads"], "gpu": _final["gpu"],
    "resident_objects": [{"name": o.name, "kind": o.kind, "rows": o.rows_count} for o in session.objects()],
    "rapids_suite": suite["summary"], "gpu_checks": gpu_checks, "ml": ml_report,
    "narration_unverified_numbers": narration_unverified, "grounded": grounded,
    "studio_relay": cloud_worker.status()["state"],
}
save_json("summary.json", summary)
mo.vstack([mo.md(f"**Resident in VRAM:** {len(summary['resident_objects'])} objects and {MODEL} · model loads: {summary['model_loads']} · "
                 f"GPU: {summary['gpu']}"),
           mo.download(data=json.dumps(summary, indent=2, default=str).encode(), filename="nb30-summary.json",
                       label="Download notebook 30 summary")])
