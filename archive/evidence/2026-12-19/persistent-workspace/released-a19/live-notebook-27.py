# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "atalla==0.1.0a18",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def nb27_01():
    # %% 01 — imports, preflight and SDK identity
    import csv
    import json
    import os
    import random
    import shutil
    import subprocess
    import sys
    import time
    import uuid
    from datetime import datetime, timedelta, timezone
    from importlib import metadata
    from pathlib import Path

    import marimo as mo

    from atalla.session import GpuSession, SessionError

    HOME = Path("/marimo/atalla-nb27")
    DATA = HOME / "data"
    EVIDENCE = HOME / "evidence"
    CLOUD_WORKSPACE = Path("/marimo/atalla-cloud/workspace")
    for _folder in (DATA, EVIDENCE, CLOUD_WORKSPACE):
        _folder.mkdir(parents=True, exist_ok=True)


    def shell(*command, timeout=120):
        return subprocess.run(list(command), capture_output=True, text=True, timeout=timeout).stdout.strip()


    def save_evidence(name, value):
        (EVIDENCE / name).write_text(json.dumps({"saved_at": datetime.now(timezone.utc).isoformat(), **value}, indent=1, default=str))


    if sys.version_info[:2] != (3, 13):
        raise RuntimeError("Run on molab Python 3.13.")
    preflight = {
        "python": sys.version.split()[0], "sdk": metadata.version("atalla-ai"), "marimo": metadata.version("marimo"),
        "torch": metadata.version("torch"), "vllm": metadata.version("vllm"),
        "gpu": shell("nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv,noheader"),
        "cpus": os.cpu_count(), "disk_free_gib": round(shutil.disk_usage(HOME).free / 2**30, 1),
        "pip_check": shell(sys.executable, "-m", "pip", "check"),
    }
    save_evidence("preflight.json", preflight)
    preflight
    return (
        CLOUD_WORKSPACE,
        DATA,
        GpuSession,
        Path,
        SessionError,
        csv,
        datetime,
        json,
        metadata,
        mo,
        random,
        save_evidence,
        timedelta,
        timezone,
        uuid,
    )


@app.cell
def nb27_02(Path, metadata, mo, save_evidence):
    # %% 02 — trusted RAPIDS overlay (an untrusted folder is left exactly as it is)
    from atalla.runtime import molab_setup

    _candidates = [None, *map(str, sorted(Path("/marimo/atalla-nb26-manual/rapids-recovery").glob("overlay-*")))]
    _states = [molab_setup.status(_c) for _c in _candidates]
    rapids_ready = next((s for s in _states if s["state"] == "READY"), None)
    save_evidence("overlay.json", {"checked": [{k: s[k] for k in ("overlay", "state", "detail", "lock_sha256")} for s in _states]})
    if rapids_ready is None:
        mo.stop(True, mo.md(f"No trusted RAPIDS overlay (states: {[s['state'] for s in _states]}). Run `molab_setup.start()` and rerun this cell."))


    def _versions(path):
        return {d.metadata["Name"].lower(): d.version for d in metadata.distributions(path=[path]) if d.metadata["Name"]}


    _base = {d.metadata["Name"].lower(): d.version for d in metadata.distributions() if d.metadata["Name"]}
    overlay_differences = {k: {"notebook": _base[k], "overlay": v} for k, v in _versions(rapids_ready["overlay"]).items() if k in _base and _base[k] != v}
    mo.md(f"**Overlay READY:** `{rapids_ready['overlay']}`. {len(overlay_differences)} packages differ from the notebook's and stay isolated "
          f"in the data worker process: {overlay_differences}")
    return (rapids_ready,)


@app.cell
def nb27_03(CLOUD_WORKSPACE, DATA, GpuSession, rapids_ready, save_evidence):
    # %% 03 — start (or reconnect to) the persistent session
    session = GpuSession.start(overlay=rapids_ready["overlay"], extras=rapids_ready.get("extras") or [],
                               data_folders=[DATA, CLOUD_WORKSPACE])
    _status = session.status()
    save_evidence("session-start.json", _status)
    {"state": _status["state"], "session_id": _status["session_id"], "data_worker": _status["data"], "memory_budget_mib": _status["budget"]}
    return (session,)


@app.cell
def nb27_04(DATA, csv, datetime, json, random, session, timedelta, timezone):
    # %% 04 — the Notebook 26 synthetic dataset, loaded once and kept on the GPU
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


    records = make_rows()
    with open(DATA / "support_sales.csv", "w", newline="") as _handle:
        _writer = csv.DictWriter(_handle, fieldnames=list(records[0]), lineterminator="\n")
        _writer.writeheader()
        _writer.writerows(records)
    with open(DATA / "kb.jsonl", "w") as _handle:
        for _category, _issues in sorted(ISSUES.items()):
            for _n, _issue in enumerate(_issues):
                _handle.write(json.dumps({"doc_id": f"{_category}-{_n}", "category": _category,
                                          "body": f"Help article about {_category}. When a customer says {_issue}, confirm the details, "
                                                  f"check the {_category} record, explain the next step and follow up within one day."}) + "\n")


    def ensure(name, make):
        """A rerun reuses the object already on the GPU instead of reading or computing it again."""
        return next((o for o in session.objects() if o.name == name), None) or make()


    sales_raw = ensure("sales_raw", lambda: session.data.load(DATA / "support_sales.csv", name="sales_raw"))
    sales_clean = ensure("sales_clean", lambda: session.data.deduplicate(sales_raw, name="sales_clean"))
    knowledge = ensure("kb", lambda: session.data.load(DATA / "kb.jsonl", name="kb"))
    [sales_raw, sales_clean, knowledge]
    return ensure, knowledge, records, sales_clean, sales_raw


@app.cell
def nb27_05(mo, records, sales_clean, sales_raw, save_evidence, session):
    # %% 05 — cuDF figures against an independent plain-Python reference
    unique_records = list({tuple(r.values()): r for r in records}.values())
    reference = {"rows": len(records), "unique_rows": len(unique_records), "duplicates": len(records) - len(unique_records),
                 "null_region": sum(r["region"] == "" for r in records), "null_text": sum(r["text"] == "" for r in records),
                 "total_cents": sum(r["revenue_cents"] for r in unique_records), "by_region": {}, "by_day": {}}
    for _r in unique_records:
        for _key, _value in (("by_region", _r["region"] or "(missing)"), ("by_day", _r["created_at"][:10])):
            reference[_key][_value] = reference[_key].get(_value, 0) + _r["revenue_cents"]

    def figures(name, group_by):
        """Recomputed from the retained clean data on every run; the previous result object is replaced."""
        for old in session.objects():
            if old.name == name:
                session.data.release(old)
        return session.data.aggregate(sales_clean, group_by=group_by, metrics={"revenue_cents": "sum"}, name=name)


    _region_rows = figures("revenue_by_region", ["region"]).rows
    _day_rows = figures("revenue_by_day", ["created_at:day"]).rows
    region_rows, day_rows = _region_rows, _day_rows
    quality = session.data.profile(sales_raw)
    _total = session.data.aggregate(sales_clean, metrics={"revenue_cents": "sum"})
    gpu_checks = {
        "rows": sales_raw.rows_count == reference["rows"], "unique_rows": sales_clean.rows_count == reference["unique_rows"],
        "duplicates": quality["duplicate_rows"] == reference["duplicates"],
        "null_region": quality["columns"]["region"]["missing"] == reference["null_region"],
        "null_text": quality["columns"]["text"]["missing"] == reference["null_text"],
        "total_cents": _total.rows[0]["revenue_cents_sum"] == reference["total_cents"],
        "by_region": {r["region"]: r["revenue_cents_sum"] for r in _region_rows} == reference["by_region"],
        "by_day": {r["created_at_day"]: r["revenue_cents_sum"] for r in _day_rows} == reference["by_day"],
    }
    session.data.release(_total)
    save_evidence("gpu-checks.json", {"checks": gpu_checks, "reference": reference, "quality": quality})
    mo.md(f"**{sum(gpu_checks.values())}/{len(gpu_checks)} GPU figures match the plain-Python reference.** {gpu_checks}")
    return day_rows, quality, reference, region_rows, unique_records


@app.cell
def nb27_06(ensure, knowledge, sales_clean, save_evidence, session):
    # %% 06 — cuML classifier and cuVS index, retained on the GPU
    classifier = ensure("category_model", lambda: session.data.train_classifier(sales_clean, "text", "category", name="category_model"))
    kb_index = ensure("kb_index", lambda: session.data.vector_index(knowledge, "body", name="kb_index"))
    _queries = {"customer was charged twice": "billing", "parcel is late and tracking shows no update": "shipping",
                "cannot sign in to the account": "account", "export button does nothing": "product"}
    retrieval = {q: session.data.search(kb_index, q, 3)["hits"] for q in _queries}
    retrieval_top1 = sum(retrieval[q][0]["category"] == want for q, want in _queries.items())
    ml_report = {"classifier": classifier.info, "index": kb_index.info, "retrieval_top1_correct": f"{retrieval_top1}/{len(_queries)}",
                 "note": "templated synthetic text: a correctness check, not real-world accuracy",
                 "predictions": session.data.predict(classifier, ["was charged twice this month", "parcel is late"])["labels"]}
    save_evidence("ml.json", ml_report)
    ml_report


@app.cell
def nb27_07(save_evidence, session):
    # %% 07 — load Qwen3.5-4B once with the Atalla vLLM build and keep it
    _loaded = session.model.load("Qwen/Qwen3.5-4B")
    _prompt = "In one sentence, why should a data team remove exact duplicate rows before totalling revenue?"
    _first = session.model.generate(_prompt, max_tokens=80)
    _warm = [session.model.generate(_prompt, max_tokens=80) for _ in range(10)]
    _median = lambda key: sorted(r[key] for r in _warm)[5]
    model_report = {
        "model": _loaded["model_id"], "model_pid": _loaded["pid"], "load_s": _loaded["load_s"], "reused": bool(_loaded.get("already_loaded")),
        "first": {k: _first[k] for k in ("ttft_s", "total_s", "chunks")}, "warm_runs": len(_warm), "warm_median_ttft_s": _median("ttft_s"),
        "warm_median_chunks_per_s": sorted(round(r["chunks"] / r["total_s"], 1) for r in _warm)[5],
        "identical_warm_answers": len({r["text"] for r in _warm}) == 1, "sample_answer": _first["text"], "gpu": session.status()["gpu"]}
    save_evidence("model.json", model_report)
    model_report


@app.cell
def nb27_08(
    knowledge,
    mo,
    reference,
    sales_clean,
    sales_raw,
    save_evidence,
    session,
):
    # %% 08 — grounded questions about the objects that are already on the GPU
    def _mentions(answer, value):
        return str(value) in answer.answer.replace(",", "")


    _top_region, _top_region_cents = max(reference["by_region"].items(), key=lambda item: item[1])
    _top_day, _top_day_cents = max(reference["by_day"].items(), key=lambda item: item[1])
    _questions = [
        ("How many exact duplicate rows does the raw data sales_raw contain?", [sales_raw],
         lambda a: _mentions(a, reference["duplicates"])),
        ("Rank the regions by total revenue_cents in sales_clean. Which region is first and with what total?", [sales_clean],
         lambda a: _top_region in a.answer.lower() and _mentions(a, _top_region_cents)),
        ("Which single day had the highest total revenue_cents in sales_clean, and what was it?", [sales_clean],
         lambda a: _top_day in a.answer and _mentions(a, _top_day_cents)),
        ("Using the support knowledge index, what should we do when a customer says they were charged twice?", [knowledge],
         lambda a: any(h.get("category") == "billing" for r in a.results if r["tool"] == "search" for h in r.get("data", {}).get("hits", []))),
    ]
    grounded = []
    for _number, (_question, _datasets, _check) in enumerate(_questions, 1):
        _answer = session.assistant.ask(_question, datasets=_datasets)
        grounded.append({"question": _question, "answer": _answer.answer, "correct": bool(_check(_answer)),
                         "tools": [{"tool": c["tool"], "object": c["object"], "args": c["args"]} for c in _answer.calls],
                         "refused": _answer.refused, "unverified_numbers": _answer.unverified_numbers, "timing": _answer.timing,
                         "code": _answer.code})
    save_evidence("grounded.json", {"results": grounded, "correct": sum(g["correct"] for g in grounded), "asked": len(grounded)})
    mo.vstack([mo.md(f"**{sum(g['correct'] for g in grounded)}/{len(grounded)} answers match the independent check.**"),
               *[mo.md(f"**Q:** {g['question']}\n\n{g['answer']}\n\n`{'PASS' if g['correct'] else 'FAIL'}` · tools: "
                       f"{[t['tool'] for t in g['tools']]} · unverified figures: {g['unverified_numbers']}") for g in grounded]])


@app.cell
def nb27_09(ensure, mo, sales_clean, session):
    # %% 09 — a generated cell: review it, then run it
    proposal = session.assistant.propose_cell(
        "Total revenue_cents of sales_clean by product, highest first, keep the result and print its rows.", datasets=[sales_clean])
    direct = ensure("revenue_by_region_product", lambda: session.data.aggregate(
        sales_clean, group_by=["region", "product"], metrics={"revenue_cents": "sum"}, name="revenue_by_region_product"))
    mo.vstack([mo.md(f"**Model-written cell** (checked against the installed SDK: `{'valid' if proposal['valid'] else proposal['problems']}`, "
                     f"{len(proposal['attempts'])} attempt(s)). Read it; the next cell runs it."),
               mo.md(f"```python\n{proposal['code']}\n```"), mo.md(f"**Direct SDK use** also works: {direct}")])
    return (proposal,)


@app.cell
def nb27_09b(proposal, save_evidence, session, unique_records):
    # %% 09b — run the reviewed cell and reuse its result in a follow-up question
    _ran = session.assistant.run_cell(proposal["code"], approved=True) if proposal["valid"] else {"output": "not run", "names": {}}
    _by_product = {}
    for _r in unique_records:
        _by_product[_r["product"]] = _by_product.get(_r["product"], 0) + _r["revenue_cents"]
    _made = next((o for o in reversed(session.objects()) if "product" in o.columns and len(o.columns) == 2), None)
    _rows = session.data.sample(_made, 10)["rows"] if _made else []
    _follow = session.assistant.ask("Which product has the highest total in this table, and what is the total?", datasets=[_made]) if _made else None
    generated_report = {
        "valid": proposal["valid"], "output": _ran["output"][:1500], "derived_object": _made.id if _made else None,
        "matches_reference": {r["product"]: list(r.values())[1] for r in _rows} == _by_product,
        "follow_up": _follow and {"answer": _follow.answer, "correct": str(max(_by_product.values())) in _follow.answer.replace(",", "")}}
    save_evidence("generated-cell.json", {"code": proposal["code"], **generated_report})
    generated_report


@app.cell
def nb27_10(day_rows, mo, quality, region_rows, session):
    # %% 10 — live charts from the objects in GPU memory
    import altair as alt
    import polars as pl

    _revenue = pl.DataFrame(region_rows)
    _days = pl.DataFrame(day_rows).sort("created_at_day")
    _missing = pl.DataFrame({"column": list(quality["columns"]), "missing": [c["missing"] for c in quality["columns"].values()]})
    _memory = pl.DataFrame([{"object": o.name, "MiB": o.bytes / 2**20} for o in session.objects()])
    dashboard = mo.vstack([
        mo.md("### Live workspace"),
        alt.Chart(_revenue).mark_bar().encode(x=alt.X("region:N", sort="-y"), y="revenue_cents_sum:Q", tooltip=_revenue.columns).properties(title="Revenue (cents) by region"),
        alt.Chart(_days).mark_line(point=True).encode(x="created_at_day:T", y="revenue_cents_sum:Q").properties(title="Revenue (cents) by day", width=500),
        alt.Chart(_missing).mark_bar().encode(x="column:N", y="missing:Q").properties(title="Missing values in the raw data"),
        alt.Chart(_memory).mark_bar().encode(y=alt.Y("object:N", sort="-x"), x="MiB:Q").properties(title="GPU objects (MiB)"),
        session.status()["gpu"],
    ])
    dashboard


@app.cell
def nb27_11(mo):
    # %% 11 — Atalla Studio: paste the connect code into the password field, never into a cell
    connect_code = mo.ui.text(kind="password", label="Atalla connect code (from Studio)", full_width=True)
    connect = mo.ui.run_button(label="Connect Studio")
    disconnect = mo.ui.run_button(label="Stop the Studio worker")
    mo.vstack([mo.md("**Atalla Studio.** On https://atalla-ai-studio.web.app/app press **Connect molab GPU**, copy the code and paste it here."),
               connect_code, mo.hstack([connect, disconnect], justify="start")])
    return connect, connect_code, disconnect


@app.cell
def nb27_11b(connect, connect_code, disconnect, mo):
    # %% 11b — Studio worker state
    from atalla.runtime import cloud_worker

    if disconnect.value:
        cloud_worker.stop()
    elif connect.value:
        mo.stop(not connect_code.value, mo.md("Paste the connect code first."))
        try:
            cloud_worker.start(connect_code.value)
        except cloud_worker.CloudError as _problem:
            mo.stop(True, mo.md(f"Not connected: {_problem}"))
    mo.md(f"**Studio worker:** {cloud_worker.status()['state']} (stopping it never unloads the model or the data)")


@app.cell
def nb27_12(
    GpuSession,
    SessionError,
    sales_clean,
    save_evidence,
    session,
    uuid,
):
    # %% 12 — persistence, cancellation, budget refusal and reconnection
    def _snapshot(handle):
        state = handle.status()
        return {"session_id": state["session_id"], "data_pid": state["data"]["pid"], "model_pid": state["model"]["pid"],
                "model_loads": state["model_loads"], "file_reads": state["data"]["reads"], "objects": state["data"]["objects"],
                "gpu_used_mib": state["gpu"]["used_mib"]}


    _before = _snapshot(session)
    _request_id, _seen = uuid.uuid4().hex, []


    def _cancel_after_first(text):
        _seen.append(text)
        if len(_seen) == 3:
            session.model.cancel(_request_id)


    _long = session.model.generate("List one hundred data quality checks, one per line.", max_tokens=900, request_id=_request_id,
                                   on_text=_cancel_after_first)
    _next = session.model.generate("Reply with exactly the word ready.", max_tokens=8)
    try:
        session.data.join(sales_clean, sales_clean, on="needs_review")
        _refusal = "NOT REFUSED"
    except SessionError as _error:
        _refusal = f"{_error.code}: {_error.message}"
    try:
        session.data.profile("d99-1")
        _stale = "NOT REFUSED"
    except SessionError as _error:
        _stale = _error.code
    _again = GpuSession.start()          # what a rerun or a new client does
    _after = _snapshot(_again)
    persistence = {
        "cancel": {"finish_reason": _long["finish_reason"], "chunks_received": _long["chunks"]},
        "next_reply_is_exactly_ready": _next["text"].strip().strip(".").lower() == "ready",
        "over_budget_join": _refusal, "stale_handle": _stale, "before": _before, "after": _after,
        "same_workers_and_no_reload": all(_before[k] == _after[k] for k in ("session_id", "data_pid", "model_pid", "model_loads", "file_reads", "objects")),
    }
    save_evidence("persistence.json", persistence)
    persistence


@app.cell
def nb27_13(mo):
    # %% 13 — optional: checkpoint and shutdown (nothing happens until you press a button)
    save_checkpoint = mo.ui.run_button(label="Checkpoint datasets to disk")
    shutdown_now = mo.ui.run_button(label="Shut down the session (unloads the model and data)", kind="danger")
    mo.vstack([mo.md("The workspace stays loaded after every other cell."), mo.hstack([save_checkpoint, shutdown_now], justify="start")])
    return save_checkpoint, shutdown_now


@app.cell
def nb27_13b(Path, save_checkpoint, session, shutdown_now):
    # %% 13b — acts only on an explicit click
    if save_checkpoint.value:
        _outcome = session.checkpoint()
    elif shutdown_now.value:
        _outcome = session.shutdown(checkpoint=str(Path("/marimo/atalla-session/checkpoint")))
    else:
        _outcome = {"state": session.status()["state"]}
    _outcome


if __name__ == "__main__":
    app.run()
