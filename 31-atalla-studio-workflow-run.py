# %% 01 — preflight: Python 3.13, the SDK, and the Python workflow runner
# Notebook 31: one Studio-style workflow, run by the Atalla SDK on the persistent GPU session, tracked online, narrated by the resident model.
# Plain Python 3.13 cells. Paste each "# %%" block into its own molab cell and run top to bottom. No main(), no new environment, no install,
# no token and no hand-written HTTP, Firebase or relay code: the SDK owns all of that. Synthetic data only.
import hashlib
import json
import sys
from importlib import metadata
from pathlib import Path

ALLOW_SYNTHETIC_FIXTURE = False   # True: if sales_clean is missing, load a tiny synthetic table into the session (adds three objects; nothing is removed)
CONNECT_STUDIO = True             # True: ask Studio for approval with a link, so the run also appears in Studio. No code or token is pasted
NARRATE_WITH_MODEL = True         # True: when the resident model is loaded, Qwen answers from the measured evidence. It is never loaded or unloaded here
EVIDENCE = Path("/marimo/atalla-nb31")
EVIDENCE.mkdir(parents=True, exist_ok=True)


def installed(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


if sys.version_info[:2] != (3, 13) or not installed("atalla-ai"):
    raise RuntimeError("Need molab Python 3.13 with atalla-ai installed (add it to the notebook's packages).")
try:
    from atalla.session.workflows import WorkflowRunner, validate
except ImportError:
    raise RuntimeError(f"atalla-ai {installed('atalla-ai')} has no Python workflow runner (atalla.session.workflows). Use a release that includes it; nothing was run.") from None
print({"python": sys.version.split()[0], "atalla-ai": installed("atalla-ai")})

# %% 02 — attach to the GPU session that is already running (nothing is started, restarted or shut down)
from atalla.session import GpuSession, SessionError

try:
    session = GpuSession.attach()
    status = session.status()
except SessionError as error:
    raise RuntimeError(f"No persistent GPU session is running ({error}). Start it with notebook 28 or 30 first; this notebook does not create one.") from None
resident = {o.name: o for o in session.objects()}
model = (status.get("model") or {}).get("model_id")
print({"session": status.get("state"), "model": model, "model_loads": status.get("model_loads"), "objects": len(resident)})

# %% 03 — optional: let Studio see this notebook (approval link, no pasted code)
if CONNECT_STUDIO:
    import atalla

    studio = atalla.login(authorize=True)
    print({"studio": studio.get("state")})

# %% 04 — the objects the workflow reads, or an explicit synthetic fixture
import csv

NEEDS = "sales_clean"
if NEEDS not in resident:
    if not ALLOW_SYNTHETIC_FIXTURE:
        raise RuntimeError(f"The session has no object named {NEEDS}. Run notebook 30 first, or set ALLOW_SYNTHETIC_FIXTURE = True to load a tiny synthetic table.")
    regions = ["north", "south", "east", "west"]
    rows = [{"ticket_id": f"T{i:04d}", "region": regions[i % 4], "revenue_cents": 90_000 + i * 3_000} for i in range(100)]
    rows += [dict(r) for r in rows[:20]]                      # 20 exact duplicates, so the cleaning step has something to remove
    source = session.root / "nb31" / "nb31_sales.csv"      # inside the session's own folder: the only place the session may read from by default
    source.parent.mkdir(parents=True, exist_ok=True)
    with source.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    raw = session.data.load(str(source), name="nb31_sales_raw")
    clean = session.data.deduplicate(raw, name=NEEDS)
    resident = {o.name: o for o in session.objects()}
dataset = resident[NEEDS]
print({"dataset": dataset.name, "version": dataset.version, "rows": dataset.rows_count})

# %% 05 — the workflow: typed nodes and edges, exactly what Studio's canvas submits
workflow = {
    "schema": "atalla.studio-workflow/1", "id": "nb31-revenue-by-region", "title": "Revenue by region (notebook 31)", "category": "analyze",
    "summary": "Sum revenue_cents per region from the resident cleaned table, then explain it from the measured result.",
    "requires": [{"object": NEEDS, "columns": ["region", "revenue_cents"]}],
    "nodes": [
        {"id": "load", "op": "load", "params": {"dataset": NEEDS}, "position": {"x": 0, "y": 0}},
        {"id": "by_region", "op": "aggregate", "params": {"group_by": ["region"], "aggregations": [{"function": "sum", "column": "revenue_cents", "alias": "revenue_cents_sum"}]}, "position": {"x": 240, "y": 0}},
        {"id": "explain", "op": "qwen_narrate", "params": {"instruction": "Which region earns the most revenue? Quote the exact total from the evidence."}, "position": {"x": 480, "y": 0}},
    ],
    "edges": [{"source": "load", "target": "by_region", "source_port": "out", "target_port": "in"}, {"source": "by_region", "target": "explain", "source_port": "out", "target_port": "in"}],
}
problems = validate(workflow)
if problems:
    raise RuntimeError("The workflow is not valid: " + "; ".join(problems))
print("valid:", [n["id"] for n in workflow["nodes"]])

# %% 06 — run it. The SDK validates, executes in order, records the run (online: Studio can list it) and builds the evidence prompt
runner = WorkflowRunner(session)
KEY = hashlib.sha256(f"nb31-{dataset.id}-{dataset.version}".encode()).hexdigest()[:16]   # the same key means the same execution: a re-run never computes twice
execution = runner.start(workflow, key=KEY, track="online", narration="generate" if (NARRATE_WITH_MODEL and model) else "prompt", wait=True)
view = execution.view()
print({"state": view["state"], "run_id": view["run_id"], "steps": [(s["node"], s["state"], s.get("seconds")) for s in view["steps"]], "error": view["error"]})

# %% 07 — what was measured, and the answer that came from it
measured = next((e["data"] for e in execution.evidence if e["op"] == "aggregate"), None)
answer = (execution.narration or {}).get("answer")
print({"objects": [(o["name"], o["version"]) for o in view["objects"]]})
print("measured:", [(r.get("region"), r.get("revenue_cents_sum")) for r in (measured or {}).get("rows", [])])
print("model answer:", (answer or {}).get("text") or "(no model answer: the resident model was not used; the evidence prompt is in the evidence file)")

# %% 08 — the same key again returns the same execution; a new key is a new, tracked run
again = runner.start(workflow, key=KEY, track="online", wait=True)
print({"same_execution": again is execution, "run_id": again.run_id})

# %% 09 — export a small evidence file: ids, versions, counts and hashes only. No rows, no answer text, no object names, no paths, no secrets
EXPORT_CONTENT = False   # True adds the measured rows and the answer text to the file. Leave False when the file will be shared
_canonical = lambda value: json.dumps(value, sort_keys=True, default=str).encode()
_digest = lambda value: hashlib.sha256(_canonical(value)).hexdigest()
_rows = (measured or {}).get("rows") or []
_text = (answer or {}).get("text") or ""
record = {
    "schema": "atalla.nb31-evidence/2", "sdk": installed("atalla-ai"), "session_state": status.get("state"), "model": model, "model_loads": status.get("model_loads"),
    "execution": {k: view[k] for k in ("execution_id", "run_id", "workflow_id", "state")},
    "objects": [{"id": o.get("id"), "version": o.get("version"), "name_sha256": _digest(o.get("name"))} for o in view["objects"]],
    "steps": [{k: s.get(k) for k in ("node", "op", "state", "seconds")} for s in view["steps"]],
    "measured": {"row_count": len(_rows), "rows_sha256": _digest(_rows)},
    "answer": {"chars": len(_text), "sha256": hashlib.sha256(_text.encode()).hexdigest(), "present": bool(_text)},
    "content_included": EXPORT_CONTENT,
    "label": "SOURCE_RUN_BY_OWNER: this file is evidence only after you ran the notebook on your own GPU session",
}
if EXPORT_CONTENT:
    record["content"] = {"measured_rows": _rows, "answer": _text}
(EVIDENCE / "nb31-evidence.json").write_text(json.dumps(record, indent=1, default=str))
print("wrote nb31-evidence.json", "(with content)" if EXPORT_CONTENT else "(counts, ids and hashes only)")
