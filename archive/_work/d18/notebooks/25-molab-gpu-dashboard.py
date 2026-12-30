import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell(hide_code=True)
def _():
    import marimo as mo

    mo.md(
        r"""
        # 25 - molab GPU analytics dashboard and Qwen3.5 coding assistant

        Runs the **canonical Atalla SDK** GPU analytics suite (`atalla.engines.gpu_suite.run_suite`, the same code the Studio
        runtime uses) on synthetic transactions, draws the bounded aggregate charts, and exports a report in the Studio
        contract `atalla.gpu-analytics/1`. An optional second section loads the pinned `Qwen/Qwen3.5-4B` through the SDK's
        `VllmEngine` in its own process.

        * **No installs.** This notebook never installs or upgrades anything. The released `atalla-ai` wheel, the Atalla vLLM
          wheel and the hash-pinned RAPIDS overlays must already be prepared (see notebooks 20-24 and the docs).
        * **Every library runs in a separate worker process** with a clean environment; a failing library is reported
          `BLOCKED` or `FAIL` with its error code and is never replaced by a CPU run.
        * **Labels.** A report produced here is exported as `IMPORTED_NOTEBOOK_EVIDENCE`. Only an authorised controller can
          register it as evidence. Nothing here is a multi-GPU result: there is one GPU.
        * No customer data: rows are synthetic and deterministic (seed 42).
        """
    )
    return (mo,)


@app.cell
def _(mo):
    import os

    overlay = mo.ui.text(value=os.environ.get("ATALLA_RAPIDS_OVERLAY", ""), full_width=True,
                         label="RAPIDS overlay directory (blank = the installed stack)")
    extra_overlay = mo.ui.text(value=os.environ.get("ATALLA_RAPIDS_EXTRA_OVERLAY", ""), full_width=True,
                               label="Extra overlay (for example the small cuCIM folder, optional)")
    rows = mo.ui.slider(10_000, 100_000, step=10_000, value=20_000, label="Synthetic rows")
    run_gpu = mo.ui.run_button(label="Run GPU analytics")
    mo.vstack([overlay, extra_overlay, rows, run_gpu])
    return extra_overlay, overlay, rows, run_gpu


@app.cell
def _(extra_overlay, mo, overlay, rows, run_gpu):
    import hashlib
    import json
    import platform
    import sys
    from pathlib import Path

    mo.stop(not run_gpu.value, mo.md("Press **Run GPU analytics**."))

    def _absolute(value):
        if not value.strip():
            return None
        path = Path(value.strip())
        if not path.is_absolute() or not path.is_dir():
            raise ValueError("overlay folders must be existing absolute directories")
        return path

    from atalla import __version__ as sdk_version
    from atalla.engines import gpu_suite, rapids

    extras = tuple(p for p in (_absolute(extra_overlay.value),) if p)
    worker = rapids.RapidsWorker(python=sys.executable, overlay=_absolute(overlay.value), extra_overlays=extras, timeout=240)
    report = gpu_suite.run_suite(worker, rows=rows.value, seed=42, run_id=f"nb25-{rows.value}",
                                 source="IMPORTED_NOTEBOOK_EVIDENCE", sdk_version=sdk_version)
    document = json.loads(report.model_dump_json(by_alias=True))
    payload = json.dumps(document, indent=2, sort_keys=True, allow_nan=False)
    digest = hashlib.sha256(payload.encode()).hexdigest()
    out = Path("atalla-gpu-analytics-nb25.json")
    out.write_text(payload)
    environment = {"python": platform.python_version(), "sdk": sdk_version, "report_sha256": digest, "file": str(out)}
    return document, environment, hashlib, json, payload


@app.cell
def _(document, environment, mo):
    ops = document["operations"]
    table = mo.ui.table([{"library": o.get("library"), "operation": o.get("operation"), "status": o["status"],
                          "seconds": o.get("seconds"), "error": o.get("error_code")} for o in ops], selection=None)
    device = document.get("device") or {}
    mo.vstack([
        mo.md(f"**Device:** {device.get('name', 'not available')} · CC {device.get('compute_capability', '?')} · "
              f"{device.get('total_memory_gib', '?')} GiB · SDK `{environment['sdk']}` · Python {environment['python']}  \n"
              f"**Summary:** {document['summary']} · report SHA-256 `{environment['report_sha256'][:16]}…` (`{environment['file']}`)"),
        table,
    ])
    return


@app.cell
def _(document, mo):
    analytics = document.get("analytics")
    mo.stop(analytics is None, mo.md("The GPU analytics step did not produce charts (see the table: BLOCKED or FAIL is reported, not hidden)."))

    def bars(title, items, label, value):
        top = max((i[value] for i in items), default=1) or 1
        rows_svg = "".join(
            f'<g transform="translate(0,{n * 22})"><text x="0" y="14" font-size="12" fill="currentColor">{i[label]}</text>'
            f'<rect x="90" y="3" width="{300 * i[value] / top:.1f}" height="14" fill="#1f4fd8"/>'
            f'<text x="{96 + 300 * i[value] / top:.1f}" y="14" font-size="11" fill="currentColor">{i[value]:,}</text></g>'
            for n, i in enumerate(items))
        return mo.Html(f'<figure><figcaption><b>{title}</b></figcaption><svg role="img" aria-label="{title}" '
                       f'width="520" height="{len(items) * 22 + 4}">{rows_svg}</svg></figure>')

    mo.vstack([bars("Revenue by region (cents)", analytics["regional"], "region", "revenue_cents"),
               bars("Revenue by day (cents)", analytics["daily"][:30], "day", "revenue_cents")])
    return


@app.cell
def _(mo, payload):
    mo.download(data=payload.encode(), filename="atalla-gpu-analytics-nb25.json", mimetype="application/json",
                label="Download the Studio-compatible report")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
        ## Qwen3.5-4B coding assistant (optional, one process)

        `Qwen/Qwen3.5-4B` at revision `c7429d5a8ed57f4a9cfdaf1af76a8943eba0ae97`, text only, thinking off, FP16, tensor parallel 1,
        context 4096, `gpu_memory_utilization` 0.45, Triton attention only. The model loads in a separate process that exits afterwards,
        so GPU memory returns to the baseline. The answer arrives as one batch (this is not token streaming).
        """
    )
    return


@app.cell
def _(mo):
    prompt = mo.ui.text_area(value="Write a Python function that deduplicates a list of dicts by the 'id' key and keeps the first occurrence.",
                             label="Prompt", full_width=True, max_length=2000)
    run_llm = mo.ui.run_button(label="Load model, answer, unload")
    mo.vstack([prompt, run_llm])
    return prompt, run_llm


@app.cell
def _(json, mo, prompt, run_llm):
    import subprocess
    import sys as _sys

    mo.stop(not run_llm.value, mo.md("Press **Load model, answer, unload** to run the pinned model."))
    _script = r'''
import json, sys, time
from atalla.inference.config import InferenceConfig
from atalla.inference.engine import VllmEngine, collect
from atalla.inference.protocol import ChatRequest
spec = json.loads(sys.argv[1])
cfg = InferenceConfig(model_id="Qwen/Qwen3.5-4B", revision="c7429d5a8ed57f4a9cfdaf1af76a8943eba0ae97", dtype="float16",
                      max_model_len=4096, gpu_memory_utilization=0.45)
engine = VllmEngine(cfg)
started = time.perf_counter()
try:
    request = ChatRequest.model_validate({"messages": [{"role": "user", "content": spec["prompt"]}], "max_tokens": 400})
    reply = collect(engine, request)
    print(json.dumps({"ok": True, "seconds": round(time.perf_counter() - started, 2), "text": reply.text[:6000]}))
finally:
    engine.close()
'''
    done = subprocess.run([_sys.executable, "-I", "-c", _script, json.dumps({"prompt": prompt.value[:2000]})],
                          capture_output=True, text=True, timeout=900, env={"PATH": "/usr/bin:/bin", "HOME": "/tmp"})
    last = (done.stdout.strip().splitlines() or ["{}"])[-1]
    try:
        answer = json.loads(last)
    except ValueError:
        answer = {"ok": False}
    mo.md(f"```text\n{answer['text']}\n```\n_{answer['seconds']} s, one batch_" if answer.get("ok")
          else f"**BLOCKED/FAIL** (exit {done.returncode}). The worker's last error line: `{(done.stderr.strip().splitlines() or ['none'])[-1][:200]}`")
    return


if __name__ == "__main__":
    app.run()
