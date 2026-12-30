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

        * **Explicit installs only.** A button installs the released, checksum-pinned `atalla-ai` wheel; a second button prepares the
          hash-pinned RAPIDS overlay through `atalla.runtime.molab_setup`, the installer Studio also uses. Platform packages are not changed.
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
    import hashlib
    import json
    import os
    import platform
    import subprocess
    import sys
    import urllib.request
    from importlib import metadata
    from pathlib import Path

    SDK_VERSION = "0.1.0a18"
    SDK_WHEEL = "atalla_ai-0.1.0a18-py3-none-any.whl"
    SDK_SHA256 = "3747d5c74f2caee0a857cdfed849c92787e581ccb502ab7f2c4fd2eb222ff797"
    SDK_URL = f"https://github.com/Atalla-AI/atalla/releases/download/v0.1.0-alpha.18/{SDK_WHEEL}"

    def installed_sdk():
        try:
            return metadata.version("atalla-ai")
        except metadata.PackageNotFoundError:
            return None

    install_sdk = mo.ui.run_button(label=f"Install the released SDK {SDK_VERSION}")
    autorun = os.environ.get("ATALLA_NB25_AUTORUN") == "1"   # explicit opt-in for a scripted run of this whole file
    mo.vstack([mo.md(f"**Step 1 · SDK.** Installed: `{installed_sdk() or 'none'}` · needed: `{SDK_VERSION}`. "
                     "Only the SDK wheel is installed (checksum verified, no dependency changes)."), install_sdk])
    return (
        Path,
        SDK_SHA256,
        SDK_URL,
        SDK_VERSION,
        SDK_WHEEL,
        autorun,
        hashlib,
        install_sdk,
        installed_sdk,
        json,
        os,
        platform,
        subprocess,
        sys,
        urllib,
    )


@app.cell
def _(
    Path,
    SDK_SHA256,
    SDK_URL,
    SDK_VERSION,
    SDK_WHEEL,
    autorun,
    hashlib,
    install_sdk,
    installed_sdk,
    mo,
    subprocess,
    sys,
    urllib,
):
    if installed_sdk() != SDK_VERSION and (install_sdk.value or autorun):
        _wheel = Path("/marimo") / SDK_WHEEL
        if not _wheel.is_file():
            urllib.request.urlretrieve(SDK_URL, _wheel)
        if hashlib.sha256(_wheel.read_bytes()).hexdigest() != SDK_SHA256:
            raise RuntimeError("SDK wheel checksum mismatch; delete the file and retry.")
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", str(_wheel)], check=True, timeout=300)
        for _name in [m for m in sys.modules if m == "atalla" or m.startswith("atalla.")]:
            del sys.modules[_name]
    mo.stop(installed_sdk() != SDK_VERSION, mo.md(f"Waiting for SDK {SDK_VERSION}: press the install button above."))

    from atalla import __version__ as sdk_version
    from atalla.engines import gpu_suite, rapids
    from atalla.runtime import cloud_worker, molab_setup

    return cloud_worker, gpu_suite, molab_setup, rapids, sdk_version


@app.cell
def _(mo):
    connect_code = mo.ui.text(kind="password", label="Atalla connect code (from Studio, GPU analytics)", full_width=True)
    connect = mo.ui.run_button(label="Connect Studio")
    disconnect = mo.ui.run_button(label="Stop the Studio worker")
    mo.vstack([mo.md("**Atalla Studio (optional).** To drive this GPU from https://atalla-ai-studio.web.app with nothing installed on your computer, "
                     "press **Connect molab GPU** there and paste the code here. It is a secret: keep it in this password field, not in a cell."),
               connect_code, mo.hstack([connect, disconnect], justify="start")])
    return connect, connect_code, disconnect


@app.cell
def _(cloud_worker, connect, connect_code, disconnect, mo):
    if disconnect.value:
        cloud_worker.stop()
    elif connect.value:
        mo.stop(not connect_code.value, mo.md("Paste the connect code first."))
        try:
            cloud_worker.start(connect_code.value)
        except cloud_worker.CloudError as problem:
            mo.stop(True, mo.md(f"Not connected: {problem}"))
    mo.md(f"**Studio worker:** {cloud_worker.status()['state']}")


@app.cell
def _(mo):
    get_state, set_state = mo.state("UNKNOWN")
    refresh = mo.ui.refresh(default_interval="10s", label="Check the GPU environment")
    prepare = mo.ui.run_button(label="Prepare GPU environment (several GB, once per sandbox)")
    cancel = mo.ui.run_button(label="Cancel installation")
    mo.hstack([prepare, cancel, refresh], justify="start")
    return cancel, get_state, prepare, refresh, set_state


@app.cell
def _(
    autorun,
    cancel,
    get_state,
    mo,
    molab_setup,
    prepare,
    refresh,
    set_state,
):
    import time as _time

    refresh
    if cancel.value:
        molab_setup.cancel()
    current = molab_setup.status()
    if prepare.value or (autorun and current["state"] == "NOT_INSTALLED"):
        current = {**current, **molab_setup.start()}
    while autorun and current["state"] == "INSTALLING":
        _time.sleep(10)
        current = molab_setup.status()
    if current["state"] != get_state():
        set_state(current["state"])
    mo.vstack([mo.md(f"**Step 2 · GPU environment: {current['state']}**" + (f" · {current['detail']}" if current.get("detail") else "")),
               mo.plain_text(current["log_tail"]) if current["state"] in ("INSTALLING", "FAILED", "INTERRUPTED") else mo.md("")])


@app.cell
def _(get_state, mo):
    rows = mo.ui.slider(10_000, 100_000, step=10_000, value=20_000, label="Synthetic rows")
    run_gpu = mo.ui.run_button(label="Run GPU analytics", disabled=get_state() != "READY")
    mo.vstack([mo.md("**Step 3 · Analytics.** The button is enabled only when the environment is READY."), rows, run_gpu])
    return rows, run_gpu


@app.cell
def _(
    Path,
    autorun,
    gpu_suite,
    hashlib,
    json,
    mo,
    molab_setup,
    os,
    platform,
    rapids,
    rows,
    run_gpu,
    sdk_version,
    sys,
):
    mo.stop(not (run_gpu.value or autorun), mo.md("Press **Run GPU analytics** once the environment is READY."))
    _setup = molab_setup.status()   # checked again here: the environment can change after the button was drawn
    mo.stop(_setup["state"] != "READY", mo.md(f"Not run: the GPU environment is **{_setup['state']}**."))
    _extra = os.environ.get("ATALLA_RAPIDS_EXTRA_OVERLAY", "")
    _worker = rapids.RapidsWorker(python=sys.executable, overlay=_setup["overlay"], extra_overlays=(_extra,) if _extra else tuple(_setup.get("extras", [])), timeout=240)
    report = gpu_suite.run_suite(_worker, rows=rows.value, seed=42, run_id=f"nb25-{rows.value}-{os.urandom(4).hex()}",
                                 source="IMPORTED_NOTEBOOK_EVIDENCE", sdk_version=sdk_version)
    document = json.loads(report.model_dump_json(by_alias=True))
    gpu_suite.validate_report(document)
    payload = json.dumps(document, indent=2, sort_keys=True, allow_nan=False)
    digest = hashlib.sha256(payload.encode()).hexdigest()
    out = Path("atalla-gpu-analytics-nb25.json")
    out.write_text(payload)
    environment = {"python": platform.python_version(), "sdk": sdk_version, "report_sha256": digest, "file": str(out)}
    return document, environment, payload


@app.cell
def _(document, environment, mo):
    ops = document["operations"]
    table = mo.ui.table([{"library": o.get("library"), "operation": o.get("operation"), "status": o["status"],
                          "seconds": o.get("seconds"), "error": o.get("error_code")} for o in ops], selection=None, page_size=20)
    device = document.get("device") or {}
    mo.vstack([
        mo.md(f"**Device:** {device.get('name', 'not available')} · CC {device.get('compute_capability', '?')} · "
              f"{device.get('total_memory_gib', '?')} GiB · SDK `{environment['sdk']}` · Python {environment['python']}  \n"
              f"**Summary:** {document['summary']} · report SHA-256 `{environment['report_sha256'][:16]}…` (`{environment['file']}`)"),
        table,
    ])


@app.cell
def _(document, mo):
    analytics = document.get("analytics")
    mo.stop(analytics is None, mo.md("The GPU analytics step did not produce charts (see the table: BLOCKED or FAIL is reported, not hidden)."))

    def bars(title, items, label):
        top = max((i["cents"] for i in items), default=1) or 1
        body = "".join(
            f'<g transform="translate(0,{n * 22})"><text x="0" y="14" font-size="12" fill="currentColor">{i[label]}</text>'
            f'<rect x="90" y="3" width="{300 * i["cents"] / top:.1f}" height="14" fill="#1f4fd8"/>'
            f'<text x="{96 + 300 * i["cents"] / top:.1f}" y="14" font-size="11" fill="currentColor">{i["cents"] / 100:,.2f}</text></g>'
            for n, i in enumerate(items))
        return mo.Html(f'<figure><figcaption><b>{title}</b></figcaption><svg role="img" aria-label="{title}" '
                       f'width="520" height="{len(items) * 22 + 4}">{body}</svg></figure>')

    mo.vstack([
        mo.md(f"**Rows:** {analytics['rows']:,} · **Unique:** {analytics['unique_rows']:,} · **Duplicates:** {analytics['duplicates']:,} · "
              f"**Exact CPU reference match:** {analytics['reference_match']} · **Parquet round trip equal:** {analytics['parquet_roundtrip_equal']}"),
        bars("Revenue by region (synthetic units)", analytics["by_region"], "region"),
        bars("Revenue by day (synthetic units)", sorted(analytics["by_day"], key=lambda item: item["day"]), "day"),
    ])


@app.cell
def _(mo, payload):
    mo.download(data=payload.encode(), filename="atalla-gpu-analytics-nb25.json", mimetype="application/json",
                label="Download the Studio-compatible report")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Qwen3.5-4B coding assistant (optional, one process)

    `Qwen/Qwen3.5-4B` at revision `c7429d5a8ed57f4a9cfdaf1af76a8943eba0ae97`, text only, thinking off, FP16, tensor parallel 1,
    context 4096, `gpu_memory_utilization` 0.45, Triton attention only. The model loads in a separate process that exits afterwards,
    so GPU memory returns to the baseline. The answer arrives as one batch (this is not token streaming).
    """)


@app.cell
def _(mo):
    prompt = mo.ui.text_area(value="Write a Python function that deduplicates a list of dicts by the 'id' key and keeps the first occurrence.",
                             label="Prompt", full_width=True, max_length=2000)
    run_llm = mo.ui.run_button(label="Load model, answer, unload")
    mo.vstack([prompt, run_llm])
    return prompt, run_llm


@app.cell
def _(json, mo, prompt, run_llm, subprocess, sys):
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
    done = subprocess.run([sys.executable, "-I", "-c", _script, json.dumps({"prompt": prompt.value[:2000]})],
                          capture_output=True, text=True, timeout=900, env={"PATH": "/usr/bin:/bin", "HOME": "/tmp"})
    last = (done.stdout.strip().splitlines() or ["{}"])[-1]
    try:
        answer = json.loads(last)
    except ValueError:
        answer = {"ok": False}
    mo.md(f"```text\n{answer['text']}\n```\n_{answer['seconds']} s, one batch_" if answer.get("ok")
          else f"**BLOCKED/FAIL** (exit {done.returncode}). The worker's last error line: `{(done.stderr.strip().splitlines() or ['none'])[-1][:200]}`")


if __name__ == "__main__":
    app.run()

