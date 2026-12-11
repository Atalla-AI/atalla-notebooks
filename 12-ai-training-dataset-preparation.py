import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import importlib.metadata
    import json
    import os
    import platform
    import re
    import shutil
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    import marimo as mo

    return (
        Path,
        importlib,
        json,
        mo,
        os,
        platform,
        re,
        subprocess,
        sys,
        tempfile,
    )


@app.cell
def _(mo):
    NOTEBOOK = "12-ai-training-dataset-preparation"
    mo.md(r"""
    # AI training dataset preparation

    Builds RAG chunks and leakage-aware train/validation/test chat JSONL from
    synthetic tickets. No model is trained. Install Atalla first.
    """)
    return (NOTEBOOK,)


@app.cell
def _(importlib, json, os, re, subprocess):
    def run_command(*command, timeout=1800, env=None, cwd=None):
        """Run a command and capture its outcome; never raises for a failure."""
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=timeout,
                                  env={**os.environ, **(env or {})}, cwd=cwd)
        except FileNotFoundError:
            return {"ok": False, "error": f"{command[0]} not found"}
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"timed out after {timeout}s"}
        return {"ok": done.returncode == 0, "code": done.returncode,
                "stdout": done.stdout[-6000:], "stderr": done.stderr[-6000:]}


    def sanitize(value):
        """Remove GPU UUIDs, home paths and URLs before anything is exported."""
        text = json.dumps(value, default=str)
        text = re.sub(r"GPU-[0-9a-fA-F-]{20,}", "GPU-<redacted>", text)
        text = re.sub(r"/(home|Users)/[^/\\\"\s]+", "/<home>", text)
        text = re.sub(r"(https?|s3)://[^\s\\\"]+", "<url>", text)
        return json.loads(text)


    def package_versions(*names):
        found = {}
        for name in names:
            try:
                found[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                found[name] = None
        return found

    return run_command, sanitize


@app.cell
def _(mo, platform, run_command, sanitize):
    _gpu = run_command("nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total",
                       "--format=csv,noheader", timeout=30)
    environment = {
        "python": platform.python_version(),
        "os": platform.freedesktop_os_release().get("PRETTY_NAME"),
        "glibc": platform.libc_ver()[1],
        "gpu": _gpu.get("stdout", "").strip().splitlines() if _gpu["ok"] else None,
    }
    mo.vstack([mo.md("**Detected now** (probed, not assumed):"), mo.json(sanitize(environment))])
    return (environment,)


@app.cell
def _(mo):
    ATALLA_REQUIREMENT = "atalla-ai @ git+https://github.com/Atalla-AI/atalla@ca2f42e6a4b8d12efd8030bc15646df032007579"
    install_button = mo.ui.run_button(label="Install Atalla (pinned commit)")
    install_button
    return ATALLA_REQUIREMENT, install_button


@app.cell
def _(ATALLA_REQUIREMENT, install_button, mo, run_command, sys):
    mo.stop(not install_button.value, mo.md("Atalla install not requested in this session."))
    _done = run_command(sys.executable, "-m", "pip", "install", ATALLA_REQUIREMENT)
    mo.md("Atalla installed." if _done["ok"] else f"Install failed:\n```\n{_done.get('stderr', _done)}\n```")


@app.cell
def _(mo):
    run_button = mo.ui.run_button(label="Run")
    run_button
    return (run_button,)


@app.cell
def _(Path, mo, run_button, tempfile):
    mo.stop(not run_button.value, mo.md("Press **Run** to start. Nothing has executed yet."))
    import random

    import polars as pl

    _rng = random.Random(7)
    _topics = [("billing", "Charged twice this month", "I refunded the duplicate charge."),
               ("login", "I cannot log in", "Use the reset link we sent."),
               ("export", "The export never finishes", "Try a smaller date range.")]
    _rows = []
    for _i in range(1, 301):
        _category, _question, _answer = _rng.choice(_topics)
        _body = f"{_question}. Order {_rng.randrange(1000, 9999)}, day {_rng.randrange(1, 28)}."
        if _i % 7 == 0:
            _body += f" Write to user{_i}@example.com."
        _rows.append({"ticket_id": _i, "category": _category, "customer_message": _body,
                      "agent_reply": "" if _i % 23 == 0 else _answer})
        if _i % 13 == 0:
            _rows.append(dict(_rows[-1]))
    workspace = Path(tempfile.mkdtemp())
    pl.DataFrame(_rows).write_csv(workspace / "tickets.csv")

    from atalla import Dataset, Pipeline

    _source = Dataset.from_csv(workspace / "tickets.csv")
    _chat = (Pipeline().load(_source).remove_duplicates().redact_pii()
             .validate([{"column": "agent_reply", "rule": "not_blank"}])
             .split(text_column="customer_message", seed=7)
             .format_sft("customer_message", "agent_reply", keep=["split"])
             .export("chat.jsonl").execute())
    _rag = (Pipeline().load(_source).remove_duplicates().redact_pii()
            .rag_chunk("customer_message", id_column="ticket_id", max_words=40, overlap=8)
            .export("chunks.parquet").execute())
    results = {"status": "PASS", "chat_records": _chat["final_rows"],
               "split": _chat["split_policy"]["counts"], "rag_chunks": _rag["final_rows"]}
    mo.output.append(mo.download(data=(workspace / "chat.jsonl").read_bytes(), filename="chat.jsonl"))
    return (results,)


@app.cell
def _(NOTEBOOK, environment, json, mo, results, sanitize):
    def _bundle():
        import io
        import zipfile

        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("evidence.json", json.dumps(
                {"notebook": NOTEBOOK, "environment": sanitize(environment),
                 "results": sanitize(results)}, indent=2))
        return buffer.getvalue()


    mo.vstack([
        mo.md(f"**Status: {results.get('status', 'UNKNOWN')}**"),
        mo.json(sanitize(results)),
        mo.download(data=_bundle(), filename=f"{NOTEBOOK}-evidence.zip",
                    label="Download sanitized evidence"),
    ])


if __name__ == "__main__":
    app.run()
