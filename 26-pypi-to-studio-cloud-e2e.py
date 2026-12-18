import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    mo.md(
        r"""
        # 26 - Atalla from public PyPI to Studio: customer support and sales analytics on the GPU

        One synthetic project (20,000 rows, seed 42, no personal data) from the **published** `atalla` package on pypi.org:
        SDK pipelines (CPU engines, labelled), RAPIDS analytics, data quality, RAG preparation, a small classifier, cuVS search,
        and `Qwen/Qwen3.5-4B` on the Atalla vLLM build (Triton attention). Every number below is measured in this kernel.
        Requires one RTX PRO 6000 Blackwell molab sandbox. Press **Run the project**.
        """
    )
    return (mo,)


@app.cell
def _(mo):
    import base64
    import csv
    import hashlib
    import io
    import json
    import os
    import random
    import subprocess
    import sys
    import time
    import urllib.request
    import zipfile
    from datetime import datetime, timedelta, timezone
    from importlib import metadata
    from pathlib import Path

    SDK_VERSION = "0.1.0a18"
    PYPI = "https://pypi.org/simple"
    HF = "https://huggingface.co/waqasm86/Atalla-AI/resolve/29b72a76984a07c556a21a3e16985cec37d44c96"
    VLLM_WHEEL = "vllm-0.25.1+atalla.sm120.1-cp313-cp313-linux_x86_64.whl"
    VLLM_SHA256 = "824cfaf48f1c9f31c690525067b00fb0b05b3f35d166ff136ee239c1c863dcc9"
    VLLM_LOCK_SHA256 = "dc44b3e75786cf7968651234eb73e113121d4f19c1bc0b860020d28b88d2e625"
    MODEL = "Qwen/Qwen3.5-4B"
    REVISION = "c7429d5a8ed57f4a9cfdaf1af76a8943eba0ae97"
    HOME = Path("/marimo/atalla-nb26")
    HOME.mkdir(parents=True, exist_ok=True)

    def sha256(path):
        with open(path, "rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()

    def installed():
        return {d.metadata["Name"].lower(): d.version for d in metadata.distributions() if d.metadata["Name"]}

    def shell(*command, timeout=1800):
        return subprocess.run(list(command), capture_output=True, text=True, timeout=timeout)

    def pip(*args, timeout=1800):
        return shell(sys.executable, "-m", "pip", *args, timeout=timeout)

    run_all = mo.ui.run_button(label="Run the project")
    autorun = os.environ.get("ATALLA_NB26_AUTORUN") == "1"
    run_all
    return (HF, HOME, MODEL, PYPI, Path, REVISION, SDK_VERSION, VLLM_LOCK_SHA256, VLLM_SHA256, VLLM_WHEEL, autorun, base64, csv,
            datetime, installed, io, json, metadata, os, pip, random, run_all, sha256, shell, subprocess, sys, time, timedelta,
            timezone, urllib, zipfile)


@app.cell
def _(HOME, PYPI, SDK_VERSION, autorun, installed, json, mo, pip, run_all, sys):
    mo.stop(not (run_all.value or autorun), mo.md("Press **Run the project**."))
    _record = HOME / "install-sdk.json"
    if _record.is_file() and installed().get("atalla") == SDK_VERSION and installed().get("atalla-ai") == SDK_VERSION:
        sdk_install = json.loads(_record.read_text())
    else:
        _before = installed()
        _check_before = pip("check")
        _report = HOME / "pip-plan.json"
        _plan = pip("install", "--dry-run", "--no-cache-dir", "--index-url", PYPI, "--report", str(_report), f"atalla=={SDK_VERSION}")
        if _plan.returncode:
            raise RuntimeError(_plan.stderr[-1500:])
        _items = json.loads(_report.read_text())["install"]
        _planned = {i["metadata"]["name"]: {"version": i["metadata"]["version"], "url": i["download_info"]["url"],
                                            "sha256": i["download_info"]["archive_info"]["hashes"]["sha256"]} for i in _items}
        _extra = sorted(set(_planned) - {"atalla", "atalla-ai"})
        _mode = "normal" if not _extra else "guarded --no-deps"
        _args = [f"atalla=={SDK_VERSION}"] + ([] if not _extra else ["--no-deps", f"atalla-ai=={SDK_VERSION}"])
        _done = pip("install", "--no-cache-dir", "--index-url", PYPI, *_args)
        if _done.returncode:
            raise RuntimeError(_done.stderr[-1500:])
        _after = installed()
        _check_after = pip("check")
        sdk_install = {"index": PYPI, "mode": _mode, "plan": _planned, "transcript": _done.stdout[-1500:],
                       "platform_changed": sorted(k for k, v in _before.items() if _after.get(k) != v),
                       "added": sorted(f"{k}=={v}" for k, v in _after.items() if k not in _before),
                       "pip_check_before": {"rc": _check_before.returncode, "out": _check_before.stdout[-800:]},
                       "pip_check_after": {"rc": _check_after.returncode, "out": _check_after.stdout[-800:]}}
        _record.write_text(json.dumps(sdk_install, indent=1))

    import atalla

    sdk_install["import_path"] = atalla.__file__
    sdk_install["version"] = atalla.__version__
    sdk_install["executable"] = sys.executable
    _cli = pip("show", "atalla", "atalla-ai")
    mo.md(f"**Public install:** atalla `{atalla.__version__}` from `{atalla.__file__}` · mode **{sdk_install['mode']}** · "
          f"platform packages changed: `{sdk_install['platform_changed'] or 'none'}` · pip check rc "
          f"{sdk_install['pip_check_before']['rc']} → {sdk_install['pip_check_after']['rc']}\n\n```text\n{_cli.stdout[:900]}\n```")
    return atalla, sdk_install


@app.cell
def _(atalla, installed, mo, os, shell, sys):
    import platform

    import torch

    _ = atalla
    inventory = {
        "python": platform.python_version(), "executable": sys.executable, "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "compute_capability": list(torch.cuda.get_device_capability(0)),
        "gpu": shell("nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv,noheader").stdout.strip(),
        "cpus": len(os.sched_getaffinity(0)),
        "ram_gib": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
        "packages": {n: installed().get(n) for n in ("marimo", "torch", "numpy", "numba", "duckdb", "polars", "pyarrow", "transformers")},
    }
    mo.ui.table([{"item": k, "value": str(v)} for k, v in inventory.items()], selection=None)
    return (inventory,)


@app.cell
def _(HOME, atalla, inventory, json, mo, time):
    from atalla.runtime import molab_setup

    _ = (atalla, inventory)
    _started = time.time()
    _state = molab_setup.status()
    if _state["state"] != "READY" or not _state.get("extras"):
        _state = {**_state, **molab_setup.start()}
    while _state["state"] == "INSTALLING" or (_state["state"] == "READY" and molab_setup._locked(molab_setup.ROOT)):
        time.sleep(10)
        _state = molab_setup.status()
    if _state["state"] != "READY":
        raise RuntimeError(f"RAPIDS environment {_state['state']}: {_state.get('detail')}\n{_state.get('log_tail')}")
    _state = molab_setup.status()
    rapids_env = {"state": _state["state"], "overlay": _state["overlay"], "extras": _state.get("extras", []),
                  "lock_sha256": _state["lock_sha256"], "waited_s": round(time.time() - _started, 1)}
    (HOME / "rapids.json").write_text(json.dumps(rapids_env))
    mo.md(f"**RAPIDS 26.12 environment:** {rapids_env['state']} · `{rapids_env['overlay']}` · add-ons `{rapids_env['extras']}` · "
          f"waited {rapids_env['waited_s']} s")
    return (rapids_env,)


@app.cell
def _(HOME, SDK_VERSION, json, mo, os, rapids_env, sys):
    from atalla.engines import gpu_suite, rapids

    _worker = rapids.RapidsWorker(python=sys.executable, overlay=rapids_env["overlay"],
                                  extra_overlays=tuple(rapids_env["extras"]), timeout=300)
    _report = gpu_suite.run_suite(_worker, rows=20_000, seed=42, run_id=f"nb26-{os.urandom(4).hex()}",
                                  source="IMPORTED_NOTEBOOK_EVIDENCE", sdk_version=SDK_VERSION)
    suite = json.loads(_report.model_dump_json(by_alias=True))
    gpu_suite.validate_report(suite)
    (HOME / "gpu-suite.json").write_text(json.dumps(suite, indent=1))
    mo.vstack([mo.md(f"**GPU component suite:** {suite['summary']}"),
               mo.ui.table([{"library": o.get("library"), "operation": o.get("operation"), "status": o["status"],
                             "seconds": o.get("seconds"), "error": o.get("error_code")} for o in suite["operations"]],
                           selection=None, page_size=20)])
    return (suite,)


@app.cell
def _(HOME, atalla, csv, datetime, io, mo, random, sha256, timedelta, timezone):
    _ = atalla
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
    _buffer = io.StringIO()
    _writer = csv.DictWriter(_buffer, fieldnames=list(records[0]), lineterminator="\n")
    _writer.writeheader()
    _writer.writerows(records)
    csv_path = HOME / "support_sales.csv"
    csv_path.write_text(_buffer.getvalue())

    # independent reference in plain Python: nothing from the SDK, Polars or RAPIDS
    _unique = {tuple(r.values()): r for r in records}.values()
    reference = {"rows": len(records), "unique_rows": len(_unique), "duplicates": len(records) - len(_unique),
                 "null_region": sum(r["region"] == "" for r in records), "null_text": sum(r["text"] == "" for r in records),
                 "total_cents": sum(r["revenue_cents"] for r in _unique), "by_region": {}, "by_day": {}}
    for _r in _unique:
        for _key, _value in (("by_region", _r["region"] or "(missing)"), ("by_day", _r["created_at"][:10])):
            reference[_key][_value] = reference[_key].get(_value, 0) + _r["revenue_cents"]
    dataset_sha256 = sha256(csv_path)
    mo.md(f"**Dataset:** {reference['rows']:,} rows · {reference['duplicates']} exact duplicates · {reference['null_region']} missing region · "
          f"{reference['null_text']} missing text · total {reference['total_cents']} cents · CSV SHA-256 `{dataset_sha256[:16]}…`")
    return ISSUES, csv_path, dataset_sha256, records, reference


@app.cell
def _(HOME, ISSUES, atalla, csv_path, json, mo, sha256, time):
    import shutil

    from atalla import Dataset, Pipeline
    from atalla.quality.assess import assess

    workspace = HOME / "workspace"
    shutil.rmtree(workspace, ignore_errors=True)
    (workspace / "exports").mkdir(parents=True)
    shutil.copy(csv_path, workspace / "support_sales.csv")
    Dataset.from_csv(workspace / "support_sales.csv").to_polars().write_parquet(workspace / "raw.parquet")

    # a harmless knowledge base for retrieval: one short article per known issue
    with open(workspace / "kb.jsonl", "w") as _handle:
        for _category, _issues in sorted(ISSUES.items()):
            for _n, _issue in enumerate(_issues):
                _handle.write(json.dumps({"doc_id": f"{_category}-{_n}", "category": _category,
                                          "body": f"Help article about {_category}. When a customer says {_issue}, confirm the details, "
                                                  f"check the {_category} record, explain the next step and follow up within one day."}) + "\n")

    _t = time.perf_counter()
    _clean = (Pipeline(pipeline_id="support-clean").load(Dataset.from_csv(workspace / "support_sales.csv")).profile()
              .remove_duplicates().export("exports/clean.parquet").execute(workspace))
    _rag = (Pipeline(pipeline_id="support-rag").load(Dataset.from_jsonl(workspace / "kb.jsonl"))
            .rag_chunk("body", id_column="doc_id", max_words=40, overlap=5, metadata=["category"])
            .export("exports/rag.parquet").execute(workspace))
    quality = assess(workspace / "support_sales.csv", None, "text")
    pipelines = {"engine": "Atalla SDK CPU engines", "seconds": round(time.perf_counter() - _t, 3),
                 "clean_rows": Dataset.from_parquet(workspace / "exports/clean.parquet").to_polars().height,
                 "rag_chunks": Dataset.from_parquet(workspace / "exports/rag.parquet").to_polars().height,
                 "artifacts": [{"file": str(p.relative_to(workspace)), "bytes": p.stat().st_size, "sha256": sha256(p)}
                               for p in sorted((workspace / "exports").glob("*.parquet"))]}
    (HOME / "quality.json").write_text(json.dumps(quality, indent=1, default=str))
    mo.vstack([mo.md(f"**SDK pipelines (CPU):** {pipelines['clean_rows']:,} clean rows · {pipelines['rag_chunks']} RAG chunks · "
                     f"{pipelines['seconds']} s"),
               mo.ui.table(pipelines["artifacts"], selection=None), mo.accordion({"Data quality report": mo.json(quality)})])
    return pipelines, quality, workspace


@app.cell
def _(HOME, json, rapids_env, subprocess, sys):
    GPU_PROJECT = r'''
import json, sys, time
spec = json.loads(sys.argv[1])
sys.path[:0] = [spec["overlay"], *spec["extras"]]
from atalla.engines.rapids_worker import preload_nvidia_libs
preload_nvidia_libs()
import cudf, cupy, numpy as np
from cuml.feature_extraction.text import TfidfVectorizer
from cuml.linear_model import LogisticRegression
from cuvs.neighbors import brute_force
ws, out, timings, mark = spec["workspace"], {}, {}, [time.perf_counter()]
def tick(name):
    cupy.cuda.runtime.deviceSynchronize()
    now = time.perf_counter(); timings[name] = round(now - mark[0], 3); mark[0] = now
raw = cudf.read_parquet(ws + "/raw.parquet"); tick("read")
clean = raw.drop_duplicates(); tick("dedupe")
region = clean["region"].fillna("").replace("", "(missing)")
out["rows"], out["unique_rows"], out["duplicates"] = len(raw), len(clean), len(raw) - len(clean)
for key, column in (("null_region", "region"), ("null_text", "text")):
    out[key] = int((raw[column].isnull() | (raw[column].fillna("") == "")).sum())
out["total_cents"] = int(clean["revenue_cents"].sum())
def totals(keys):
    grouped = cudf.DataFrame({"k": keys, "v": clean["revenue_cents"]}).groupby("k")["v"].sum().sort_index().to_pandas()
    return {str(k): int(v) for k, v in grouped.items()}
out["by_region"] = totals(region)
out["by_day"] = totals(clean["created_at"].astype("str").str.slice(0, 10)); tick("aggregate")
# classifier: predict the ticket category from its text (templated synthetic text, so a high score is expected)
labelled = clean[clean["text"].fillna("") != ""].sort_values("ticket_id").reset_index(drop=True)
codes = labelled["category"].astype("category").cat.codes.astype("int32")
matrix = TfidfVectorizer().fit_transform(labelled["text"]).toarray().astype("float32")
split = int(len(labelled) * 0.8)
model = LogisticRegression().fit(matrix[:split], codes[:split])
predicted = cupy.asarray(getattr(model.predict(matrix[split:]), "values", model.predict(matrix[split:])))
truth = cupy.asarray(codes[split:].values)
counts = cupy.bincount(cupy.asarray(codes[:split].values))
out["classifier"] = {"train_rows": split, "test_rows": len(labelled) - split,
                     "accuracy": round(float((predicted == truth).mean()), 4),
                     "majority_baseline": round(float((truth == counts.argmax()).mean()), 4)}
tick("classifier")
# retrieval: TF-IDF vectors of the knowledge base, cuVS exact search, checked against NumPy
chunks = cudf.read_parquet(ws + "/exports/rag.parquet")
text_column = next(c for c in ("text", "chunk", "body") if c in chunks.columns)
queries = cudf.Series(["customer was charged twice", "parcel is late and tracking shows no update", "cannot sign in to the account",
                       "export button does nothing"])
expected = ["billing", "shipping", "account", "product"]
vectorizer = TfidfVectorizer()
base = vectorizer.fit_transform(chunks[text_column]).toarray().astype("float32")
asked = vectorizer.transform(queries).toarray().astype("float32")
distances, neighbors = brute_force.search(brute_force.build(base, metric="sqeuclidean"), asked, 3)
distances, neighbors = cupy.asnumpy(cupy.asarray(distances)), cupy.asnumpy(cupy.asarray(neighbors))
b, q = cupy.asnumpy(base), cupy.asnumpy(asked)
exact = np.sort(((q[:, None, :] - b[None, :, :]) ** 2).sum(axis=2), axis=1)[:, :3]
categories = chunks["category"].to_arrow().to_pylist()
ids_column = next((c for c in ("source_id", "doc_id", "chunk_id") if c in chunks.columns), chunks.columns[0])
ids = chunks[ids_column].astype("str").to_arrow().to_pylist()
texts = chunks[text_column].to_arrow().to_pylist()
out["retrieval"] = {"vectors": int(base.shape[0]), "dimensions": int(base.shape[1]),
                    "matches_numpy": bool(np.allclose(np.sort(distances, axis=1), exact, atol=1e-4)),
                    "top1_category_correct": sum(categories[int(row[0])] == want for row, want in zip(neighbors, expected)),
                    "queries": len(expected),
                    "results": [{"query": s, "hits": [{"id": ids[int(i)], "distance": round(float(d), 4), "text": texts[int(i)]}
                                                      for i, d in zip(row, dist)]}
                                for s, row, dist in zip(queries.to_arrow().to_pylist(), neighbors, distances)]}
tick("retrieval")
out["timings_s"] = timings
out["backend"] = {"cudf": cudf.__version__, "cuml": __import__("cuml").__version__, "cuvs": __import__("cuvs").__version__,
                  "gpu": cupy.cuda.runtime.getDeviceProperties(0)["name"].decode()}
print("RESULT " + json.dumps(out))
'''

    def run_gpu_project(workspace_path):
        spec = {"overlay": rapids_env["overlay"], "extras": rapids_env["extras"], "workspace": str(workspace_path)}
        done = subprocess.run([sys.executable, "-I", "-c", GPU_PROJECT, json.dumps(spec)], capture_output=True, text=True,
                              timeout=900, env={"PATH": "/usr/bin:/bin", "HOME": str(HOME)})
        lines = [line for line in done.stdout.splitlines() if line.startswith("RESULT ")]
        if done.returncode or not lines:
            raise RuntimeError(f"GPU project failed (exit {done.returncode}):\n{done.stderr[-2500:]}")
        return json.loads(lines[-1][7:])

    return (run_gpu_project,)


@app.cell
def _(HOME, json, mo, reference, run_gpu_project, workspace):
    import altair as alt
    import polars as pl

    gpu = run_gpu_project(workspace)
    checks = {key: gpu[key] == reference[key] for key in reference}
    (HOME / "gpu-project.json").write_text(json.dumps({"gpu": gpu, "reference": reference, "checks": checks}, indent=1))

    def _bars(mapping, name, title):
        frame = pl.DataFrame({name: list(mapping), "revenue": [v / 100 for v in mapping.values()]})
        return alt.Chart(frame, title=title, width=520).mark_bar().encode(x=alt.X(f"{name}:N", sort=None), y="revenue:Q",
                                                                         tooltip=[name, "revenue"])

    mo.vstack([
        mo.md(f"**GPU (cuDF / cuML / cuVS) equals the plain-Python reference on {sum(checks.values())}/{len(checks)} measures.** "
              f"Classifier accuracy {gpu['classifier']['accuracy']} (majority baseline {gpu['classifier']['majority_baseline']}). "
              f"cuVS matches NumPy: {gpu['retrieval']['matches_numpy']}; top-1 category "
              f"{gpu['retrieval']['top1_category_correct']}/{gpu['retrieval']['queries']}."),
        mo.ui.table([{"measure": k, "match": v} for k, v in checks.items()], selection=None),
        mo.ui.altair_chart(_bars(gpu["by_region"], "region", "Revenue by region (synthetic units)")),
        mo.ui.altair_chart(_bars(gpu["by_day"], "day", "Revenue by day (synthetic units)")),
        mo.ui.altair_chart(alt.Chart(pl.DataFrame({"step": list(gpu["timings_s"]), "seconds": list(gpu["timings_s"].values())}),
                                     title="Measured GPU step time (s)", width=520).mark_bar().encode(x="seconds:Q", y=alt.Y("step:N", sort=None))),
    ])
    return alt, checks, gpu, pl


@app.cell
def _(HF, HOME, VLLM_LOCK_SHA256, VLLM_SHA256, VLLM_WHEEL, gpu, installed, json, mo, pip, sha256, time, urllib):
    import re

    _ = gpu
    _record = HOME / "install-vllm.json"
    _norm = lambda name: re.sub(r"[-_.]+", "-", name).lower()
    if _record.is_file() and installed().get("vllm") == "0.25.1+atalla.sm120.1":
        vllm_install = json.loads(_record.read_text())
    else:
        _before = {_norm(k): v for k, v in installed().items()}
        _lock = HOME / "requirements-vllm.lock"
        _wheel = HOME / VLLM_WHEEL
        for _path, _want in ((_lock, VLLM_LOCK_SHA256), (_wheel, VLLM_SHA256)):
            if not _path.is_file() or sha256(_path) != _want:
                urllib.request.urlretrieve(f"{HF}/{urllib.parse.quote(_path.name)}", _path)
            if sha256(_path) != _want:
                raise RuntimeError(f"checksum mismatch for {_path.name}")
        _blocks, _keep, _conflicts = re.split(r"\n(?=\S)", _lock.read_text()), [], []
        for _block in _blocks:
            _match = re.match(r"([A-Za-z0-9_.-]+)==([^\s\\;]+)", _block)
            if not _match:
                continue
            _have = _before.get(_norm(_match[1]))
            if _have is None:
                _keep.append(_block.rstrip())
            elif _have != _match[2]:
                _conflicts.append(f"{_match[1]}: platform {_have}, lock {_match[2]}")
        if _conflicts:
            raise RuntimeError(f"the lock would change platform packages: {_conflicts}")
        (HOME / "requirements-vllm.missing.lock").write_text("\n".join(_keep) + "\n")
        _t = time.time()
        for _args in (["--require-hashes", "--only-binary", ":all:", "-r", str(HOME / "requirements-vllm.missing.lock")], [str(_wheel)]):
            _done = pip("install", "--no-deps", *_args)
            if _done.returncode:
                raise RuntimeError(_done.stderr[-2000:])
        _after = {_norm(k): v for k, v in installed().items()}
        vllm_install = {"wheel_sha256": sha256(_wheel), "lock_sha256": sha256(_lock), "locked_packages_added": len(_keep),
                        "seconds": round(time.time() - _t, 1), "version": _after.get("vllm"),
                        "platform_changed": sorted(k for k, v in _before.items() if _after.get(k) != v)}
        _record.write_text(json.dumps(vllm_install, indent=1))
    mo.md(f"**Atalla vLLM:** `{vllm_install['version']}` · wheel `{vllm_install['wheel_sha256'][:16]}…` · "
          f"{vllm_install['locked_packages_added']} hash-locked packages added · platform changed: `{vllm_install['platform_changed'] or 'none'}`")
    return (vllm_install,)


@app.cell
def _(HOME, MODEL, Path, REVISION, gpu, json, mo, os, rapids_env, subprocess, sys, time, vllm_install, workspace):
    LLM = r'''
import json, statistics, subprocess, sys, time, uuid
spec = json.loads(sys.argv[1])
from atalla.inference import admission
from atalla.inference.config import InferenceConfig
from atalla.inference.engine import VllmEngine, collect
from atalla.inference.protocol import ChatRequest

def vram():
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=30).stdout.strip())

def request(text, tokens=200, **extra):
    return ChatRequest(request_id=uuid.uuid4().hex, workspace_id="nb26", model_id=spec["model"],
                       messages=[{"role": "user", "content": text}], max_tokens=tokens, temperature=0.0, **extra)

out = {"admission_problems": admission.check(), "vram_before_mib": vram()}
engine = VllmEngine(InferenceConfig(model_id=spec["model"], revision=spec["revision"], dtype="float16",
                                    max_model_len=4096, gpu_memory_utilization=0.45))
try:
    t = time.perf_counter(); engine.load(); out["load_s"] = round(time.perf_counter() - t, 2)
    out["vram_loaded_mib"] = vram()
    tokenizer = engine._backend._tokenizer

    def measure(text, tokens=200):
        started, stamps, parts, item = time.perf_counter(), [], [], request(text, tokens)
        for delta in engine.stream(item):
            stamps.append(time.perf_counter()); parts.append(delta.text)
        total, answer = time.perf_counter() - started, "".join(parts)
        count = len(tokenizer(answer, add_special_tokens=False)["input_ids"])
        gaps = [b - a for a, b in zip(stamps, stamps[1:])]
        return {"ttft_s": round(stamps[0] - started, 4), "total_s": round(total, 3), "output_tokens": count, "deltas": len(stamps),
                "tokens_per_s": round(count / total, 1), "inter_delta_ms": round(1000 * statistics.mean(gaps), 2) if gaps else None,
                "finish": engine.finish_reason(item.request_id), "text": answer[:600]}

    out["first_request"] = measure("Explain in three sentences why duplicate rows distort revenue totals.")
    warm = [measure("List four checks for a support ticket dataset.", 120) for _ in range(10)]
    out["warm"] = {"runs": len(warm), "ttft_median_s": statistics.median(w["ttft_s"] for w in warm),
                   "tokens_per_s_median": statistics.median(w["tokens_per_s"] for w in warm),
                   "identical_text": len({w["text"] for w in warm}) == 1}

    item, seen = request("Count from 1 to 400, one number per line.", 1000), []
    t = time.perf_counter()
    for delta in engine.stream(item):
        seen.append(delta.text)
        if len(seen) == 12:
            engine.cancel(item.request_id); cancelled_at = time.perf_counter()
    out["cancel"] = {"was_cancelled": engine.was_cancelled(item.request_id), "deltas_received": len(seen),
                     "stop_latency_s": round(time.perf_counter() - cancelled_at, 3)}
    out["after_cancel"] = measure("Reply with the single word: ready", 20)

    schema = {"type": "object", "additionalProperties": False, "required": ["category", "priority", "summary"],
              "properties": {"category": {"enum": ["billing", "shipping", "account", "product"]},
                             "priority": {"enum": ["low", "medium", "high"]}, "summary": {"type": "string", "maxLength": 160}}}
    raw = engine._backend.generate_json([{"role": "user", "content": "Classify this ticket: I was charged twice this month."}],
                                        schema, 200, lambda: False)
    import jsonschema
    value = json.loads(raw); jsonschema.validate(value, schema)
    out["structured"] = {"valid": True, "value": value, "category_correct": value["category"] == "billing"}

    grounded = spec["context"]
    out["rag_answer"] = measure("Using only this help article, say what to do next in two sentences.\n" + grounded, 120)

    worker = subprocess.run(spec["coexist"], capture_output=True, text=True, timeout=600, env={"PATH": "/usr/bin:/bin", "HOME": spec["home"]})
    lines = [l for l in worker.stdout.splitlines() if l.startswith("RESULT ")]
    out["coexistence"] = {"rapids_exit": worker.returncode, "vram_with_model_mib": vram(),
                          "same_total_cents": bool(lines) and json.loads(lines[-1][7:])["total_cents"] == spec["total_cents"]}
    out["after_coexistence"] = measure("Reply with the single word: ready", 20)
finally:
    engine.close()
print("RESULT " + json.dumps(out))
'''
    _ = vllm_install
    _coexist_code = ("import json,sys; sys.path[:0]=[sys.argv[1]]; import cudf; "
                     "d=cudf.read_parquet(sys.argv[2]).drop_duplicates(); "
                     "print('RESULT '+json.dumps({'total_cents': int(d['revenue_cents'].sum())}))")
    _spec = {"model": MODEL, "revision": REVISION, "home": str(HOME), "total_cents": gpu["total_cents"],
             "context": gpu["retrieval"]["results"][0]["hits"][0]["text"],
             "coexist": [sys.executable, "-I", "-c", _coexist_code, rapids_env["overlay"], str(workspace / "raw.parquet")]}
    _env = {"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/tmp")}
    # A detached worker: a model load can outlast a remote execution call. Run this cell again to collect the result.
    _log, _err, _pid = HOME / "llm.out", HOME / "llm.err", HOME / "llm.pid"

    def _running():
        try:
            return b"atalla.inference" in Path(f"/proc/{int(_pid.read_text())}/cmdline").read_bytes()
        except (OSError, ValueError):
            return False

    def _result():
        lines = [line for line in (_log.read_text().splitlines() if _log.is_file() else []) if line.startswith("RESULT ")]
        return json.loads(lines[-1][7:]) if lines else None

    if _result() is None and not _running():
        with open(_log, "w") as _out, open(_err, "w") as _errors:
            _pid.write_text(str(subprocess.Popen([sys.executable, "-I", "-u", "-c", LLM, json.dumps(_spec)], stdout=_out,
                                                 stderr=_errors, env=_env, start_new_session=True).pid))
    _deadline = time.time() + 80
    while _result() is None and _running() and time.time() < _deadline:
        time.sleep(2)
    mo.stop(_result() is None and _running(), mo.md("The model worker is still running. **Run this cell again** to collect it."))
    llm = _result()
    if llm is None:
        raise RuntimeError(f"inference failed:\n{_err.read_text()[-3000:]}")
    if _running():
        mo.stop(True, mo.md("The model worker is shutting down. Run this cell again."))
    llm["vram_after_exit_mib"] = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                                    capture_output=True, text=True, timeout=30).stdout.strip())
    (HOME / "llm.json").write_text(json.dumps(llm, indent=1))
    mo.vstack([mo.md(f"**{MODEL}** · load {llm['load_s']} s · first TTFT {llm['first_request']['ttft_s']} s · warm median TTFT "
                     f"{llm['warm']['ttft_median_s']} s, {llm['warm']['tokens_per_s_median']} tokens/s · cancel stopped in "
                     f"{llm['cancel']['stop_latency_s']} s · JSON valid {llm['structured']['valid']} · VRAM "
                     f"{llm['vram_before_mib']} → {llm['vram_loaded_mib']} → {llm['vram_after_exit_mib']} MiB"), mo.json(llm)])
    return (llm,)


@app.cell
def _(HOME, checks, dataset_sha256, gpu, inventory, io, json, llm, mo, pipelines, quality, rapids_env, reference, sdk_install,
      suite, time, vllm_install, zipfile):
    evidence = {"schema": "atalla.notebook26/1", "source": "IMPORTED_NOTEBOOK_EVIDENCE",
                "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "sdk_install": sdk_install,
                "inventory": inventory, "rapids": rapids_env, "suite": suite, "dataset_sha256": dataset_sha256,
                "reference": reference, "gpu_project": gpu, "checks": checks, "pipelines": pipelines, "quality": quality,
                "vllm_install": vllm_install, "llm": llm}
    _payload = json.dumps(evidence, indent=1, sort_keys=True, default=str)
    (HOME / "evidence.json").write_text(_payload)
    _buffer = io.BytesIO()
    with zipfile.ZipFile(_buffer, "w", zipfile.ZIP_DEFLATED) as _zip:
        _zip.writestr("evidence.json", _payload)
        _zip.writestr("gpu-analytics-suite.json", json.dumps(suite, indent=1))
    mo.download(data=_buffer.getvalue(), filename="atalla-nb26-evidence.zip", mimetype="application/zip", label="Download the evidence")
    return


@app.cell
def _(mo):
    connect_code = mo.ui.text(kind="password", label="Atalla connect code (from Studio, GPU analytics)", full_width=True)
    connect = mo.ui.run_button(label="Connect Studio")
    disconnect = mo.ui.run_button(label="Stop the Studio worker")
    mo.vstack([mo.md("**Atalla Studio.** On https://atalla-ai-studio.web.app/app press **Connect molab GPU**, copy the code and paste it "
                     "in this password field. Nothing runs on your computer."), connect_code, mo.hstack([connect, disconnect], justify="start")])
    return connect, connect_code, disconnect


@app.cell
def _(connect, connect_code, disconnect, mo, sdk_install):
    from atalla.runtime import cloud_worker

    _ = sdk_install
    if disconnect.value:
        cloud_worker.stop()
    elif connect.value:
        mo.stop(not connect_code.value, mo.md("Paste the connect code first."))
        try:
            cloud_worker.start(connect_code.value)
        except cloud_worker.CloudError as problem:
            mo.stop(True, mo.md(f"Not connected: {problem}"))
    mo.md(f"**Studio worker:** {cloud_worker.status()['state']}")
    return


if __name__ == "__main__":
    app.run()
