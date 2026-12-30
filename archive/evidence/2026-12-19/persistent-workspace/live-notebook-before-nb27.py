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
def _():
    # %% 01 — imports, configuration, new run directory
    # ATALLA NOTEBOOK 26 — manual Python 3.13 cells (a18), RAPIDS lock recovery revision.
    # Use this full script instead of the older AUTORUN conversion in notebook (2)(1).ipynb.
    # In molab: paste each numbered # %% block into a SEPARATE Python cell.
    # Run in order, with a GPU attached. Do not paste the complete file as one cell.
    # No main(), no Docker, no new venv, no autorun flag, no Pair or publishing tokens.
    # The existing interpreter may be /tmp/uv-venv/bin/python: molab owns it.
    # Each cell performs a bounded interactive step. No external relay/server is started.
    import csv
    import hashlib
    import io
    import json
    import os
    import random
    import re
    import shutil
    import signal
    import subprocess
    import sys
    import time
    import urllib.parse
    import urllib.request
    import uuid
    import zipfile
    from datetime import datetime, timedelta, timezone
    from importlib import metadata
    from pathlib import Path
    import marimo as mo

    if sys.version_info[:2] != (3, 13):
        raise RuntimeError("Run on molab Python 3.13.")
    SDK_VERSION = "0.1.0a18"
    PYPI = "https://pypi.org/simple"
    HF = "https://huggingface.co/waqasm86/Atalla-AI/resolve/29b72a76984a07c556a21a3e16985cec37d44c96"
    VLLM_VERSION = "0.25.1+atalla.sm120.1"
    VLLM_WHEEL = "vllm-0.25.1+atalla.sm120.1-cp313-cp313-linux_x86_64.whl"
    VLLM_SHA256 = "824cfaf48f1c9f31c690525067b00fb0b05b3f35d166ff136ee239c1c863dcc9"
    VLLM_LOCK_SHA256 = "dc44b3e75786cf7968651234eb73e113121d4f19c1bc0b860020d28b88d2e625"
    MODEL = "Qwen/Qwen3.5-4B"
    REVISION = "c7429d5a8ed57f4a9cfdaf1af76a8943eba0ae97"
    RUN_ID = "nb26-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    BASE = Path("/marimo/atalla-nb26-manual")
    HOME = BASE / RUN_ID
    CACHE = BASE / "verified-downloads"
    HOME.mkdir(parents=True, exist_ok=False)
    CACHE.mkdir(parents=True, exist_ok=True)

    def sha256(path):
        with open(path, "rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()

    def norm(name):
        return re.sub(r"[-_.]+", "-", name).lower()

    def installed():
        return {norm(d.metadata["Name"]): d.version for d in metadata.distributions() if d.metadata["Name"]}

    def shell(*command, timeout=1800):
        return subprocess.run(list(command), capture_output=True, text=True, timeout=timeout)

    def pip(*args, timeout=1800):
        return shell(sys.executable, "-m", "pip", "--disable-pip-version-check", *args, timeout=timeout)

    def save_json(name, value):
        path = HOME / name
        path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
        return path

    def require_clean_pip():
        result = pip("check")
        if result.returncode:
            raise RuntimeError("pip check failed; do not force upgrades. " + result.stdout[-1500:])
        return result.stdout.strip()

    def child_env():
        # Public artifacts/models only; never pass publishing credentials to workers.
        env = {k: v for k, v in os.environ.items() if k in {
            "PATH", "HOME", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES",
            "HF_HOME", "HF_HUB_CACHE", "XDG_CACHE_HOME", "TMPDIR", "SSL_CERT_FILE",
            "REQUESTS_CA_BUNDLE", "HF_HUB_OFFLINE"
        }}
        env.setdefault("PATH", "/usr/bin:/bin")
        env.setdefault("HOME", str(Path.home()))
        env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        env["OMP_NUM_THREADS"] = "2"
        env["TOKENIZERS_PARALLELISM"] = "false"
        return env

    def run_worker(code, spec, label, timeout):
        # Synchronous, bounded subprocess. Kill its process group on timeout/interrupt.
        # -I isolates the worker from accidental PYTHONPATH shadowing.
        log = HOME / (label + ".out")
        err = HOME / (label + ".err")
        with log.open("w") as stdout, err.open("w") as stderr:
            proc = subprocess.Popen([sys.executable, "-I", "-u", "-c", code, json.dumps(spec)],
                                    stdout=stdout, stderr=stderr, env=child_env(), start_new_session=True)
            try:
                deadline = time.monotonic() + timeout
                print(f"{label}: worker started; see {log.name} / {err.name}", flush=True)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(label, timeout)
                    try:
                        rc = proc.wait(timeout=min(20, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        print(f"{label}: still running; {int(max(0, deadline-time.monotonic()))} s remaining", flush=True)
            except BaseException:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=15)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
                raise
        lines = [line[7:] for line in log.read_text(errors="replace").splitlines() if line.startswith("RESULT ")]
        if rc or not lines:
            raise RuntimeError(f"{label} failed: exit {rc}. See {err.name} in {HOME}.")
        return json.loads(lines[-1])

    print("Run:", RUN_ID)
    print("Existing interpreter:", sys.executable)
    print("Output:", HOME)
    print("Free disk GiB:", round(shutil.disk_usage(BASE).free / 2**30, 1))
    return (
        BASE,
        CACHE,
        HF,
        HOME,
        MODEL,
        PYPI,
        Path,
        REVISION,
        RUN_ID,
        SDK_VERSION,
        VLLM_LOCK_SHA256,
        VLLM_SHA256,
        VLLM_VERSION,
        VLLM_WHEEL,
        csv,
        datetime,
        installed,
        io,
        json,
        metadata,
        mo,
        norm,
        os,
        pip,
        random,
        re,
        require_clean_pip,
        run_worker,
        save_json,
        sha256,
        shell,
        shutil,
        sys,
        time,
        timedelta,
        timezone,
        urllib,
        uuid,
        zipfile,
    )


@app.cell
def _(
    HOME,
    PYPI,
    SDK_VERSION,
    installed,
    json,
    norm,
    pip,
    require_clean_pip,
    save_json,
    urllib,
):
    # %% 02 — public PyPI SDK, guard platform dependencies
    def install_sdk():
        before = installed()
        baseline = require_clean_pip()
        selected = {"atalla", "atalla-ai"}
        for name in selected:
            if name in before and before[name] != SDK_VERSION:
                raise RuntimeError(f"{name} already has {before[name]}; use a fresh notebook rather than replacing it.")
        status = "already-installed"
        plan = {}
        if any(before.get(n) != SDK_VERSION for n in selected):
            report = HOME / "pip-plan.json"
            dry = pip("--isolated", "install", "--dry-run", "--index-url", PYPI, "--only-binary=:all:",
                      "--report", str(report), f"atalla=={SDK_VERSION}")
            if dry.returncode:
                raise RuntimeError("PyPI resolution failed; inspect the environment, do not force installation.")
            for item in json.loads(report.read_text())["install"]:
                name = norm(item["metadata"]["name"])
                info = item["download_info"]
                if urllib.parse.urlsplit(info["url"]).hostname not in {"files.pythonhosted.org", "pypi.org"}:
                    raise RuntimeError("SDK resolution did not use the public PyPI artifact host.")
                plan[name] = {"version": item["metadata"]["version"],
                              "sha256": info["archive_info"]["hashes"]["sha256"]}
            if set(plan) - selected or any(v["version"] != SDK_VERSION for v in plan.values()):
                raise RuntimeError("Resolver wants changes outside the two exact SDK packages: " + str(plan))
            # No dependencies are modified, even if the index changes between plan and install.
            sdk_lock = HOME / "sdk-public-wheel.lock"
            sdk_lock.write_text("\n".join(f"{name}=={value['version']} --hash=sha256:{value['sha256']}" for name,value in sorted(plan.items()))+"\n")
            if plan:
                done = pip("--isolated", "install", "--index-url", PYPI, "--only-binary=:all:", "--no-deps",
                           "--require-hashes", "-r", str(sdk_lock))
                if done.returncode:
                    raise RuntimeError("SDK install failed; inspect molab package state.")
            status = "installed-from-public-PyPI"
        after = installed()
        changed = sorted(k for k,v in before.items() if k not in selected and after.get(k) != v)
        if changed or any(after.get(n) != SDK_VERSION for n in selected):
            raise RuntimeError(f"Unexpected environment change: {changed}")
        post = require_clean_pip()
        import atalla
        if atalla.__version__ != SDK_VERSION:
            raise RuntimeError("SDK module in memory differs from installed distribution. Restart this kernel.")
        result = {"mode": status, "index": PYPI, "version": atalla.__version__,
                  "import_path": atalla.__file__, "plan": plan, "platform_changed": changed,
                  "pip_check_before": baseline, "pip_check_after": post,
                  "added": sorted(k for k in after if k not in before)}
        save_json("install-sdk.json", result)
        return result

    sdk_install = install_sdk()
    print(json.dumps(sdk_install, indent=2))
    return (sdk_install,)


@app.cell
def _(BASE, Path, installed, json, os, save_json, shell, shutil):
    # %% 03 — GPU and effective resources
    def inspect_gpu():
        import platform
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Enable the NVIDIA GPU in molab, then rerun this cell.")
        result = shell("nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used",
                       "--format=csv,noheader", timeout=30)
        if result.returncode:
            raise RuntimeError("nvidia-smi failed")
        capability = list(torch.cuda.get_device_capability(0))
        if capability != [12, 0] or torch.version.cuda != "13.0" or torch.__version__ != "2.11.0+cu130":
            raise RuntimeError(f"Expected SM120/CUDA 13.0/PyTorch 2.11.0+cu130, found {capability}/{torch.version.cuda}/{torch.__version__}.")
        def read_limit(path):
            p = Path(path)
            return p.read_text().strip() if p.is_file() else None
        inventory = {
            "python": platform.python_version(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "compute_capability": capability, "gpu": result.stdout.strip(),
            "cpu_affinity": len(os.sched_getaffinity(0)),
            "cgroup_cpu_max": read_limit("/sys/fs/cgroup/cpu.max"),
            "cgroup_memory_max": read_limit("/sys/fs/cgroup/memory.max"),
            "host_ram_gib": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
            "free_disk_gib": round(shutil.disk_usage(BASE).free / 2**30, 1),
            "packages": {n: installed().get(n) for n in ("marimo","torch","numpy","numba","duckdb","polars","pyarrow","transformers")}
        }
        save_json("inventory.json", inventory)
        return inventory

    inventory = inspect_gpu()
    print(json.dumps(inventory, indent=2))
    return (inventory,)


@app.cell
def _(
    BASE,
    Path,
    SDK_VERSION,
    inventory,
    json,
    re,
    save_json,
    sdk_install,
    time,
    uuid,
):
    # %% 04 — recover RAPIDS 26.12 without deleting or bypassing trust checks
    def prepare_rapids(sdk_info, gpu_info, timeout=7200):
        from atalla.runtime import molab_setup
        import fcntl

        if sdk_info["version"] != SDK_VERSION or gpu_info["compute_capability"] != [12, 0]:
            raise RuntimeError("Run the exact SDK and GPU inventory cells first.")
        started = time.monotonic()
        deadline = started + timeout
        expected = molab_setup.lock_sha256()
        provenance = {"sdk_version": SDK_VERSION, "expected_lock_sha256": expected,
                      "observed_candidates": [], "attempts": []}

        # ROOT contains logs/stage/lock; OVERLAY and EARLIER_OVERLAYS contain packages.
        # Never remove ROOT, delete any previous overlay, or synthesize its marker.
        # A notebook-owned cross-process lock serializes this recovery and its add-on.
        recovery_root = BASE / "rapids-recovery"
        recovery_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if recovery_root.is_symlink():
            raise RuntimeError("Unexpected recovery root symlink; refusing to install.")
        def snapshot(state):
            path = Path(state["overlay"])
            marker = path / molab_setup.MARKER
            actual = None
            # Inspect only the marker of a real, non-symlink directory. Never execute it.
            if path.is_dir() and not path.is_symlink() and marker.is_file() and not marker.is_symlink():
                observed = marker.read_text(errors="replace").strip()
                actual = observed if re.fullmatch(r"[0-9a-fA-F]{64}", observed) else "INVALID_MARKER_FORMAT"
            return {"state": state["state"], "overlay": str(path), "detail": state.get("detail"),
                    "observed_marker": actual, "expected_marker": expected}

        def fail(message, state=None, root=None):
            provenance["error"] = message
            if state is not None:
                provenance["last_state"] = snapshot(state)
            if root is not None:
                provenance["installer_log"] = str(root / "install.log")
            save_json("rapids-setup-diagnostic.json", provenance)
            detail = (state or {}).get("detail") or ""
            tail = (state or {}).get("log_tail") or ""
            location = str(root / "install.log") if root is not None else "(no installer started)"
            raise RuntimeError(f"{message}\n{detail}\nInstaller log: {location}\n{tail}")

        def wait_ready(target, root, owned=False):
            # The SDK retains the install lock until the main overlay and optional cuCIM
            # checks have finished. READY alone can arrive while cuCIM is still working.
            last = None
            while True:
                state = molab_setup.status(overlay=str(target), root=root)
                locked = molab_setup._locked(root)
                key = (state["state"], locked)
                if key != last or locked:
                    print(f"RAPIDS {state['state']} · installer active={locked} · "
                          f"elapsed={int(time.monotonic()-started)}s · {target}", flush=True)
                    last = key
                if state["state"] == "READY" and not locked:
                    return state
                if state["state"] == "UNTRUSTED":
                    fail("Target overlay is untrusted; no marker is changed or bypassed.", state, root)
                if not locked and state["state"] != "INSTALLING":
                    fail("RAPIDS installer did not publish a trusted overlay.", state, root)
                if time.monotonic() >= deadline:
                    if owned and locked:
                        molab_setup.cancel(root=root)
                    fail("RAPIDS setup timed out. Only a worker started by this cell may be cancelled.", state, root)
                time.sleep(15)

        with (recovery_root / "notebook-recovery.lock").open("a") as guard:
            try:
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                fail("Another Notebook 26 recovery is active. Wait for it; do not delete its lock.")
            # Don't race the standard SDK installer or its shared cuCIM add-on.
            if molab_setup._locked(molab_setup.ROOT):
                fail("The original SDK installer is still active. Let it finish before rerunning.",
                     molab_setup.status(), molab_setup.ROOT)
            # Explicit status calls diagnose each location separately (default status may
            # return the last untrusted earlier overlay, not the first).
            candidates = [molab_setup.OVERLAY, *molab_setup.EARLIER_OVERLAYS]
            trusted = None
            for candidate in candidates:
                st = molab_setup.status(overlay=candidate, root=molab_setup.ROOT)
                provenance["observed_candidates"].append(snapshot(st))
                if trusted is None and st["state"] == "READY":
                    candidate_path = Path(candidate)
                    if not candidate_path.is_symlink() and not (candidate_path.stat().st_mode & 0o022):
                        trusted = (candidate_path, molab_setup.ROOT, st)
            # Stable lock-keyed cache in our own directory; if that path is untrusted,
            # pick a new path/root rather than overwriting or deleting the old one.
            target = recovery_root / ("overlay-" + expected[:16])
            root = recovery_root / ("setup-" + expected[:16])
            if root.is_symlink():
                fail("Unexpected installer root symlink; refusing to use it.")
            st = molab_setup.status(overlay=str(target), root=root)
            provenance["observed_candidates"].append(snapshot(st))
            if molab_setup._locked(root):
                st = wait_ready(target, root, owned=False)
                trusted = (target, root, st)
            elif trusted is None and st["state"] == "READY" and not target.is_symlink() and not (target.stat().st_mode & 0o022):
                trusted = (target, root, st)

            if trusted is None:
                if target.exists() or target.is_symlink():
                    suffix = uuid.uuid4().hex[:12]
                    target = recovery_root / ("overlay-" + expected[:16] + "-" + suffix)
                    root = recovery_root / ("setup-" + expected[:16] + "-" + suffix)
                # SDK performs hash-locked pip --target + actual GPU verification before
                # atomically publishing the directory and writing its own trust marker.
                print("Preserving existing overlays; installing into:", target, flush=True)
                provenance["attempts"].append({"overlay":str(target), "root":str(root)})
                save_json("rapids-setup-diagnostic.json", provenance)
                launched = molab_setup.start(overlay=str(target), root=root)
                owned = bool(launched.get("started"))
                if not owned and launched["state"] not in ("INSTALLING", "READY"):
                    fail("Could not start a verified RAPIDS installation.", launched, root)
                try:
                    st = wait_ready(target, root, owned=owned)
                except KeyboardInterrupt:
                    if owned and molab_setup._locked(root):
                        molab_setup.cancel(root=root)
                    raise
            else:
                target, root, st = trusted
                print("Reusing trusted RAPIDS overlay:", target, flush=True)
                # A missing optional add-on can be installed by the SDK alone. An existing
                # untrusted add-on is deliberately not removed or replaced.
                addon = Path(molab_setup.CUCIM)
                if not st.get("extras") and not addon.exists() and not addon.is_symlink():
                    launched = molab_setup.start(overlay=str(target), root=root)
                    if launched.get("started"):
                        try:
                            st = wait_ready(target, root, owned=True)
                        except KeyboardInterrupt:
                            if molab_setup._locked(root):
                                molab_setup.cancel(root=root)
                            raise
                    elif launched.get("detail"):
                        print("Optional cuCIM not started:", launched["detail"])
            # cuCIM is optional. The SDK independently verifies it and won't overwrite
            # an untrusted existing add-on; report absence rather than forcing it.
            from atalla.engines.rapids import checked_overlay
            checked_overlay(target)
            final = molab_setup.status(overlay=str(target), root=root)
            if final["state"] != "READY" or final["lock_sha256"] != expected:
                fail("Final SDK trust check failed.", final, root)
            extras = []
            for extra in final.get("extras", []):
                try:
                    checked_overlay(extra)
                    if not Path(extra).is_symlink():
                        extras.append(str(extra))
                except Exception as exc:
                    print("Skipping unusable optional cuCIM overlay:", type(exc).__name__)
            result = {"state":"READY", "overlay":str(target), "extras":extras,
                      "lock_sha256":expected, "installer_root":str(root),
                      "cucim_status":"AVAILABLE" if extras else "NOT_AVAILABLE_OPTIONAL",
                      "waited_s":round(time.monotonic()-started,1)}
            provenance["final"] = result
            save_json("rapids-setup-diagnostic.json", provenance)
            save_json("rapids.json", result)
            return result

    rapids_env = prepare_rapids(sdk_install, inventory)
    print(json.dumps(rapids_env, indent=2))
    return (rapids_env,)


@app.cell
def _(HOME, RUN_ID, SDK_VERSION, json, mo, rapids_env, save_json, sys):
    # %% 05 — GPU component suite; Studio report available immediately
    def measure_suite():
        from atalla.engines import gpu_suite, rapids

        _worker = rapids.RapidsWorker(python=sys.executable, overlay=rapids_env["overlay"],
                                      extra_overlays=tuple(rapids_env["extras"]), timeout=300)
        _report = gpu_suite.run_suite(_worker, rows=20_000, seed=42, run_id=RUN_ID,
                                      source="IMPORTED_NOTEBOOK_EVIDENCE", sdk_version=SDK_VERSION)
        suite = json.loads(_report.model_dump_json(by_alias=True))
        gpu_suite.validate_report(suite)
        save_json("gpu-analytics-suite.json", suite)
        print(f"**GPU component suite:** {suite['summary']}")
        for o in suite["operations"]:
            print(o.get("library"), o.get("operation"), o["status"], o.get("seconds"), o.get("error_code"))
        return suite

    suite = measure_suite()
    mo.download(data=(HOME / "gpu-analytics-suite.json").read_bytes(),
                filename="gpu-analytics-suite.json", label="Download Studio GPU report now")


@app.cell
def _(HOME, csv, datetime, io, random, save_json, sha256, timedelta, timezone):
    # %% 06 — deterministic synthetic dataset (20,000 rows)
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
    save_json("cpu-reference.json", {"dataset_sha256":dataset_sha256, "reference":reference})
    print(f"**Dataset:** {reference['rows']:,} rows · {reference['duplicates']} exact duplicates · {reference['null_region']} missing region · "
          f"{reference['null_text']} missing text · total {reference['total_cents']} cents · CSV SHA-256 `{dataset_sha256[:16]}…`")

    return ISSUES, csv_path, dataset_sha256, reference


@app.cell
def _(HOME, ISSUES, csv_path, json, save_json, sha256, shutil, time, uuid):
    # %% 07 — CPU SDK pipelines, quality and RAG preparation
    def prepare_project():
        from atalla import Dataset, Pipeline
        from atalla.quality.assess import assess

        workspace = HOME / ("workspace-" + uuid.uuid4().hex[:8])
        (workspace / "exports").mkdir(parents=True, exist_ok=False)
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
        save_json("pipelines.json", pipelines)
        print(f"**SDK pipelines (CPU):** {pipelines['clean_rows']:,} clean rows · {pipelines['rag_chunks']} RAG chunks · {pipelines['seconds']} s")
        for a in pipelines["artifacts"]:
            print(a)
        print(json.dumps(quality, indent=1, default=str))
        save_json('project-files.json', {'files': [{'relative':str(p.relative_to(HOME)), 'name':name, 'sha256':sha256(p)} for p,name in [(workspace/'raw.parquet','support_sales.parquet'), (workspace/'exports/clean.parquet','support_sales_clean.parquet'), (workspace/'exports/rag.parquet','support_rag.parquet'), (workspace/'kb.jsonl','kb.jsonl')]]})
        return workspace, quality, pipelines

    workspace, quality, pipelines = prepare_project()
    return (workspace,)


@app.cell
def _(
    dataset_sha256,
    json,
    rapids_env,
    reference,
    run_worker,
    save_json,
    workspace,
):
    # %% 08 — actual cuDF, cuML, cuVS project worker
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
    prediction = model.predict(matrix[split:])
    predicted = cupy.asarray(getattr(prediction, "values", prediction))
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

    gpu_project_spec = {"overlay": rapids_env["overlay"], "extras": rapids_env["extras"], "workspace": str(workspace)}
    gpu = run_worker(GPU_PROJECT, gpu_project_spec, "gpu-project", timeout=1200)
    checks = {key: gpu[key] == reference[key] for key in reference}
    save_json("gpu-project.json", {"gpu": gpu, "reference": reference, "checks": checks, "dataset_sha256": dataset_sha256})
    print(json.dumps({"checks": checks, "classifier": gpu["classifier"], "retrieval": gpu["retrieval"],
                      "timings_s": gpu["timings_s"], "backend": gpu["backend"]}, indent=2))
    if not all(checks.values()) or not gpu["retrieval"]["matches_numpy"]:
        raise RuntimeError("GPU correctness check failed; report saved. Do not qualify this run.")
    return checks, gpu


@app.cell
def _(checks, gpu, mo):
    # %% 09 — display measured project charts
    import altair as alt
    import polars as pl

    def project_charts():
        def revenue_chart(mapping, field, title, line=False):
            entries = sorted(mapping.items()) if line else list(mapping.items())
            data = pl.DataFrame({field: [x[0] for x in entries], "revenue": [x[1]/100 for x in entries]})
            chart = alt.Chart(data, title=title, width=540)
            chart = chart.mark_line(point=True) if line else chart.mark_bar()
            return chart.encode(x=alt.X(field+":N", sort=None), y="revenue:Q", tooltip=[field,"revenue"])
        timing = alt.Chart(pl.DataFrame({"step": list(gpu["timings_s"]), "seconds": list(gpu["timings_s"].values())}),
                           title="Measured GPU operation time (seconds)", width=540).mark_bar().encode(x="seconds:Q",y="step:N")
        accuracy = alt.Chart(pl.DataFrame({"metric":["Classifier","Majority baseline"],
            "accuracy":[gpu["classifier"]["accuracy"],gpu["classifier"]["majority_baseline"]]}),
            title="Synthetic classification only",width=540).mark_bar().encode(x="metric:N",y=alt.Y("accuracy:Q",scale=alt.Scale(domain=[0,1])))
        return mo.vstack([mo.md(f"**GPU project:** {sum(checks.values())}/{len(checks)} CPU-reference matches. "
                                "Templated text is not real-world ML validation."),
                          mo.ui.altair_chart(revenue_chart(gpu["by_region"],"region","Revenue by region")),
                          mo.ui.altair_chart(revenue_chart(gpu["by_day"],"day","Daily revenue",True)),
                          mo.ui.altair_chart(timing),mo.ui.altair_chart(accuracy)])

    project_dashboard = project_charts()
    project_dashboard
    return alt, pl


@app.cell
def _(
    CACHE,
    HF,
    HOME,
    VLLM_LOCK_SHA256,
    VLLM_SHA256,
    VLLM_VERSION,
    VLLM_WHEEL,
    installed,
    json,
    metadata,
    norm,
    os,
    pip,
    re,
    require_clean_pip,
    save_json,
    sha256,
    shutil,
    time,
    urllib,
):
    # %% 10 — verify and install exact Atalla vLLM wheel
    def install_vllm():
        before = installed()
        require_clean_pip()
        existing = before.get("vllm")
        if existing is not None and existing != VLLM_VERSION:
            raise RuntimeError(f"Existing vLLM {existing} differs from {VLLM_VERSION}; use a fresh sandbox.")
        lock = CACHE / "requirements-vllm.lock"
        wheel = CACHE / VLLM_WHEEL
        for path, expected in ((lock, VLLM_LOCK_SHA256), (wheel, VLLM_SHA256)):
            if not path.is_file() or sha256(path) != expected:
                part = path.with_suffix(path.suffix+".part")
                try:
                    with urllib.request.urlopen(f"{HF}/{urllib.parse.quote(path.name)}", timeout=120) as response, part.open("wb") as handle:
                        shutil.copyfileobj(response, handle)
                    if sha256(part) != expected:
                        raise RuntimeError(f"Checksum mismatch: {path.name}")
                    os.replace(part,path)
                finally:
                    part.unlink(missing_ok=True)
            if sha256(path) != expected:
                raise RuntimeError(f"Checksum mismatch: {path.name}")
        blocks = re.split(r"\n(?=\S)", lock.read_text())
        keep, conflicts = [], []
        for block in blocks:
            match = re.match(r"([A-Za-z0-9_.-]+)==([^\s\\;]+)",block)
            if not match:
                continue
            have = before.get(norm(match[1]))
            if have is None:
                keep.append(block.rstrip())
            elif have != match[2]:
                conflicts.append(f"{match[1]}: platform {have}; lock {match[2]}")
        if conflicts:
            raise RuntimeError("vLLM lock conflicts with existing packages: "+str(conflicts))
        missing = HOME / "requirements-vllm.missing.lock"
        missing.write_text("\n".join(keep)+"\n")
        started = time.monotonic()
        if keep:
            done = pip("install","--no-deps","--require-hashes","--only-binary",":all:","-r",str(missing))
            if done.returncode:
                raise RuntimeError("Hash-locked dependency install failed.")
        provenance = "installed-from-verified-wheel"
        if existing is None:
            done = pip("install","--no-deps",str(wheel))
            if done.returncode:
                raise RuntimeError("Verified wheel installation failed.")
        else:
            direct = json.loads(metadata.distribution("vllm").read_text("direct_url.json") or "{}")
            actual_hash = direct.get("archive_info",{}).get("hashes",{}).get("sha256")
            if actual_hash != VLLM_SHA256:
                raise RuntimeError("Existing vLLM version matches but installed wheel identity is unverified. Use a fresh sandbox.")
            provenance = "reused-installed-wheel-with-matching-direct-url-hash"
        after = installed()
        changes = sorted(k for k,v in before.items() if after.get(k)!=v)
        if changes or after.get("vllm") != VLLM_VERSION:
            raise RuntimeError(f"Unexpected package changes: {changes}")
        post = require_clean_pip()
        record = {"version":after["vllm"],"wheel_sha256":sha256(wheel),"lock_sha256":sha256(lock),
                  "provenance":provenance,"locked_packages_added":len(keep),"platform_changed":changes,
                  "seconds":round(time.monotonic()-started,1),"pip_check":post}
        save_json("install-vllm.json",record)
        return record

    vllm_install = install_vllm()
    print(json.dumps(vllm_install,indent=2))


@app.cell
def _(
    HOME,
    MODEL,
    REVISION,
    gpu,
    json,
    rapids_env,
    run_worker,
    save_json,
    shell,
    sys,
    workspace,
):
    # %% 11 — Qwen3.5-4B inference, cancellation, JSON, coexistence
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
            if not stamps:
                raise RuntimeError("No streaming deltas received")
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
        cancelled_at = None
        t = time.perf_counter()
        for delta in engine.stream(item):
            seen.append(delta.text)
            if len(seen) == 12:
                engine.cancel(item.request_id); cancelled_at = time.perf_counter()
        out["cancel"] = {"was_cancelled": engine.was_cancelled(item.request_id), "deltas_received": len(seen),
                         "stop_latency_s": round(time.perf_counter() - cancelled_at, 3) if cancelled_at is not None else None}
        out["after_cancel"] = measure("Reply with the single word: ready", 20)
        out["after_cancel"]["exact_ready"] = out["after_cancel"]["text"].strip().lower() == "ready"
        out["cancel"]["requested"] = cancelled_at is not None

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

        worker = subprocess.run(spec["coexist"], capture_output=True, text=True, timeout=600, env=__import__("os").environ.copy())
        lines = [l for l in worker.stdout.splitlines() if l.startswith("RESULT ")]
        out["coexistence"] = {"rapids_exit": worker.returncode, "vram_with_model_mib": vram(),
                              "same_total_cents": bool(lines) and json.loads(lines[-1][7:])["total_cents"] == spec["total_cents"]}
        out["after_coexistence"] = measure("Reply with the single word: ready", 20)
    finally:
        engine.close()
    print("RESULT " + json.dumps(out))
    '''
    coexist_code = """import json, sys
    spec = json.loads(sys.argv[1])
    sys.path[:0] = [spec["overlay"], *spec["extras"]]
    from atalla.engines.rapids_worker import preload_nvidia_libs
    preload_nvidia_libs()
    import cudf
    d = cudf.read_parquet(spec["raw"]).drop_duplicates()
    print("RESULT " + json.dumps({"total_cents": int(d["revenue_cents"].sum())}))
    """
    coexist_spec = {"overlay": rapids_env["overlay"], "extras": rapids_env["extras"], "raw": str(workspace/"raw.parquet")}
    llm_spec = {"model":MODEL, "revision":REVISION, "home":str(HOME), "total_cents":gpu["total_cents"],
                "context":gpu["retrieval"]["results"][0]["hits"][0]["text"],
                "coexist":[sys.executable,"-I","-c",coexist_code,json.dumps(coexist_spec)]}
    llm = run_worker(LLM, llm_spec, "llm", timeout=1800)
    post_gpu = shell("nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits",timeout=30)
    llm["vram_after_exit_mib"] = int(post_gpu.stdout.strip().splitlines()[0]) if post_gpu.returncode==0 else None
    llm["own_notebook_gate"] = {
        "cancel_requested_and_observed": bool(llm["cancel"]["requested"] and llm["cancel"]["was_cancelled"]),
        "fresh_request_exact_ready": llm["after_cancel"]["exact_ready"],
        "structured_schema_and_category": bool(llm["structured"]["valid"] and llm["structured"]["category_correct"]),
        "coexistence": bool(llm["coexistence"]["rapids_exit"]==0 and llm["coexistence"]["same_total_cents"])
    }
    save_json("llm.json",llm)
    print(json.dumps(llm, indent=2))
    print("Note: notebook engine cancellation is not the Studio transport request-ID retry test.")
    return (llm,)


@app.cell
def _(alt, llm, mo, pl):
    # %% 12 — inference dashboard
    def inference_charts():
        vram_rows = [{"stage":"Before","MiB":llm["vram_before_mib"]},
                     {"stage":"Loaded","MiB":llm["vram_loaded_mib"]},
                     {"stage":"After exit","MiB":llm["vram_after_exit_mib"]}]
        ttft_rows = [{"request":"First","seconds":llm["first_request"]["ttft_s"]},
                     {"request":"Warm median","seconds":llm["warm"]["ttft_median_s"]}]
        return mo.vstack([
            mo.md(f"**Qwen model load:** {llm['load_s']} s · warm median {llm['warm']['tokens_per_s_median']} tokens/s"),
            alt.Chart(pl.DataFrame(vram_rows),title="Measured VRAM (MiB)",width=540).mark_bar().encode(x=alt.X("stage:N",sort=None),y="MiB:Q"),
            alt.Chart(pl.DataFrame(ttft_rows),title="Time to first token (s)",width=540).mark_bar().encode(x=alt.X("request:N",sort=None),y="seconds:Q"),
            mo.md("Notebook inference checks: "+str(llm["own_notebook_gate"]))
        ])

    inference_dashboard = inference_charts()
    inference_dashboard


@app.cell
def _(
    HOME,
    RUN_ID,
    SDK_VERSION,
    datetime,
    json,
    mo,
    save_json,
    sha256,
    timezone,
    zipfile,
):
    # %% 13 — export current evidence and Studio-compatible report
    # Export remains useful if you run this after step 05 and skip later steps.
    # Marimo may require you to run the earlier cells if it detects dependencies.
    def export_current_evidence():
        suite_path = HOME/"gpu-analytics-suite.json"
        if suite_path.is_file():
            from atalla.engines import gpu_suite
            suite_data = json.loads(suite_path.read_text())
            gpu_suite.validate_report(suite_data)
            if suite_data["run_id"] != RUN_ID or suite_data["source"] != "IMPORTED_NOTEBOOK_EVIDENCE":
                raise RuntimeError("Report identity/source mismatch")
        else:
            suite_path = None
        names = ["install-sdk.json","inventory.json","rapids.json","rapids-setup-diagnostic.json","cpu-reference.json","gpu-analytics-suite.json",
                 "gpu-project.json","quality.json","pipelines.json","install-vllm.json","llm.json"]
        payload = {"schema":"atalla.notebook26.manual/1","run_id":RUN_ID,
                   "source":"IMPORTED_NOTEBOOK_EVIDENCE","gpu_suite_available":suite_path is not None,"collected_utc":datetime.now(timezone.utc).isoformat(),
                   "sdk_version":SDK_VERSION, "files":{}, "missing":[], "studio_live_validation":"NOT_RUN"}
        for name in names:
            path=HOME/name
            if path.is_file():
                payload["files"][name]={"sha256":sha256(path),"bytes":path.stat().st_size}
            else:
                payload["missing"].append(name)
        evidence = save_json("evidence.json",payload)
        archive = HOME/"atalla-nb26-evidence.zip"
        with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
            z.write(evidence,evidence.name)
            for name in payload["files"]:
                z.write(HOME/name,name)
            # Include the synthetic input and the newest available project exports, no logs or credentials.
            if (HOME/"support_sales.csv").is_file():
                z.write(HOME/"support_sales.csv","support_sales.csv")
            # Pick workspace referenced by the last successful project metadata, not older arbitrary runs.
            if (HOME/"project-files.json").is_file():
                index=json.loads((HOME/"project-files.json").read_text())
                for item in index["files"]:
                    p=HOME/item["relative"]
                    if p.is_file() and p.resolve().is_relative_to(HOME.resolve()) and sha256(p)==item["sha256"]:
                        z.write(p,item["name"])
        return archive,suite_path,payload

    evidence_zip,studio_report,evidence_manifest = export_current_evidence()
    mo.vstack([
        mo.md("### Download measured results\nImport **gpu-analytics-suite.json** in Atalla Studio → GPU analytics → Import a report. "
              "This is the standard component suite, not the custom support-sales dashboard."),
        mo.download(data=studio_report.read_bytes(),filename="gpu-analytics-suite.json",label="Download Studio GPU report") if studio_report else mo.md("No measured GPU suite available yet. Only diagnostic evidence can be downloaded."),
        mo.download(data=evidence_zip.read_bytes(),filename=evidence_zip.name,label="Download evidence and datasets"),
        mo.md(f"Missing evidence: {evidence_manifest['missing'] or 'none'} · Studio live validation: NOT_RUN")
    ])


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
