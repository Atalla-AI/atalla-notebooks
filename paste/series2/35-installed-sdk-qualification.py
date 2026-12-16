# %% [markdown]
# # 35 - installed Atalla SDK qualification (identity, engine gates, optional one real model run)
# Answers one question honestly: **is the SDK that this kernel imports the installed, hash-verified wheel, and what does that exact code do?**
# * Identity (always, read-only): the `atalla-ai` distribution, every `RECORD` hash, the import origin, shadowing by `PYTHONPATH`/unpacked trees, whether
#   `atalla.inference` exists in this build. Classes: `INSTALLED_WHEEL_VERIFIED`, `INSTALLED_RECORD_MISMATCH`, `SHADOWED_OR_UNPACKED`, `EDITABLE`, `NOT_INSTALLED`.
# * Engine gates on CPU: heavy-import boundary, `VllmEngine` refusal, the standalone worker protocol with the MOCKED engine.
# * One real generation through the installed SDK's own `TransformersEngine` in a separate worker process (`transformers-reference`, **not vLLM**), plus a
#   cancelled run, only with all three switches below, a measured SM 12.0 GPU and a model revision pinned by the SDK. Nothing is installed here.
# A claim of `TRANSFORMERS_GPU_VALIDATED` additionally needs `INSTALLED_WHEEL_VERIFIED`; otherwise the result is `EXPERIMENTAL` (source or shadowed tree).

# %%
NOTEBOOK = "35-installed-sdk-qualification"
ENABLE_GPU = False
ALLOW_MODEL_DOWNLOAD = False
ALLOW_INFERENCE = False

# --- shared prelude for notebooks 25-34 (standard library only; inlined into every generated notebook) -------------------------------
import hashlib, io, json, os, platform, re, shutil, subprocess, sys, time, zipfile
from pathlib import Path

STATUSES = ("PLANNED", "ACCEPT", "BLOCKED", "UNKNOWN", "NOT_INSTALLED", "NOT_NEEDED", "CPU_VALIDATED", "GPU_VALIDATED", "EXPERIMENTAL",
            "BLOCKED_PLATFORM", "SKIPPED_RESOURCE", "MODEL_NOT_DOWNLOADED", "INFERENCE_NOT_RUN", "TRANSFORMERS_GPU_VALIDATED", "NOT_RUN", "FAILED")


def flag(value, env):
    """A control is on only when the visible constant is True or the environment variable is exactly '1'. Default off."""
    return bool(value) or os.environ.get(env) == "1"


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def sanitize(text, limit=1500):
    """Remove things that must never reach evidence: home paths, URLs with credentials, long tokens, cache directories."""
    text = str(text)
    text = re.sub(r"(https?://)[^/\s:@]+:[^/\s@]+@", r"\1<redacted>@", text)
    text = re.sub(r"\b(hf_|ghp_|gho_|github_pat_)[A-Za-z0-9_]{8,}", "<redacted-token>", text)
    text = re.sub(r"(/home|/Users|/root)/[^\s'\"]*", "<path>", text)
    return text[:limit]


def sh(args, timeout=120, cwd=None, env=None):
    """Run one argv (never a shell string). Returns (exit, combined output)."""
    try:
        p = subprocess.run(list(args), capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except FileNotFoundError:
        return 127, "not found: " + str(args[0])
    except subprocess.TimeoutExpired:
        return 124, "timeout after %ss" % timeout


class Evidence:
    """Per-notebook evidence. A check is real only if the code ran; skips and blocks carry their reason."""

    def __init__(self, notebook, scope):
        root = Path(os.environ.get("ATALLA_OUTPUT_DIR") or (Path(os.environ.get("TMPDIR", "/tmp")) / "atalla-evidence"))
        self.out = root / notebook
        self.out.mkdir(parents=True, exist_ok=True)
        self.data = {"schema": "atalla.series2-evidence/1", "notebook": notebook, "scope": scope, "started": utc_now(), "checks": [], "skips": [],
                     "blocks": [], "facts": {}, "artifacts": [], "status": "NOT_RUN", "session": "incremental-or-unknown"}

    def check(self, name, ok, **detail):
        self.data["checks"].append({"name": name, "ok": bool(ok), **{k: v for k, v in detail.items()}})
        return bool(ok)

    def skip(self, name, reason):
        self.data["skips"].append({"name": name, "reason": reason})

    def block(self, code, reason, **detail):
        self.data["blocks"].append({"code": code, "reason": sanitize(reason, 600), **detail})

    def fact(self, key, value):
        self.data["facts"][key] = value

    def artifact(self, path, kind):
        p = Path(path)
        self.data["artifacts"].append({"name": p.name, "kind": kind, "bytes": p.stat().st_size, "sha256": sha256_file(p)})

    def finalize(self, success="CPU_VALIDATED"):
        failed = [c["name"] for c in self.data["checks"] if not c["ok"]]
        executed = len(self.data["checks"])
        if failed:
            status = "FAILED"
        elif self.data["blocks"]:
            status = "BLOCKED"
        elif executed == 0:
            status = "NOT_RUN"
        else:
            status = success
        assert status in STATUSES
        self.data.update({"status": status, "failed": failed, "n_checks": executed, "n_passed": executed - len(failed), "finished": utc_now()})
        f = self.out / "evidence.json"
        f.write_text(json.dumps(self.data, indent=1, sort_keys=True, default=str) + "\n")
        self.zip = self.out / "evidence.zip"
        with zipfile.ZipFile(self.zip, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(f, "evidence.json")
        line = "%s: %s (%d/%d checks, %d skipped, %d blocked)" % (self.data["notebook"], status, executed - len(failed), executed,
                                                                   len(self.data["skips"]), len(self.data["blocks"]))
        for c in self.data["checks"]:
            if not c["ok"]:
                print("FAILED CHECK", c["name"], {k: v for k, v in c.items() if k not in ("name", "ok")})
        print("EVIDENCE", line, "| evidence.json sha256", sha256_file(f)[:16])
        return status


def gpu_facts():
    code, out = sh(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,compute_cap,driver_version", "--format=csv,noheader,nounits"], 20)
    if code != 0:
        return None
    n, t, f, cc, d = [x.strip() for x in out.strip().splitlines()[0].split(",")]
    return {"name": n, "mem_total_mib": int(t), "mem_free_mib": int(f), "cc": cc, "driver": d}


def dist_versions():
    import importlib.metadata as md
    return {re.sub(r"[-_.]+", "-", d.metadata["Name"]).lower(): d.version for d in md.distributions() if d.metadata["Name"]}


def pip_dry_run(requirements, constraints, timeout=600, extra_index=None):
    """`pip install --dry-run --report` with every installed package pinned as a constraint. Installs nothing. Returns (exit, report|None, text)."""
    import tempfile
    d = Path(tempfile.mkdtemp(prefix="atalla-plan-"))
    (d / "c.txt").write_text("\n".join("%s==%s" % kv for kv in sorted(constraints.items())) + "\n")
    cmd = [sys.executable, "-m", "pip", "install", "--dry-run", "--report", str(d / "r.json"), "--only-binary=:all:", "--no-input",
           "--disable-pip-version-check", "-c", str(d / "c.txt")]
    if extra_index:
        cmd += ["--extra-index-url", extra_index]
    code, text = sh(cmd + list(requirements), timeout)
    rep = json.loads((d / "r.json").read_text()) if (d / "r.json").exists() else None
    shutil.rmtree(d, ignore_errors=True)
    return code, rep, text


def conflict_block(text):
    m = re.search(r"The conflict is caused by:\n(.*?)\n\n(?:Additionally|To fix)", text, re.S)
    return [l.strip() for l in m.group(1).splitlines()] if m else []


def constrained_name(lines):
    for l in lines:
        m = re.search(r"The user requested \(constraint\) ([A-Za-z0-9_.\-]+)==", l)
        if m:
            return re.sub(r"[-_.]+", "-", m.group(1)).lower()
    return None
# --- end of shared prelude --------------------------------------------------------------------------------------------------------

WORKER_SOURCE = '"""Standalone Atalla inference worker (Python 3.13). Does nothing at import; runs only through ``main()``.\n\n    python3.13 inference_worker.py --request request.json --out events.jsonl\n\nThe request is JSON: backend ("mock" | "transformers-reference" | "vllm"), model_id, revision, prompt, max_tokens, cancel_after (int or null), dtype.\nEvents are JSON lines: loaded, delta, done, closed, or error. Only the installed ``atalla`` package is used; nothing is installed or downloaded here\nexcept by the engine\'s own pinned, allowlisted model load. No credential is read or sent. A worker process exits after one request, so GPU memory is\nreleased by the operating system and the parent can measure it.\n"""\nimport argparse\nimport hashlib\nimport json\nimport sys\nimport time\n\n\ndef emit(handle, **event):\n    handle.write(json.dumps(event, sort_keys=True, default=str) + "\\n")\n    handle.flush()\n\n\ndef cuda_allocated_mib():\n    torch = sys.modules.get("torch")\n    if torch is None or not torch.cuda.is_available():\n        return None\n    return round(torch.cuda.memory_allocated() / 2 ** 20, 1)\n\n\ndef weight_hashes(model_id, revision):\n    """SHA-256 of the cached safetensors files of this exact revision (never downloads)."""\n    try:\n        from pathlib import Path\n\n        from huggingface_hub import snapshot_download\n\n        root = Path(snapshot_download(model_id, revision=revision, local_files_only=True, token=False,\n                                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"]))   # the SDK downloads exactly these\n        out = {}\n        for path in sorted(root.glob("*.safetensors")):\n            digest = hashlib.sha256()\n            with path.open("rb") as handle:\n                for block in iter(lambda: handle.read(1 << 22), b""):\n                    digest.update(block)\n            out[path.name] = digest.hexdigest()\n        return out\n    except Exception as error:  # evidence of the failure, not a crash of the worker\n        return {"unavailable": type(error).__name__}\n\n\ndef run(request, out):\n    import atalla\n    from atalla.inference import InferenceConfig, create_engine\n    from atalla.inference.protocol import ChatRequest\n\n    backend = request.get("backend", "mock")\n    started = time.monotonic()\n    if backend == "mock":\n        engine = create_engine(mock=True)\n    else:\n        config = InferenceConfig(model_id=request["model_id"], revision=request["revision"], dtype=request.get("dtype", "bfloat16"),\n                                 max_model_len=request.get("max_model_len", 1024))\n        engine = create_engine(config, backend=backend)\n        engine.load()\n    emit(out, event="loaded", backend=backend, atalla_file=getattr(atalla, "__file__", None), seconds=round(time.monotonic() - started, 2),\n         cuda_allocated_mib=cuda_allocated_mib(), health=engine.health().model_dump(),\n         weights=None if backend == "mock" else weight_hashes(request["model_id"], request["revision"]))\n    chat = ChatRequest(request_id=request.get("request_id", "acceptance-0001"), workspace_id="acceptance", model_id=request.get("model_id", "mock"),\n                       messages=[{"role": "user", "content": request["prompt"]}], max_tokens=int(request.get("max_tokens", 32)), temperature=0.0)\n    cancel_after, parts, provenance = request.get("cancel_after"), [], set()\n    for delta in engine.stream(chat):\n        parts.append(delta.text)\n        provenance.add(delta.provenance)\n        emit(out, event="delta", index=delta.index, chars=len(delta.text))\n        if cancel_after is not None and len(parts) == cancel_after:\n            engine.cancel(chat.request_id)\n    cancelled = bool(getattr(engine, "was_cancelled", lambda _r: False)(chat.request_id))\n    emit(out, event="done", text="".join(parts), n_deltas=len(parts), provenance=sorted(provenance), finish_reason="cancelled" if cancelled else "stop_or_length",\n         cuda_allocated_mib=cuda_allocated_mib())\n    engine.close()\n    emit(out, event="closed", cuda_allocated_mib=cuda_allocated_mib())\n\n\ndef main(argv=None):\n    parser = argparse.ArgumentParser(description="Atalla inference worker")\n    parser.add_argument("--request", required=True)\n    parser.add_argument("--out", required=True)\n    args = parser.parse_args(argv)\n    with open(args.request, encoding="utf-8") as handle:\n        request = json.load(handle)\n    with open(args.out, "w", encoding="utf-8") as out:\n        try:\n            run(request, out)\n        except BaseException as error:  # reported as an event; the exit code carries the failure\n            emit(out, event="error", type=type(error).__name__, message=str(error)[:300])\n            return 1\n    return 0\n\n\nif __name__ == "__main__":\n    sys.exit(main())\n'

# %%
import base64, csv, importlib.metadata as importlib_metadata, importlib.util, tempfile


def record_check(distribution):
    """Verify every hashed RECORD entry of an installed distribution. Returns (ok, problems, n_checked)."""
    problems, checked = [], 0
    for entry in distribution.files or []:
        if str(entry).endswith((".pyc", "/RECORD")) or "__pycache__" in str(entry):
            continue
        if entry.hash is None:
            continue
        located = Path(distribution.locate_file(entry))
        if not located.is_file():
            problems.append("missing: %s" % entry)
            continue
        digest = base64.urlsafe_b64encode(hashlib.sha256(located.read_bytes()).digest()).rstrip(b"=").decode()
        checked += 1
        if entry.hash.mode != "sha256" or entry.hash.value != digest:
            problems.append("hash mismatch: %s" % entry)
    return (not problems and checked > 0), problems, checked


def classify_identity(distribution, origin):
    """Decide what kind of `atalla` this kernel imports. `distribution` may be None."""
    if distribution is None:
        return "SHADOWED_OR_UNPACKED" if origin else "NOT_INSTALLED", {}
    ok, problems, checked = record_check(distribution)
    detail = {"version": distribution.version, "record_entries_checked": checked, "problems": problems[:5]}
    direct = distribution.read_text("direct_url.json") or ""
    if '"editable": true' in direct.replace('"editable":true', '"editable": true'):
        return "EDITABLE", detail
    if not ok:
        return "INSTALLED_RECORD_MISMATCH", detail
    owned = {Path(distribution.locate_file(f)).resolve() for f in distribution.files or [] if str(f).endswith("__init__.py")}
    if origin is None or Path(origin).resolve() not in owned:
        return "SHADOWED_OR_UNPACKED", {**detail, "origin_not_owned_by_distribution": True}
    return "INSTALLED_WHEEL_VERIFIED", detail


ev = Evidence(NOTEBOOK, "Installed SDK identity, engine gates and optional reference inference")
try:
    dist = importlib_metadata.distribution("atalla-ai")
except importlib_metadata.PackageNotFoundError:
    dist = None
spec = importlib.util.find_spec("atalla")
identity, detail = classify_identity(dist, spec.origin if spec else None)
has_inference = bool(spec) and importlib.util.find_spec("atalla.inference") is not None
ev.fact("sdk_identity", identity)
ev.fact("sdk_identity_detail", detail)
ev.fact("sdk_has_inference", has_inference)
ev.fact("backend", "transformers-reference (this is not vLLM; vLLM was not built or run here)")
ev.fact("session_note", "one kernel session; two stages in it are not two pristine installs")
print("SDK identity:", identity, detail)

# %%
# The classifier itself is tested on synthetic distributions so a wrong class cannot pass silently.
tmp = Path(tempfile.mkdtemp(prefix="atalla-ident-"))
(tmp / "fakepkg").mkdir()
(tmp / "fakepkg" / "__init__.py").write_text("x = 1\n")
info = tmp / "fakepkg-1.0.dist-info"
info.mkdir()
(info / "METADATA").write_text("Metadata-Version: 2.1\nName: fakepkg\nVersion: 1.0\n")
good = base64.urlsafe_b64encode(hashlib.sha256(b"x = 1\n").digest()).rstrip(b"=").decode()
(info / "RECORD").write_text("fakepkg/__init__.py,sha256=%s,6\nfakepkg-1.0.dist-info/RECORD,,\n" % good)
fake_dist = importlib_metadata.PathDistribution(info)
ev.check("a consistent installed distribution is verified", classify_identity(fake_dist, str(tmp / "fakepkg" / "__init__.py"))[0] == "INSTALLED_WHEEL_VERIFIED")
ev.check("an import from outside the distribution is SHADOWED_OR_UNPACKED", classify_identity(fake_dist, str(tmp / "elsewhere.py"))[0] == "SHADOWED_OR_UNPACKED")
(tmp / "fakepkg" / "__init__.py").write_text("x = 2\n")
ev.check("a modified installed file is INSTALLED_RECORD_MISMATCH", classify_identity(fake_dist, str(tmp / "fakepkg" / "__init__.py"))[0] == "INSTALLED_RECORD_MISMATCH")
ev.check("no distribution and no module is NOT_INSTALLED", classify_identity(None, None)[0] == "NOT_INSTALLED")
ev.check("no distribution but an importable tree is SHADOWED_OR_UNPACKED", classify_identity(None, "/somewhere/atalla/__init__.py")[0] == "SHADOWED_OR_UNPACKED")
shutil.rmtree(tmp, ignore_errors=True)

# %%
workdir = Path(tempfile.mkdtemp(prefix="atalla-worker-"))
worker_path = workdir / "inference_worker.py"
worker_path.write_text(WORKER_SOURCE)
ev.fact("worker_sha256", sha256_bytes(WORKER_SOURCE.encode()))


def run_worker(request, timeout=900):
    """One worker process per request. Returns (exit code, [events]). The worker is a separate interpreter; nothing runs at import."""
    request_path, events_path = workdir / "request.json", workdir / "events.jsonl"
    request_path.write_text(json.dumps(request))
    code, text = sh([sys.executable, str(worker_path), "--request", str(request_path), "--out", str(events_path)], timeout)
    lines = events_path.read_text().splitlines() if events_path.exists() else []
    return code, [json.loads(line) for line in lines], sanitize(text, 400)


if not has_inference:
    ev.block("INFERENCE_SDK_NOT_PRESENT", "the SDK imported here has no atalla.inference (a released alpha predates it); a candidate build containing it must be installed first")
    ev.skip("engine gate and worker checks", "atalla.inference is absent in this SDK build")
else:
    boundary = "import sys, atalla.inference; print([m for m in ('torch','vllm','cupy','transformers','huggingface_hub') if m in sys.modules])"
    code, text = sh([sys.executable, "-c", boundary], 120)
    ev.check("importing atalla.inference loads no heavy runtime", code == 0 and text.strip() == "[]", output=sanitize(text, 200))

    from atalla.exceptions import EngineUnavailableError
    from atalla.inference import InferenceConfig, VllmEngine
    # wrong facts are passed in: with none, newer SDK builds measure the device themselves and correctly load on an SM 12.0 GPU
    gated = VllmEngine(InferenceConfig(model_id="Qwen/Qwen2.5-0.5B-Instruct", revision="7ae557604adf67be50417f59c2c2f167def9a775"), sm=(9, 0), torch_cuda="13.0")
    try:
        gated.load()
        refused = False
    except EngineUnavailableError as error:
        refused = "refused" in str(error)
    ev.check("VllmEngine refuses to load on a GPU that is not SM 12.0", refused and gated.health().state == "OFFLINE")

    code, events, text = run_worker({"backend": "mock", "prompt": "hello", "max_tokens": 4})
    done = next((e for e in events if e["event"] == "done"), {})
    ev.check("worker protocol with the MOCKED engine", code == 0 and done.get("provenance") == ["MOCKED"] and done.get("n_deltas") == 4, events=len(events), error=text)
    code, events, text = run_worker({"backend": "mock", "prompt": "hello", "max_tokens": 5, "cancel_after": 2})
    done = next((e for e in events if e["event"] == "done"), {})
    ev.check("worker cancel stops generation (MOCKED engine)", code == 0 and done.get("finish_reason") == "cancelled" and done.get("n_deltas", 99) < 5)
    code, events, text = run_worker({"backend": "transformers-reference", "model_id": "evil/model", "revision": "0" * 40, "prompt": "x"}, 120)
    ev.check("worker refuses a model outside the allowlist", code != 0 and any(e["event"] == "error" for e in events), events=[e.get("type") for e in events])

# %%
gpu_wanted = flag(ENABLE_GPU, "ATALLA_ENABLE_GPU") and flag(ALLOW_MODEL_DOWNLOAD, "ATALLA_ALLOW_MODEL_DOWNLOAD") and flag(ALLOW_INFERENCE, "ATALLA_ALLOW_INFERENCE")
real_run = False
if not gpu_wanted:
    ev.skip("real model generation", "ENABLE_GPU, ALLOW_MODEL_DOWNLOAD and ALLOW_INFERENCE must all be on")
    ev.fact("inference_status", "INFERENCE_NOT_RUN")
elif not has_inference:
    ev.skip("real model generation", "atalla.inference is absent in this SDK build")
    ev.fact("inference_status", "INFERENCE_NOT_RUN")
else:
    gpu = gpu_facts()
    ev.fact("gpu", gpu)
    if gpu is None or gpu["cc"] != "12.0":
        ev.block("GPU_NOT_SM120", "no measured SM 12.0 device", gpu=gpu)
        ev.fact("inference_status", "INFERENCE_NOT_RUN")
    else:
        from atalla.inference import models
        model = "Qwen/Qwen2.5-0.5B-Instruct"
        revision = models.pinned_revision(model)
        base_request = {"backend": "transformers-reference", "model_id": model, "revision": revision, "dtype": "bfloat16", "max_model_len": 1024,
                        "prompt": "In one sentence, what is a deduplicated dataset?", "max_tokens": 32}
        free_before = gpu["mem_free_mib"]
        code, events, text = run_worker(base_request, 1500)
        loaded = next((e for e in events if e["event"] == "loaded"), {})
        done = next((e for e in events if e["event"] == "done"), {})
        closed = next((e for e in events if e["event"] == "closed"), {})
        ev.check("generation completed through the installed SDK TransformersEngine", code == 0 and bool(done.get("text", "").strip()) and done.get("n_deltas", 0) > 0, error=text)
        ev.check("weights were resident on the GPU after load", (loaded.get("cuda_allocated_mib") or 0) > 100, cuda_allocated_mib=loaded.get("cuda_allocated_mib"))
        ev.check("the reply is labelled UNVERIFIED and never GPU_VALIDATED or vLLM", done.get("provenance") == ["UNVERIFIED"] and "vllm" not in json.dumps(loaded.get("health", {})).replace("not vLLM", "").lower())
        ev.check("model files are safetensors with recorded hashes", bool(loaded.get("weights")) and "unavailable" not in loaded["weights"], weights=loaded.get("weights"))
        ev.check("allocated CUDA memory is released at close", (closed.get("cuda_allocated_mib") or 0) < 64, after=closed.get("cuda_allocated_mib"))
        code2, events2, text2 = run_worker({**base_request, "request_id": "acceptance-0002", "max_tokens": 64, "cancel_after": 3}, 1500)
        done2 = next((e for e in events2 if e["event"] == "done"), {})
        ev.check("a cancelled generation stops early", code2 == 0 and done2.get("finish_reason") == "cancelled" and done2.get("n_deltas", 99) < 64, n_deltas=done2.get("n_deltas"))
        after = gpu_facts()
        ev.check("GPU memory returns near its starting level after the worker processes exit", after is not None and after["mem_free_mib"] >= free_before - 256, before=free_before, after=after and after["mem_free_mib"])
        ev.fact("model", {"id": model, "revision": revision, "license": "apache-2.0", "trust_remote_code": False})
        ev.fact("sample", {"prompt": base_request["prompt"], "reply": done.get("text", "")[:300], "n_deltas": done.get("n_deltas"), "max_tokens": 32})
        real_run = code == 0
        ev.fact("inference_status", "TRANSFORMERS_REFERENCE_RUN" if real_run else "INFERENCE_NOT_RUN")

# %%
shutil.rmtree(workdir, ignore_errors=True)
success = "TRANSFORMERS_GPU_VALIDATED" if (real_run and identity == "INSTALLED_WHEEL_VERIFIED") else ("EXPERIMENTAL" if real_run else "CPU_VALIDATED")
status = ev.finalize(success)
print(json.dumps({"status": status, "sdk_identity": identity, "inference_status": ev.data["facts"].get("inference_status", "INFERENCE_NOT_RUN")}))
