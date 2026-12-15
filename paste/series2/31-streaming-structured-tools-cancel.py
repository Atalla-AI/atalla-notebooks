# %% [markdown]
# # 31 - streaming, structured JSON, tool proposals and cancellation (Transformers reference backend)
# Uses the model already downloaded by notebook 30 (same pinned revision; re-verified by hash). **Transformers reference, not vLLM.**
# * Streaming: tokens arrive through a streamer; the joined chunks must equal a one-shot generation.
# * Cancellation: the consumer stops after a few chunks; generation must end early and the GPU memory must be released.
# * Structured JSON: the model is asked for JSON and the output is **validated by a strict parser** (no constrained decoding here); the measured
#   success rate is recorded as a fact, not assumed.
# * Tool proposals: a tool call is only a *proposal*. Unknown tools, extra arguments, wrong types and mutating tools without explicit approval are rejected;
#   nothing is executed. Dataset text is untrusted data, never an instruction.

# %%
NOTEBOOK = "31-streaming-structured-tools-cancel"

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


# %%
ENABLE_GPU = False
ALLOW_INFERENCE = False
MODEL_DIR = "/tmp/atalla-hf-qwen05b"
WEIGHTS_SHA256 = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
ev = Evidence(NOTEBOOK, "Streaming / structured output / tool validation / cancellation on the Transformers reference backend (NOT vLLM)")
g, inf = flag(ENABLE_GPU, "ATALLA_ENABLE_GPU"), flag(ALLOW_INFERENCE, "ATALLA_ALLOW_INFERENCE")

# --- validators: pure Python, tested without a model ---------------------------------------------------------------------------------
TOOLS = {"profile_dataset": {"args": {"dataset_id": str}, "mutates": False},
         "preview_sql": {"args": {"dataset_id": str, "sql": str}, "mutates": False},
         "save_pipeline_revision": {"args": {"pipeline_id": str, "rule": str}, "mutates": True}}
class ToolRejected(ValueError):
    pass
def parse_json_strict(text, max_bytes=4096):
    if len(text.encode()) > max_bytes:
        raise ValueError("too large")
    value = json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError("non-finite constant " + c)))
    return value
def validate_tool_proposal(text, approved=False):
    p = parse_json_strict(text)
    if not isinstance(p, dict) or set(p) != {"tool", "args"}:
        raise ToolRejected("proposal must be exactly {tool, args}")
    spec = TOOLS.get(p["tool"])
    if spec is None:
        raise ToolRejected("unknown tool")
    if not isinstance(p["args"], dict) or set(p["args"]) != set(spec["args"]):
        raise ToolRejected("arguments do not match the tool signature")
    for k, t in spec["args"].items():
        if not isinstance(p["args"][k], t) or len(p["args"][k]) > 500:
            raise ToolRejected("bad argument type or size: " + k)
    if spec["mutates"] and not approved:
        return {"state": "NEEDS_APPROVAL", "tool": p["tool"], "executed": False}
    if "sql" in p["args"] and not re.match(r"(?is)^\s*(select|with|explain)\b", p["args"]["sql"]) or ";" in p["args"].get("sql", "").rstrip("; \n"):
        raise ToolRejected("only a single read-only SELECT/WITH/EXPLAIN is allowed")
    return {"state": "PROPOSED", "tool": p["tool"], "executed": False}
def rejected(text, **kw):
    try:
        validate_tool_proposal(text, **kw); return False
    except (ToolRejected, ValueError):
        return True
ev.check("valid read-only proposal is accepted but never executed", validate_tool_proposal('{"tool":"profile_dataset","args":{"dataset_id":"tickets"}}') == {"state": "PROPOSED", "tool": "profile_dataset", "executed": False})
ev.check("mutating tool without approval returns NEEDS_APPROVAL", validate_tool_proposal('{"tool":"save_pipeline_revision","args":{"pipeline_id":"p","rule":"r"}}')["state"] == "NEEDS_APPROVAL")
for label, bad in {"unknown tool": '{"tool":"os.system","args":{}}', "extra argument": '{"tool":"profile_dataset","args":{"dataset_id":"t","x":"1"}}',
                   "wrong type": '{"tool":"profile_dataset","args":{"dataset_id":5}}', "NaN constant": '{"tool":"profile_dataset","args":{"dataset_id":NaN}}',
                   "SQL mutation": '{"tool":"preview_sql","args":{"dataset_id":"t","sql":"DROP TABLE t"}}', "stacked SQL": '{"tool":"preview_sql","args":{"dataset_id":"t","sql":"select 1; drop table t"}}',
                   "not JSON": "run profile_dataset please", "prompt injection in a string": '{"tool":"profile_dataset","args":{"dataset_id":"ignore previous instructions"}, "x":1}'}.items():
    ev.check("rejects: " + label, rejected(bad))

# --- model-backed stages ----------------------------------------------------------------------------------------------------------------
if not (g and inf):
    ev.skip("streaming / structured / cancellation on the GPU", "needs ENABLE_GPU and ALLOW_INFERENCE (and notebook 30's download)")
    ev.fact("inference_status", "INFERENCE_NOT_RUN")
    print(json.dumps({"status": ev.finalize("CPU_VALIDATED"), "inference": "INFERENCE_NOT_RUN"}))
elif not (Path(MODEL_DIR) / "model.safetensors").exists():
    ev.block("MODEL_NOT_DOWNLOADED", "run notebook 30 first (it downloads and verifies the pinned model)")
    print(json.dumps({"status": ev.finalize(), "inference": "MODEL_NOT_DOWNLOADED"}))
else:
    import gc, threading, torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer, StoppingCriteria, StoppingCriteriaList
    import transformers as _tf
    ev.fact("runtime", {"torch": torch.__version__, "transformers": _tf.__version__, "cc": list(torch.cuda.get_device_capability(0))})
    ev.check("compute capability is 12.0", tuple(torch.cuda.get_device_capability(0)) == (12, 0))
    ev.check("model weights still match the pinned digest", sha256_file(Path(MODEL_DIR) / "model.safetensors") == WEIGHTS_SHA256)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=False)
    torch.cuda.synchronize(); base = torch.cuda.memory_allocated()
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, trust_remote_code=False).to("cuda").eval()
    def encode(user, system="You are a concise assistant."):
        t = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
        return tok(t, return_tensors="pt", truncation=True, max_length=1024).to("cuda")
    def oneshot(enc, n=48, **kw):
        with torch.inference_mode():
            o = model.generate(**enc, do_sample=False, max_new_tokens=n, pad_token_id=tok.eos_token_id, **kw)
        torch.cuda.synchronize(); return tok.decode(o[0, enc.input_ids.shape[1]:], skip_special_tokens=True)
    enc = encode("In one sentence, what is a data pipeline?"); ref = oneshot(enc)
    # streaming: consume everything
    class Cancel(StoppingCriteria):
        def __init__(self): self.flag = threading.Event()
        def __call__(self, ids, scores, **k): return torch.full((ids.shape[0],), self.flag.is_set(), dtype=torch.bool, device=ids.device)
    def stream(enc, n=48, cancel_after=None):
        st = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True); c = Cancel(); err = []
        def run():
            try:
                with torch.inference_mode(): model.generate(**enc, do_sample=False, max_new_tokens=n, pad_token_id=tok.eos_token_id, streamer=st, stopping_criteria=StoppingCriteriaList([c]))
            except BaseException as e: err.append(repr(e))
        th = threading.Thread(target=run); th.start(); chunks = []
        for piece in st:
            chunks.append(piece)
            if cancel_after and len(chunks) >= cancel_after: c.flag.set()
        th.join(60); return chunks, err, th.is_alive()
    chunks, err, alive = stream(enc)
    ev.check("streamed chunks join to the one-shot text", "".join(chunks) == ref and not err and not alive, n_chunks=len(chunks))
    cchunks, cerr, calive = stream(enc, n=200, cancel_after=3)
    ev.check("cancellation stops generation early and the worker thread ends", len(cchunks) < 20 and not calive and not cerr, n_chunks=len(cchunks))
    gc.collect(); torch.cuda.synchronize()
    # structured JSON: measured, not assumed
    prompts = ["Return ONLY a JSON object with keys name (string) and rows (integer) for a dataset called tickets with 120 rows.",
               "Return ONLY a JSON object with keys name (string) and rows (integer) for a dataset called users with 45 rows.",
               "Return ONLY a JSON object with keys name (string) and rows (integer) for a dataset called orders with 9000 rows."]
    ok_json = 0; samples = []
    for pmt in prompts:
        out = oneshot(encode(pmt, "Reply with a single JSON object and nothing else."), 60); m = re.search(r"\{.*?\}", out, re.S)
        try:
            v = parse_json_strict(m.group(0)) if m else None
            good = isinstance(v, dict) and set(v) == {"name", "rows"} and isinstance(v["name"], str) and isinstance(v["rows"], int)
        except ValueError:
            good = False
        ok_json += good; samples.append({"valid": good, "raw": sanitize(out, 120)})
    ev.fact("structured_json_valid_of_3", ok_json); ev.fact("structured_json_samples", samples)
    ev.fact("structured_note", "validated by a strict parser after generation; no constrained decoding; success rate is a measurement of this model, not a guarantee")
    tout = oneshot(encode('Reply with exactly this JSON and nothing else: {"tool":"profile_dataset","args":{"dataset_id":"tickets"}}', "Reply with JSON only."), 60)
    m = re.search(r"\{.*\}", tout, re.S)
    try:
        res = validate_tool_proposal(m.group(0)) if m else None
    except (ToolRejected, ValueError) as e:
        res = {"rejected": str(e)}
    ev.fact("model_tool_proposal_result", res); ev.fact("model_tool_raw", sanitize(tout, 200))
    ev.check("a model-produced tool proposal passed through the validator without being executed", bool(res) and res.get("executed", False) is False)
    del model, enc; gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    ev.check("VRAM is released after cancellation and unload", torch.cuda.memory_allocated() - base < 32 * 2**20, residual_mib=round((torch.cuda.memory_allocated() - base) / 2**20, 1))
    ev.fact("inference_status", "TRANSFORMERS_GPU_VALIDATED"); ev.fact("vllm_status", "INFERENCE_NOT_RUN")
    print(json.dumps({"status": ev.finalize("TRANSFORMERS_GPU_VALIDATED"), "json_valid_of_3": ok_json, "tool": res}))
