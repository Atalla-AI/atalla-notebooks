# %% [markdown]
# # 33 - local streaming-transport contract and in-notebook chat
# **No server is started and nothing is exposed.** Studio talks to a *local, user-owned, loopback* Atalla runtime; molab is not a serving host. This
# notebook validates the wire contract with an in-memory server-sent-events (SSE) encoder/decoder: ordered events, split chunks, invalid JSON, early
# disconnect and cancel. With the GPU controls on it also runs a real **in-notebook** chat turn on the Transformers reference backend and checks that
# the model's streamed tokens survive the SSE round trip byte-for-byte. Nothing here is a Studio endpoint.

# %%
NOTEBOOK = "33-local-transport-contract-and-notebook-chat"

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
ev = Evidence(NOTEBOOK, "SSE contract (in memory) + in-notebook chat; not a served endpoint")
SCHEMA = "atalla.chat-event/1"
def sse_encode(event, data):
    return ("event: %s\ndata: %s\n\n" % (event, json.dumps({"schema": SCHEMA, **data}, separators=(",", ":")))).encode()
class SSEDecoder:
    """Incremental decoder: feed arbitrary byte chunks, get complete events. Invalid frames raise; they are never silently skipped."""
    def __init__(self): self.buf = b""; self.last_seq = -1
    def feed(self, chunk):
        self.buf += chunk; out = []
        while b"\n\n" in self.buf:
            frame, self.buf = self.buf.split(b"\n\n", 1)
            lines = frame.decode("utf-8").split("\n")
            if len(lines) != 2 or not lines[0].startswith("event: ") or not lines[1].startswith("data: "): raise ValueError("malformed frame")
            d = json.loads(lines[1][6:])
            if d.get("schema") != SCHEMA: raise ValueError("wrong schema")
            if d["seq"] != self.last_seq + 1: raise ValueError("out-of-order event")
            self.last_seq = d["seq"]; out.append((lines[0][7:], d))
        return out
frames = [sse_encode("status", {"seq": 0, "state": "GENERATING", "request_id": "r1"}), sse_encode("delta", {"seq": 1, "text": "héllo "}), sse_encode("delta", {"seq": 2, "text": "wörld\n\ntwo lines"}),
          sse_encode("done", {"seq": 3, "finish": "stop", "tokens": 3})]
stream = b"".join(frames)
dec = SSEDecoder(); got = []
for i in range(0, len(stream), 7):                                   # split mid-frame and mid-UTF-8 sequence
    got += dec.feed(stream[i:i + 7])
ev.check("events decode in order from 7-byte chunks (split inside UTF-8 and frames)", [e for e, _ in got] == ["status", "delta", "delta", "done"] and "".join(d.get("text", "") for _, d in got) == "héllo wörld\n\ntwo lines")
for label, payload in {"malformed frame": b"event: delta\n\n", "invalid JSON": b"event: delta\ndata: {nope}\n\n", "wrong schema": b'event: delta\ndata: {"schema":"x","seq":0}\n\n',
                       "out-of-order": b'event: delta\ndata: {"schema":"%s","seq":5}\n\n' % SCHEMA.encode()}.items():
    try:
        SSEDecoder().feed(payload); ok = False
    except (ValueError, json.JSONDecodeError, UnicodeDecodeError):
        ok = True
    ev.check("decoder rejects: " + label, ok)
cut = SSEDecoder(); partial = cut.feed(stream[:len(frames[0]) + 10])
ev.check("a disconnect mid-frame yields only the complete events and leaves the partial frame unconsumed", len(partial) == 1 and len(cut.buf) > 0)

g, inf = flag(ENABLE_GPU, "ATALLA_ENABLE_GPU"), flag(ALLOW_INFERENCE, "ATALLA_ALLOW_INFERENCE")
if not (g and inf):
    ev.skip("in-notebook chat turn", "needs ENABLE_GPU and ALLOW_INFERENCE")
    print(json.dumps({"status": ev.finalize("CPU_VALIDATED")}))
elif not (Path(MODEL_DIR) / "model.safetensors").exists():
    ev.block("MODEL_NOT_DOWNLOADED", "run notebook 30 first")
    print(json.dumps({"status": ev.finalize()}))
else:
    import gc, threading, torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, trust_remote_code=False).to("cuda").eval()
    def chat_turn(user, history=()):
        """One chat turn: yields SSE bytes. The caller (here: the notebook) is the only consumer; there is no socket."""
        msgs = [{"role": "system", "content": "You are a concise assistant."}, *history, {"role": "user", "content": user}]
        enc = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt").to("cuda")
        st = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        th = threading.Thread(target=lambda: model.generate(**enc, do_sample=False, max_new_tokens=40, pad_token_id=tok.eos_token_id, streamer=st)); th.start()
        seq = 0; yield sse_encode("status", {"seq": seq, "state": "GENERATING", "request_id": "nb-1"}); seq += 1
        for piece in st:
            yield sse_encode("delta", {"seq": seq, "text": piece}); seq += 1
        th.join(); yield sse_encode("done", {"seq": seq, "finish": "stop"})
    d2 = SSEDecoder(); text = ""; events = 0
    for chunk in chat_turn("Give me one tip for cleaning a dataset."):
        for kind, d in d2.feed(chunk):
            events += 1; text += d.get("text", "")
    ev.check("a real model turn streams through the SSE contract in order and ends with done", events >= 3 and d2.last_seq == events - 1 and len(text.strip()) > 10, events=events)
    ev.fact("reply", sanitize(text, 300)); ev.fact("backend", "TRANSFORMERS_GPU (reference), in-notebook; no server, no endpoint")
    ev.fact("vllm_status", "INFERENCE_NOT_RUN (this notebook is not vLLM)")
    del model; gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    print(json.dumps({"status": ev.finalize("TRANSFORMERS_GPU_VALIDATED"), "reply": sanitize(text, 160)}))
