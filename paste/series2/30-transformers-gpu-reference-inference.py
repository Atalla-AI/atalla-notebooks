# %% [markdown]
# # 30 - Transformers GPU reference inference (pinned small model)
# **This is the TRANSFORMERS reference backend. It is not vLLM and does not satisfy the vLLM or native-wheel gates.** It uses only packages already installed
# (torch, transformers, safetensors, huggingface_hub): nothing is installed. It downloads one public model at an immutable revision into a bounded
# scratch directory (no token is sent, `trust_remote_code=False`), verifies the weight file's SHA-256 against the hub's LFS digest, loads it onto the GPU
# in bf16, and generates a short answer with greedy decoding. Controls: `ENABLE_GPU`, `ALLOW_MODEL_DOWNLOAD`, `ALLOW_INFERENCE` (all off by default).

# %%
NOTEBOOK = "30-transformers-gpu-reference-inference"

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
ALLOW_MODEL_DOWNLOAD = False
ALLOW_INFERENCE = False
REPO, REV = "Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"
WEIGHTS_SHA256 = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"   # hub LFS digest of model.safetensors at REV (Apache-2.0, ungated)
MODEL_DIR = "/tmp/atalla-hf-qwen05b"; MAX_NEW_TOKENS = 48; MAX_CONTEXT = 1024
ev = Evidence(NOTEBOOK, "Transformers GPU reference backend (NOT vLLM); small model, bounded")
g, dl, inf = flag(ENABLE_GPU, "ATALLA_ENABLE_GPU"), flag(ALLOW_MODEL_DOWNLOAD, "ATALLA_ALLOW_MODEL_DOWNLOAD"), flag(ALLOW_INFERENCE, "ATALLA_ALLOW_INFERENCE")
ev.fact("model", {"repo": REPO, "revision": REV, "license": "apache-2.0", "trust_remote_code": False})
ev.fact("backend", "TRANSFORMERS_GPU (reference; not vllm)")
if not (g and dl and inf):
    ev.skip("model download and inference", "needs ENABLE_GPU, ALLOW_MODEL_DOWNLOAD and ALLOW_INFERENCE")
    ev.fact("inference_status", "INFERENCE_NOT_RUN")
    print(json.dumps({"status": ev.finalize("NOT_RUN"), "inference": "INFERENCE_NOT_RUN"}))
else:
    import gc, threading
    os.environ.pop("HF_TOKEN", None); os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from huggingface_hub import snapshot_download
    snapshot_download(REPO, revision=REV, local_dir=MODEL_DIR, allow_patterns=["*.json", "*.txt", "model.safetensors", "LICENSE"])
    ev.check("weights SHA-256 equals the hub digest for the pinned revision", sha256_file(Path(MODEL_DIR) / "model.safetensors") == WEIGHTS_SHA256)
    import torch, transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM
    ev.fact("runtime", {"torch": torch.__version__, "transformers": transformers.__version__, "cc": list(torch.cuda.get_device_capability(0))})
    ev.check("compute capability is 12.0", tuple(torch.cuda.get_device_capability(0)) == (12, 0))
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=False)
    torch.cuda.synchronize(); base_mem = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, trust_remote_code=False, use_safetensors=True).to("cuda").eval()
    ev.check("every parameter is a bf16 CUDA tensor", all(p.is_cuda and p.dtype == torch.bfloat16 for p in model.parameters()))
    ev.fact("model_vram_mib", round((torch.cuda.memory_allocated() - base_mem) / 2**20, 1))
    msgs = [{"role": "system", "content": "You are a concise assistant."}, {"role": "user", "content": "In one sentence, what is a data pipeline?"}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt", truncation=True, max_length=MAX_CONTEXT).to("cuda"); n_in = enc.input_ids.shape[1]
    ev.check("input tensor is on the GPU and within the context bound", enc.input_ids.is_cuda and n_in <= MAX_CONTEXT, tokens=int(n_in))
    def generate():
        with torch.inference_mode():
            return model.generate(**enc, do_sample=False, max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tok.eos_token_id)
    generate(); torch.cuda.synchronize()
    t = time.perf_counter(); o1 = generate(); torch.cuda.synchronize(); dt = time.perf_counter() - t
    o2 = generate(); torch.cuda.synchronize()
    new = o1[0, n_in:]; answer = tok.decode(new, skip_special_tokens=True)
    ev.check("tokens were generated on the GPU", o1.is_cuda and new.numel() > 0, n_new=int(new.numel()))
    ev.check("greedy decoding is deterministic (two runs identical)", bool((o1 == o2).all()))
    ev.check("the answer is non-empty text", len(answer.strip()) > 10)
    ev.fact("answer", answer); ev.fact("tokens_per_second_end_to_end", round(new.numel() / dt, 1)); ev.fact("peak_vram_mib", round(torch.cuda.max_memory_allocated() / 2**20, 1))
    ev.fact("timing_note", "batch 1, warmup + synchronize, end-to-end generate(); not a benchmark")
    del model, enc, o1, o2; gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    ev.check("VRAM returns to its pre-load level", torch.cuda.memory_allocated() - base_mem < 32 * 2**20, residual_mib=round((torch.cuda.memory_allocated() - base_mem) / 2**20, 1))
    ev.fact("inference_status", "TRANSFORMERS_GPU_VALIDATED")
    ev.fact("vllm_status", "INFERENCE_NOT_RUN (this notebook is not vLLM)")
    status = ev.finalize("TRANSFORMERS_GPU_VALIDATED")
    print(json.dumps({"status": status, "answer": answer, "tok_s": ev.data["facts"]["tokens_per_second_end_to_end"]}))
