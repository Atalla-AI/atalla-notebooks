# %% [markdown]
# # 32 - GPU data engineering and inference in one process (coexistence)
# Runs Atalla-style GPU data operations (CuPy exact dedupe, cuVS brute-force neighbours) and a Transformers generation **in the same Python process
# and on the same GPU**, interleaved, each checked against an independent CPU reference. Proves the already-installed stacks coexist for this
# bounded case; it says nothing about cuDF/cuML/cuGraph (blocked, see notebook 26) or about vLLM (not installed). VRAM is measured before/after.

# %%
NOTEBOOK = "32-gpu-data-and-inference-coexistence"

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
ev = Evidence(NOTEBOOK, "CuPy/cuVS + Transformers in one process; installed stacks only")
g, inf = flag(ENABLE_GPU, "ATALLA_ENABLE_GPU"), flag(ALLOW_INFERENCE, "ATALLA_ALLOW_INFERENCE")
if not (g and inf):
    ev.skip("coexistence run", "needs ENABLE_GPU and ALLOW_INFERENCE")
    print(json.dumps({"status": ev.finalize("NOT_RUN")}))
elif not (Path(MODEL_DIR) / "model.safetensors").exists():
    ev.block("MODEL_NOT_DOWNLOADED", "run notebook 30 first")
    print(json.dumps({"status": ev.finalize()}))
else:
    import gc, numpy as np, torch, cupy as cp
    from cuvs.neighbors import brute_force
    from transformers import AutoTokenizer, AutoModelForCausalLM
    rng = np.random.default_rng(11)
    keys = rng.integers(0, 3000, 100_000, dtype=np.int64); X = rng.standard_normal((2048, 32)).astype(np.float32); Q = X[:32] + 0.01 * rng.standard_normal((32, 32)).astype(np.float32)
    def data_ops():
        u = cp.asnumpy(cp.unique(cp.asarray(keys))); cp.cuda.Stream.null.synchronize()
        d, nn = brute_force.search(brute_force.build(cp.asarray(X), metric="sqeuclidean"), cp.asarray(Q), 5); cp.cuda.Stream.null.synchronize()
        nn = cp.asnumpy(cp.asarray(nn)); ref = np.argsort(((Q[:, None, :] - X[None]) ** 2).sum(-1), axis=1)[:, :5]
        return bool(np.array_equal(u, np.unique(keys))), float(np.mean([len(set(a) & set(b)) / 5 for a, b in zip(nn, ref)]))
    ok, recall = data_ops(); ev.check("data operations before the model are correct", ok and recall >= 0.999, recall=recall)
    torch.cuda.synchronize(); free0, total = torch.cuda.mem_get_info()
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, trust_remote_code=False).to("cuda").eval()
    enc = tok(tok.apply_chat_template([{"role": "user", "content": "Name one use of deduplication."}], tokenize=False, add_generation_prompt=True), return_tensors="pt").to("cuda")
    with torch.inference_mode(): o1 = model.generate(**enc, do_sample=False, max_new_tokens=24, pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize(); text1 = tok.decode(o1[0, enc.input_ids.shape[1]:], skip_special_tokens=True)
    ok2, recall2 = data_ops(); ev.check("data operations WITH the model resident are still correct", ok2 and recall2 >= 0.999, recall=recall2)
    with torch.inference_mode(): o2 = model.generate(**enc, do_sample=False, max_new_tokens=24, pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    ev.check("generation after data operations equals generation before them (deterministic)", bool((o1 == o2).all()) and len(text1.strip()) > 3, text=sanitize(text1, 100))
    free1, _ = torch.cuda.mem_get_info(); ev.fact("vram_free_mib_before_after_model", [free0 >> 20, free1 >> 20]); ev.fact("vram_total_mib", total >> 20)
    ev.check("both stacks stayed within a bounded share of VRAM (< 3 GiB used by this notebook)", (free0 - free1) < 3 * 2**30, used_mib=(free0 - free1) >> 20)
    del model, enc, o1, o2; gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    ok3, recall3 = data_ops(); ev.check("data operations after unloading the model are correct", ok3 and recall3 >= 0.999)
    ev.fact("scope", "cupy 14.x + cuvs 26.6 + torch/transformers installed stacks; not cuDF/cuML/cuGraph; not vLLM")
    print(json.dumps({"status": ev.finalize("TRANSFORMERS_GPU_VALIDATED"), "text": sanitize(text1, 100)}))
