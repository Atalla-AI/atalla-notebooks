# %% [markdown]
# # 28 - vLLM source build: prerequisites, build-only plan and (opt-in) bounded build
# Resolves the pinned vLLM sdist from PyPI and verifies its SHA-256, then checks every prerequisite a real build needs (compiler, CUDA toolkit
# vs the torch runtime, cmake, ninja, Rust, Python headers, memory, disk) and plans the pip-installable build tools with the same fail-closed dry-run as
# notebook 26. `ALLOW_NATIVE_BUILD` runs **one** bounded build (`MAX_JOBS=1`, `TORCH_CUDA_ARCH_LIST=12.0`) only if *every* prerequisite is present;
# otherwise it records exactly what is missing. Direct `nvcc` is not a substitute for vLLM's build system, and nothing here changes the baseline.

# %%
NOTEBOOK = "28-vllm-source-build-preflight"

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
ENABLE_NETWORK = False
ALLOW_NATIVE_BUILD = False
VLLM_VERSION, VLLM_SDIST_SHA256 = "0.25.1", "ddbdec3f1c0f21afa70b7eb6ddf3faa29d26b1302ee4b5d5e00ec3af41b0c2e4"
import urllib.request
ev = Evidence(NOTEBOOK, "vLLM source-build feasibility; never claims a build that did not run")
net, build = flag(ENABLE_NETWORK, "ATALLA_PLAN_NETWORK"), flag(ALLOW_NATIVE_BUILD, "ATALLA_ALLOW_NATIVE_BUILD")
if net:
    meta = json.load(urllib.request.urlopen("https://pypi.org/pypi/vllm/%s/json" % VLLM_VERSION, timeout=60))
    sd = [u for u in meta["urls"] if u["packagetype"] == "sdist"]
    ev.check("the PyPI sdist digest equals the pinned digest", len(sd) == 1 and sd[0]["digests"]["sha256"] == VLLM_SDIST_SHA256, size=sd[0]["size"] if sd else None)
else:
    ev.skip("sdist digest", "ENABLE_NETWORK off")
need = {}
def tool_version(argv):
    code, out = sh(argv, 20); return out.strip().splitlines()[0] if code == 0 and out.strip() else None
need["gcc"] = tool_version(["gcc", "--version"]); need["nvcc"] = tool_version(["nvcc", "--version"] if shutil.which("nvcc") else ["false"])
for t in ("cmake", "ninja", "make", "rustc", "cargo", "git"):
    need[t] = tool_version([t, "--version"]) if shutil.which(t) else None
code, out = sh([sys.executable, "-c", "import sysconfig,os;print(os.path.exists(os.path.join(sysconfig.get_paths()['include'],'Python.h')))"], 20)
need["python_headers"] = out.strip() == "True"
code, out = sh([sys.executable, "-I", "-c", "import torch;print(torch.__version__, torch.version.cuda)"], 180)
need["torch"] = out.strip().splitlines()[-1] if code == 0 and out.strip() else None
ev.fact("prerequisites", need)
torch_cuda = need["torch"].split()[-1] if need["torch"] else None
nvcc_rel = re.search(r"release (\d+\.\d+)", sh(["nvcc", "--version"], 20)[1]) if shutil.which("nvcc") else None
ev.fact("cuda_compiler_vs_torch_runtime", {"nvcc": nvcc_rel.group(1) if nvcc_rel else None, "torch_cuda": torch_cuda,
        "same_major": bool(nvcc_rel and torch_cuda and nvcc_rel.group(1).split(".")[0] == torch_cuda.split(".")[0]),
        "same_minor": bool(nvcc_rel and torch_cuda and nvcc_rel.group(1) == torch_cuda),
        "note": "a minor difference is common but unproven for vLLM's extensions; a build must be followed by an import and kernel test"})
missing = [k for k, v in need.items() if not v]
ev.fact("missing_prerequisites", missing)
mem_gib = int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) / 2**20
ev.fact("mem_available_gib", round(mem_gib, 1))
if mem_gib < 16:
    ev.block("SKIPPED_RESOURCE", "available host memory %.1f GiB is below the 16 GiB single-job build floor" % mem_gib)

# %% [markdown]
# ## Build-only tools that pip can provide (dry-run plan; nothing installed)

# %%
before = dist_versions()
if net:
    for tool in ("cmake", "ninja"):
        if need[tool]:
            continue
        code, rep, text = pip_dry_run([tool], before)
        inst = {} if rep is None else {re.sub(r"[-_.]+", "-", e["metadata"]["name"]).lower(): e["metadata"]["version"] for e in rep.get("install", [])}
        changed = {n: v for n, v in inst.items() if n in before and before[n] != v}
        ev.fact("plan_" + tool, {"accept": rep is not None and not changed, "would_install": sorted("%s==%s" % kv for kv in inst.items()), "baseline_changes": changed})
        ev.check("%s: pip can supply it without changing the baseline" % tool, rep is not None and not changed)
ev.fact("rust", "not available from pip; rustup/static.rust-lang.org is an unverified channel for this policy -> no install attempted" if not need["cargo"] else "present")
ev.check("planning changed no installed package", dist_versions() == before)

# %% [markdown]
# ## Build (opt-in; only when nothing is missing)

# %%
ready = not missing and ev.data["facts"]["cuda_compiler_vs_torch_runtime"]["same_major"]
if not build:
    ev.skip("vLLM build", "ALLOW_NATIVE_BUILD off")
    ev.fact("build_status", "NOT_RUN")
elif not ready:
    ev.block("BLOCKED_DEPENDENCY", "build prerequisites missing: %s" % ", ".join(missing), missing=missing)
    ev.fact("build_status", "NOT_RUN (prerequisites missing)")
else:
    w = Path("/tmp/atalla-vllm-build"); shutil.rmtree(w, ignore_errors=True); w.mkdir()
    code, out = sh([sys.executable, "-m", "pip", "download", "vllm==%s" % VLLM_VERSION, "--no-binary", ":all:", "--no-deps", "--no-build-isolation", "-d", str(w)], 600)
    env = dict(os.environ, MAX_JOBS="1", NVCC_THREADS="1", TORCH_CUDA_ARCH_LIST="12.0", CMAKE_CUDA_ARCHITECTURES="120", VLLM_TARGET_DEVICE="cuda")
    ev.fact("build_command", "pip wheel <sdist> --no-deps --no-build-isolation (MAX_JOBS=1, TORCH_CUDA_ARCH_LIST=12.0)")
    sd = next(iter(w.glob("vllm-*.tar.gz")), None)
    ev.check("sdist downloaded and digest verified", bool(sd) and sha256_file(sd) == VLLM_SDIST_SHA256)
    if sd and sha256_file(sd) == VLLM_SDIST_SHA256:
        code, out = sh([sys.executable, "-m", "pip", "wheel", str(sd), "--no-deps", "--no-build-isolation", "-w", str(w / "out")], 7200, env=env)
        ev.check("the bounded build exited 0", code == 0, exit=code, tail=sanitize(out[-600:], 600))
        whl = next(iter((w / "out").glob("*.whl")), None) if (w / "out").exists() else None
        if whl:
            ev.fact("wheel", {"name": whl.name, "bytes": whl.stat().st_size, "sha256": sha256_file(whl)})

# %%
print(json.dumps({"status": ev.finalize("CPU_VALIDATED"), "missing": missing, "build": ev.data["facts"].get("build_status", "RAN")}))
