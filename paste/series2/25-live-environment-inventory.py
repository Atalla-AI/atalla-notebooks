# %% [markdown]
# # 25 - live environment inventory and resource truth (read-only)
# Standard library only. Installs nothing, downloads nothing, starts no GPU process. Records the interpreter and ABI, **effective** CPU and
# memory limits (affinity, cgroup v1/v2), tools, GPU facts from `nvidia-smi`, installed versus imported versions of the packages that decide
# compatibility, `pip check` and a fingerprint of every installed distribution. A larger number shown by `/proc` is not an entitlement:
# the lowest effective limit is the one to plan with. This is inventory, not GPU evidence.

# %%
NOTEBOOK = "25-live-environment-inventory"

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
ev = Evidence(NOTEBOOK, "Read-only environment inventory; not GPU validation")
ev.fact("python", {"version": platform.python_version(), "abi": "cp%d%d" % sys.version_info[:2], "platform": platform.platform(),
                   "libc": platform.libc_ver()})
ev.check("python is 3.13", sys.version_info[:2] == (3, 13), found=platform.python_version())

# %% [markdown]
# ## Effective limits (lowest wins)

# %%
def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None

meminfo = {l.split(":")[0]: int(l.split(":")[1].split()[0]) for l in (read("/proc/meminfo") or "").splitlines() if ":" in l and l.split(":")[1].split()}
cg = {"v2_memory_max": read("/sys/fs/cgroup/memory.max"), "v2_cpu_max": read("/sys/fs/cgroup/cpu.max"),
      "v1_memory_limit": read("/sys/fs/cgroup/memory/memory.limit_in_bytes"), "v1_cfs_quota": read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")}
mem_limits = [meminfo.get("MemTotal", 0) * 1024]
for key in ("v2_memory_max", "v1_memory_limit"):
    if cg[key] and cg[key].isdigit() and int(cg[key]) < 2**60:
        mem_limits.append(int(cg[key]))
cpu_limits = [len(os.sched_getaffinity(0))]
if cg["v2_cpu_max"] and not cg["v2_cpu_max"].startswith("max"):
    q, p = cg["v2_cpu_max"].split()[:2]
    cpu_limits.append(max(1, int(int(q) / int(p))))
if cg["v1_cfs_quota"] and cg["v1_cfs_quota"].lstrip("-").isdigit() and int(cg["v1_cfs_quota"]) > 0:
    cpu_limits.append(max(1, int(int(cg["v1_cfs_quota"]) / 100000)))
disk = shutil.disk_usage(os.getcwd())
disk_known = disk.total < 2**50          # a virtual filesystem reports exabytes; that is not a quota
effective = {"cpus": min(cpu_limits), "mem_gib": round(min(mem_limits) / 2**30, 1), "mem_available_gib": round(meminfo.get("MemAvailable", 0) / 2**20, 1),
             "disk_free_gib": round(disk.free / 2**30, 1) if disk_known else "UNKNOWN (virtual filesystem)", "cgroup_raw": cg}
ev.fact("effective_limits", effective)
ev.check("effective limits are positive", effective["cpus"] >= 1 and effective["mem_gib"] > 0)

# %% [markdown]
# ## Tools and GPU

# %%
tools = {t: bool(shutil.which(t)) for t in ("nvcc", "gcc", "g++", "cmake", "ninja", "make", "rustc", "cargo", "cuobjdump", "nvdisasm", "readelf",
                                            "objdump", "nm", "git", "uv", "pip", "ccache")}
ev.fact("tools", tools)
nvcc = sh(["nvcc", "--version"], 20)[1].strip().splitlines()[-2:] if tools["nvcc"] else None
ev.fact("nvcc", nvcc)
gpu = gpu_facts()
ev.fact("gpu", gpu)
ev.check("an NVIDIA GPU is visible", gpu is not None) if flag(False, "ATALLA_ENABLE_GPU") else ev.skip("GPU presence check", "ENABLE_GPU off; facts recorded anyway")
if gpu:
    ev.fact("gpu_is_sm120", gpu["cc"] == "12.0")

# %% [markdown]
# ## Installed versus imported (metadata can lie: a `+cu130` local version, a shadowed module)

# %%
versions = dist_versions()
KEYS = ["torch", "triton", "numba", "numpy", "polars", "pyarrow", "pandas", "duckdb", "cupy-cuda13x", "cuvs-cu13", "rmm-cu13", "pylibraft-cu13",
        "transformers", "tokenizers", "safetensors", "huggingface-hub", "accelerate", "vllm", "flashinfer-python", "cuda-toolkit",
        "nvidia-nvjitlink", "nvidia-cuda-nvrtc", "nvidia-cublas", "setuptools", "marimo", "atalla-ai", "pydantic"]
ev.fact("installed", {k: versions.get(k) for k in KEYS})
ev.fact("distribution_count", len(versions))
imported = {}
for mod, dist in (("numpy", "numpy"), ("polars", "polars"), ("pyarrow", "pyarrow"), ("duckdb", "duckdb"), ("marimo", "marimo")):
    code, out = sh([sys.executable, "-I", "-c", "import %s as m; print(getattr(m, '__version__', ''))" % mod], 120)
    imported[mod] = out.strip().splitlines()[-1] if code == 0 and out.strip() else None
    if imported[mod] is not None and versions.get(dist):
        ev.check("%s: imported version equals installed metadata" % mod, imported[mod].split("+")[0] == versions[dist].split("+")[0], imported=imported[mod], metadata=versions[dist])
if "torch" in versions:  # torch is imported in a child process so the notebook kernel never loads CUDA
    code, out = sh([sys.executable, "-I", "-c", "import torch,json;print(json.dumps({'v':torch.__version__,'cuda':torch.version.cuda,'avail':torch.cuda.is_available()}))"], 180)
    if code == 0:
        t = json.loads(out.strip().splitlines()[-1]); imported["torch"] = t
        ev.check("torch: imported public version equals installed metadata", t["v"].split("+")[0] == versions["torch"].split("+")[0], imported=t["v"], metadata=versions["torch"])
        ev.fact("torch_local_version_discrepancy", {"imported": t["v"], "metadata": versions["torch"], "differs": t["v"] != versions["torch"],
                                                    "note": "the binary build tag (+cuXXX) lives only in the imported module; trust it, not metadata, for the CUDA build"})
ev.fact("imported", imported)
fp_payload = json.dumps(sorted(versions.items()), separators=(",", ":")).encode()
ev.fact("versions_fingerprint", sha256_bytes(fp_payload)[:16])
code, out = sh([sys.executable, "-m", "pip", "check"], 180)
ev.fact("pip_check", {"exit": code, "tail": sanitize(out.strip().splitlines()[-1] if out.strip() else "", 200)})
ev.check("pip check reports no broken requirements", code == 0)

# %%
status = ev.finalize("CPU_VALIDATED")
print(json.dumps({"effective": {k: v for k, v in effective.items() if k != "cgroup_raw"}, "fingerprint": ev.data["facts"]["versions_fingerprint"], "status": status}))
