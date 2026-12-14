# %% [markdown]
# # 26 - dependency planner: individual and combined profiles (read-only)
# For each requirement set, runs pip's own resolver in `--dry-run` with **every installed package pinned as a constraint**, so a plan can never
# silently change torch, Triton, numba or anything else preinstalled. `ACCEPT` means "pip can satisfy it without changing a baseline package"
# (a no-op is `NOT_NEEDED`). `BLOCKED` records the exact conflict chain. With `EXPLORE_RELAXED` on, it additionally relaxes the named pins one
# at a time to *enumerate* every conflicting edge; that result is `NON_INSTALLABLE` by construction and is never a plan.
# Nothing is installed. `ACCEPT` is not GPU validation. Needs network access to the package index.

# %%
NOTEBOOK = "26-dependency-planner"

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
ENABLE_NETWORK = False        # visible control: allow the dry-run resolver to contact the package index
EXPLORE_RELAXED = False       # visible control: enumerate conflict edges by relaxing pins (NON_INSTALLABLE output)
NVIDIA_INDEX = False          # visible control: also allow the NVIDIA index for NVIDIA/RAPIDS names
SETS = {"cudf": ["cudf-cu13"], "cudf-polars": ["cudf-polars-cu13"], "dask-cudf": ["dask-cudf-cu13"], "cuml": ["cuml-cu13"],
        "cugraph": ["cugraph-cu13"], "rmm": ["rmm-cu13"], "cupy": ["cupy-cuda13x"], "cuvs": ["cuvs-cu13"],
        "vllm-official": ["vllm==0.25.1"], "rapids+vllm": ["vllm==0.25.1", "cudf-cu13"]}
if os.environ.get("ATALLA_PLAN_SETS"):          # comma-separated subset of SETS
    SETS = {k: v for k, v in SETS.items() if k in os.environ["ATALLA_PLAN_SETS"].split(",")}
ev = Evidence(NOTEBOOK, "Read-only pip dry-run plans against the live baseline; ACCEPT is metadata only")
net = flag(ENABLE_NETWORK, "ATALLA_PLAN_NETWORK")
explore = flag(EXPLORE_RELAXED, "ATALLA_EXPLORE_RELAXED")
baseline = dist_versions()
ev.fact("baseline_distributions", len(baseline))
ev.fact("baseline_fingerprint", sha256_bytes(json.dumps(sorted(baseline.items()), separators=(",", ":")).encode())[:16])
ev.check("a baseline of installed distributions was read", len(baseline) > 10)
before = dict(baseline)

# %% [markdown]
# ## Plans

# %%
plans = {}
if not net:
    ev.skip("dry-run plans", "ENABLE_NETWORK off (set ENABLE_NETWORK = True or ATALLA_PLAN_NETWORK=1)")
else:
    for name, reqs in SETS.items():
        print("planning", name, flush=True)   # progress: long silent cells can lose their connection
        code, rep, text = pip_dry_run(reqs, baseline, extra_index="https://pypi.nvidia.com" if NVIDIA_INDEX or os.environ.get("ATALLA_NVIDIA_INDEX") == "1" else None)
        entry = {"requirements": reqs, "pip_exit": code}
        if rep is not None:
            inst = {re.sub(r"[-_.]+", "-", e["metadata"]["name"]).lower(): e["metadata"]["version"] for e in rep.get("install", [])}
            changed = {n: "%s->%s" % (baseline[n], v) for n, v in inst.items() if n in baseline and baseline[n] != v}
            entry.update({"status": "NOT_NEEDED" if not inst else ("BLOCKED" if changed else "ACCEPT"), "would_install": len(inst), "baseline_changes": changed})
        else:
            chain = conflict_block(text)
            entry.update({"status": "BLOCKED", "failure": "RESOLUTION_IMPOSSIBLE" if "ResolutionImpossible" in text else "RESOLVER_FAILED",
                          "conflict_chain": [sanitize(l, 220) for l in chain][:10], "blocking_pin": constrained_name(chain)})
        plans[name] = entry
        print("  ->", entry["status"], entry.get("blocking_pin") or "", flush=True)
        ev.check("%s: a defined verdict was reached" % name, entry["status"] in ("ACCEPT", "BLOCKED", "NOT_NEEDED"), status=entry["status"])
        if entry["status"] == "BLOCKED":
            ev.block("BLOCKED_DEPENDENCY", "%s cannot be installed without changing the managed baseline" % name, profile=name, blocking_pin=entry.get("blocking_pin"))
ev.fact("plans", plans)

# %% [markdown]
# ## Exploratory relaxation (NON_INSTALLABLE)

# %%
explored = {}
if explore and net:
    for name in [n for n, p in plans.items() if p.get("status") == "BLOCKED"]:
        relaxed, edges, final = [], [], None
        print("exploring", name, flush=True)
        cons = dict(baseline)
        for _ in range(30):
            code, rep, text = pip_dry_run(SETS[name], cons, 800)
            if rep is not None:
                inst = {re.sub(r"[-_.]+", "-", e["metadata"]["name"]).lower(): e["metadata"]["version"] for e in rep.get("install", [])}
                final = {"new": sum(1 for n in inst if n not in baseline), "baseline_changed": {n: "%s->%s" % (baseline[n], v) for n, v in inst.items() if n in baseline and baseline[n] != v}}
                break
            chain = conflict_block(text); pin = constrained_name(chain)
            edges.append(" | ".join(sanitize(l, 160) for l in chain)[:300])
            if not pin or pin not in cons:
                final = {"stuck": sanitize(" | ".join(chain), 300)}; break
            relaxed.append(pin); cons.pop(pin)
        explored[name] = {"INSTALLABLE": False, "label": "NON_INSTALLABLE exploratory enumeration", "relaxed_in_order": relaxed, "edges": edges, "result": final}
    ev.fact("exploratory_relaxed", explored)
elif explore:
    ev.skip("exploratory relaxation", "needs ENABLE_NETWORK")
else:
    ev.skip("exploratory relaxation", "EXPLORE_RELAXED off")

# %%
after = dist_versions()
ev.check("planning changed no installed package (before == after)", after == before)
ev.fact("installs_performed", 0)
status = ev.finalize("ACCEPT" if plans and not ev.data["blocks"] else "CPU_VALIDATED")
print(json.dumps({"status": status, "plans": {k: [v.get("status"), v.get("blocking_pin"), len(v.get("baseline_changes") or {})] for k, v in plans.items()}}))
