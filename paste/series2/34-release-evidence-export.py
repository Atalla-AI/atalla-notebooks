# %% [markdown]
# # 34 - release evidence export with fail-closed admissibility gates
# Collects the `evidence.json` files produced by notebooks 25-33 in this session, re-hashes them, checks each against the admission rules, and exports one ZIP
# with a manifest. **The verdict is conservative:** a notebook that failed, a claim without a measurement behind it, a missing notebook, or any vLLM/native-wheel
# status other than a real validation makes the corresponding gate `NOT_ADMISSIBLE`. Exporting evidence never publishes anything and never grants a release.

# %%
NOTEBOOK = "34-release-evidence-export"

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
ev = Evidence(NOTEBOOK, "Evidence export and admissibility gates")
root = ev.out.parent
found = {}
for p in sorted(root.glob("*/evidence.json")):
    if p.parent.name == NOTEBOOK: continue
    try:
        found[p.parent.name] = (json.loads(p.read_text()), sha256_file(p))
    except (OSError, ValueError):
        ev.check("%s evidence is readable JSON" % p.parent.name, False)
ev.fact("notebooks_found", sorted(found))
EXPECTED = ["25-live-environment-inventory", "26-dependency-planner", "27-native-sm120-build-and-reproducibility", "28-vllm-source-build-preflight", "29-wheel-audit-and-guarded-install",
            "30-transformers-gpu-reference-inference", "31-streaming-structured-tools-cancel", "32-gpu-data-and-inference-coexistence", "33-local-transport-contract-and-notebook-chat"]
ev.fact("missing_notebooks", [n for n in EXPECTED if n not in found])
problems = {}
for name, (d, h) in found.items():
    p = []
    if d.get("schema") != "atalla.series2-evidence/1": p.append("unknown schema")
    if d.get("status") not in STATUSES: p.append("undefined status")
    if d.get("status") == "FAILED" or d.get("failed"): p.append("has failed checks")
    if d.get("status") in ("GPU_VALIDATED", "TRANSFORMERS_GPU_VALIDATED") and not (d.get("n_checks", 0) > 0 and d.get("n_passed") == d.get("n_checks")): p.append("GPU claim without all checks passing")
    if d.get("status") == "TRANSFORMERS_GPU_VALIDATED" and "vllm" not in json.dumps(d.get("facts", {})).lower(): p.append("reference-backend claim does not state it is not vLLM")
    if re.search(r"hf_[A-Za-z0-9]{8,}|ghp_[A-Za-z0-9]{8,}|https?://[^\s\"']*token=", json.dumps(d)): p.append("possible credential in evidence")
    problems[name] = p
    ev.check("%s: evidence is admissible as recorded" % name, not p, problems=p)
def status_of(n): return found.get(n, ({}, ""))[0].get("status", "NOT_RUN")
f = lambda n, k: found.get(n, ({}, ""))[0].get("facts", {}).get(k)
gates = {
    "dependency_governance_plans": "ADMISSIBLE_AS_PLAN_ONLY" if status_of("26-dependency-planner") in ("ACCEPT", "BLOCKED") and not problems.get("26-dependency-planner") else "NOT_ADMISSIBLE",
    "native_sm120_same_bytes": "NOT_ADMISSIBLE" if status_of("27-native-sm120-build-and-reproducibility") not in ("GPU_VALIDATED",) else "EXPERIMENTAL_ONLY (no round-trip, no portability audit, no release)",
    "reproducible_build": "EXPERIMENTAL: %s" % (f("27-native-sm120-build-and-reproducibility", "reproducibility_verdict") or "UNKNOWN"),
    "transformers_reference_inference": "ADMISSIBLE_AS_REFERENCE_ONLY" if status_of("30-transformers-gpu-reference-inference") == "TRANSFORMERS_GPU_VALIDATED" and not problems.get("30-transformers-gpu-reference-inference") else "NOT_ADMISSIBLE",
    "vllm_sm120_validated": "NOT_ADMISSIBLE (INFERENCE_NOT_RUN: no vLLM was built or run)",
    "native_inference_wheel_release": "NOT_ADMISSIBLE",
    "compatibility_rate_over_90_percent": "NOT_ADMISSIBLE (needs >=20 distinct cases across >=3 fresh snapshots)"}
ev.fact("gates", gates)
ev.check("no gate that depends on vLLM is marked admissible", not any(k.startswith(("vllm", "native_inference")) and v.startswith("ADMISSIBLE") for k, v in gates.items()))
manifest = {"schema": "atalla.series2-export/1", "created": utc_now(), "evidence": {n: {"sha256": h, "status": d["status"], "checks": "%s/%s" % (d.get("n_passed"), d.get("n_checks"))} for n, (d, h) in found.items()}, "gates": gates}
(ev.out / "export-manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
with zipfile.ZipFile(ev.out / "release-evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.write(ev.out / "export-manifest.json", "export-manifest.json")
    for n in found: z.write(root / n / "evidence.json", "%s/evidence.json" % n)
ev.artifact(ev.out / "release-evidence.zip", "export-zip")
status = ev.finalize("CPU_VALIDATED")
print(json.dumps({"status": status, "export_zip_sha256": ev.data["artifacts"][0]["sha256"], "gates": gates}))
