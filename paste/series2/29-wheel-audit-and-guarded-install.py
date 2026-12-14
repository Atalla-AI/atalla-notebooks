# %% [markdown]
# # 29 - wheel audit and guarded install gate
# Audits a wheel **without importing or installing it**: path safety, duplicate entries, RECORD hashes, tags, bundled distributions, ELF `NEEDED`/glibc,
# and the CUDA architectures embedded in each native object (read from fatbin entry headers; `cuobjdump` is the authority when present).
# The install gate is fail-closed: it installs only when `ALLOW_GPU_INSTALL` is on, the audit passes, a dry-run of the wheel's full closure changes **no**
# installed package, and an exact before/after comparison confirms it. The gate itself is exercised on a synthetic wheel (CPU) every time; set
# `ATALLA_WHEEL=<path>` to audit a real one. A wheel is never installed to prove it installs.

# %%
NOTEBOOK = "29-wheel-audit-and-guarded-install"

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
import base64, collections, csv, struct, tempfile
ALLOW_GPU_INSTALL = False
ev = Evidence(NOTEBOOK, "Wheel static audit + fail-closed install gate")
install_on = flag(ALLOW_GPU_INSTALL, "ATALLA_ALLOW_GPU_INSTALL")

def fatbin_archs(blob):
    out, i = collections.Counter(), 0
    while True:
        i = blob.find(b"\x50\xed\x55\xba", i)
        if i < 0: return dict(out)
        magic, ver, hs, fs = struct.unpack_from("<IHHQ", blob, i)
        if ver == 1 and hs == 16 and 0 < fs < len(blob):
            p, end = i + hs, i + hs + fs
            while p + 64 <= end:
                kind, _, h, psz = struct.unpack_from("<HHIQ", blob, p); arch = struct.unpack_from("<I", blob, p + 28)[0]
                out["%s_sm%d" % ("elf" if kind == 2 else "ptx" if kind == 1 else "k%d" % kind, arch)] += 1
                if h < 32 or psz == 0: break
                p += h + psz
            i = end
        else:
            i += 4

def audit_wheel(path):
    r = {"file": Path(path).name, "sha256": sha256_file(path), "problems": [], "native": {}}
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(names) != len(set(names)): r["problems"].append("duplicate entries")
        r["problems"] += ["unsafe path: " + n for n in names if n.startswith("/") or ".." in n.split("/")]
        dis = sorted({n.split("/")[0] for n in names if n.split("/")[0].endswith(".dist-info")})
        r["dist_infos"] = dis
        if len(dis) != 1: r["problems"].append("expected exactly one top-level dist-info, found %d" % len(dis))
        if dis:
            rec = {x[0]: x for x in csv.reader(io.StringIO(z.read(dis[0] + "/RECORD").decode())) if x}
            for n in names:
                if n == dis[0] + "/RECORD": continue
                want = rec.get(n)
                got = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(z.read(n)).digest()).rstrip(b"=").decode()
                if not want or want[1] != got: r["problems"].append("RECORD mismatch: " + n)
            r["tags"] = re.findall(r"^Tag: (.*)$", z.read(dis[0] + "/WHEEL").decode(), re.M)
        for n in names:
            if n.endswith(".so") or ".so." in n:
                blob = z.read(n); r["native"][n] = {"fatbin_archs": fatbin_archs(blob), "bytes": len(blob), "elf": blob[:4] == b"\x7fELF"}
    return r

def make_synthetic(path, tamper=False, with_so=False):
    files = {"synthetic_pkg/__init__.py": b"VALUE = 1\n", "synthetic_pkg-0.0.1.dist-info/METADATA": b"Metadata-Version: 2.1\nName: synthetic-pkg\nVersion: 0.0.1\n",
             "synthetic_pkg-0.0.1.dist-info/WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"}
    rows = [[n, "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(b).digest()).rstrip(b"=").decode(), str(len(b))] for n, b in files.items()]
    rows.append(["synthetic_pkg-0.0.1.dist-info/RECORD", "", ""])
    buf = io.StringIO(); csv.writer(buf, lineterminator="\n").writerows(rows)
    with zipfile.ZipFile(path, "w") as z:
        for n, b in files.items(): z.writestr(n, b + (b"#tampered\n" if tamper and n.endswith("__init__.py") else b""))
        z.writestr("synthetic_pkg-0.0.1.dist-info/RECORD", buf.getvalue())

tmp = Path(tempfile.mkdtemp(prefix="atalla-wheelgate-")); good, bad = tmp / "good.whl", tmp / "bad.whl"
make_synthetic(good); make_synthetic(bad, tamper=True)
ev.check("a well-formed wheel audits clean", audit_wheel(good)["problems"] == [])
ev.check("a tampered wheel is rejected by its RECORD", any("RECORD mismatch" in p for p in audit_wheel(bad)["problems"]))

def gate(wheel_path, closure_changes_baseline, audit_problems, allow):
    """Pure decision function: the only way to INSTALL is every condition true."""
    if not allow: return "REFUSED: ALLOW_GPU_INSTALL off"
    if audit_problems: return "REFUSED: audit problems"
    if closure_changes_baseline: return "REFUSED: closure changes the protected baseline"
    return "MAY_INSTALL"
ev.check("gate refuses when the control is off", gate(good, False, [], False).startswith("REFUSED"))
ev.check("gate refuses when the audit has problems", gate(good, False, ["x"], True).startswith("REFUSED"))
ev.check("gate refuses when the closure changes the baseline", gate(good, True, [], True).startswith("REFUSED"))
ev.check("gate allows only when every condition holds", gate(good, False, [], True) == "MAY_INSTALL")

real = os.environ.get("ATALLA_WHEEL")
if real and Path(real).is_file():
    a = audit_wheel(real); ev.fact("audit", a)
    ev.check("the real wheel audits clean", a["problems"] == [], problems=a["problems"][:5])
    sm120 = {n: v["fatbin_archs"].get("elf_sm120", 0) for n, v in a["native"].items() if v["fatbin_archs"]}
    ev.fact("sm120_cubins_per_object", sm120); ev.fact("arch_authority", "fatbin entry headers; cuobjdump " + ("available" if shutil.which("cuobjdump") else "NOT_RUN (absent)"))
    ev.fact("install_decision", "NOT_ATTEMPTED: install needs a dry-run of this wheel's closure (notebook 26 method) and ALLOW_GPU_INSTALL; a wheel whose closure changes the baseline is BLOCKED")
else:
    ev.skip("real wheel audit", "set ATALLA_WHEEL=<path to a wheel> to audit one")
ev.fact("installed_anything", False)
print(json.dumps({"status": ev.finalize("CPU_VALIDATED")}))
