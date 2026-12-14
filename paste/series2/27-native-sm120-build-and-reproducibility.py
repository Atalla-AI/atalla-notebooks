# %% [markdown]
# # 27 - native SM120 compile, same-byte proof and reproducibility investigation
# Stage A (always, read-only): preflight (nvcc, g++, GPU compute capability 12.0, memory), then a **tiny** CUDA program compiled with explicit
# `-gencode arch=compute_120,code=sm_120`, run, and compared with a CPU reference. Compiled twice in different directories to see whether the
# bytes are stable. Stage B (`ALLOW_NATIVE_BUILD`): builds the pinned `atalla-cuda` commit twice in clean directories with one `nvcc` process
# each, hashes both, and when the hashes differ compares every ELF section to find *what* differs. Equal hashes of two builds are the only thing
# that earns the word "reproducible"; this notebook claims nothing beyond what it measured. Nothing is installed or published.

# %%
NOTEBOOK = "27-native-sm120-build-and-reproducibility"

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
ENABLE_GPU = False          # visible control: compile for and run on the GPU
ALLOW_NATIVE_BUILD = False  # visible control: also build the pinned atalla-cuda commit twice (downloads that one GitHub source tarball)
ATALLA_CUDA_SHA = "9da65fcbce72312859ba624a58e84b46abab33db"
import struct, tarfile, tempfile, urllib.request
ev = Evidence(NOTEBOOK, "Native SM120 compile + determinism investigation; experimental, never a release")
gpu_on, build_on = flag(ENABLE_GPU, "ATALLA_ENABLE_GPU"), flag(ALLOW_NATIVE_BUILD, "ATALLA_ALLOW_NATIVE_BUILD")
gpu = gpu_facts(); ev.fact("gpu", gpu)
nvcc_ok = shutil.which("nvcc") is not None
ev.fact("nvcc", sh(["nvcc", "--version"], 20)[1].strip().splitlines()[-2:] if nvcc_ok else None)
if gpu_on or build_on:
    ev.check("nvcc and g++ are present", nvcc_ok and shutil.which("g++") is not None)
else:
    ev.skip("toolchain presence", "no GPU or build control enabled; facts recorded only")
cc_ok = bool(gpu) and gpu["cc"] == "12.0"
if gpu_on:
    ev.check("GPU compute capability is 12.0 (sm_120 may be advertised)", cc_ok, found=(gpu or {}).get("cc"))
    ev.check("free VRAM is above the 256 MiB first-smoke budget", bool(gpu) and gpu["mem_free_mib"] > 256)

# %% [markdown]
# ## A. Tiny kernel: compile, run, CPU reference, byte stability

# %%
CU = r'''
#include <cstdio>
#include <cstdint>
__global__ void mix(const uint32_t* a, uint64_t* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (uint64_t)a[i] * 2654435761ull + 12345ull;
}
int main() {
    const int n = 4096; uint32_t h[n]; uint64_t r[n];
    for (int i = 0; i < n; i++) h[i] = (uint32_t)(i * 7 + 3);
    uint32_t* da; uint64_t* dout; cudaMalloc(&da, sizeof(h)); cudaMalloc(&dout, sizeof(r));
    cudaMemcpy(da, h, sizeof(h), cudaMemcpyHostToDevice);
    mix<<<(n + 255) / 256, 256>>>(da, dout, n); cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { printf("ERR %s\n", cudaGetErrorString(e)); return 2; }
    cudaMemcpy(r, dout, sizeof(r), cudaMemcpyDeviceToHost);
    uint64_t s = 0; for (int i = 0; i < n; i++) s += r[i];
    printf("SUM %llu\n", (unsigned long long)s); return 0;
}
'''
def tiny_build(tag):
    d = Path(tempfile.mkdtemp(prefix="atalla-tiny-" + tag + "-"))
    (d / "k.cu").write_text(CU)
    code, out = sh(["nvcc", "-std=c++17", "-gencode", "arch=compute_120,code=sm_120", "-Xcompiler", "-ffile-prefix-map=%s=." % d, "-o", str(d / "k"), str(d / "k.cu")], 300, cwd=d)
    return d, code, out
if nvcc_ok and gpu_on and cc_ok:
    da, c1, o1 = tiny_build("a"); db, c2, o2 = tiny_build("b")
    ev.check("tiny kernel compiled twice (one nvcc process each)", c1 == 0 and c2 == 0, out=sanitize(o1 + o2, 300))
    if c1 == 0 and c2 == 0:
        code, out = sh([str(da / "k")], 60)
        ref = sum((((i * 7 + 3) * 2654435761 + 12345) & (2**64 - 1)) for i in range(4096)) & (2**64 - 1)
        ev.check("GPU result equals the CPU reference (synchronized, exact integer sum)", code == 0 and out.strip() == "SUM %d" % ref, exit=code, got=sanitize(out, 80))
        ha, hb = sha256_file(da / "k"), sha256_file(db / "k")
        ev.fact("tiny_binary_sha256_build_a", ha); ev.fact("tiny_binary_sha256_build_b", hb)
        ev.fact("tiny_identical_across_two_clean_builds", ha == hb)
else:
    ev.skip("tiny kernel", "needs ENABLE_GPU, nvcc and a compute-capability 12.0 GPU")

# %% [markdown]
# ## B. Pinned atalla-cuda: two clean builds and a section-level comparison

# %%
def elf_sections(path):
    b = Path(path).read_bytes()
    assert b[:4] == b"\x7fELF" and b[4] == 2
    shoff, = struct.unpack_from("<Q", b, 0x28); shentsize, shnum, shstrndx = struct.unpack_from("<HHH", b, 0x3A)
    sec = [struct.unpack_from("<IIQQQQIIQQ", b, shoff + i * shentsize) for i in range(shnum)]
    stroff = sec[shstrndx][4]
    out = {}
    for name_off, typ, flags, addr, off, size, *_ in sec:
        end = b.index(b"\0", stroff + name_off); name = b[stroff + name_off:end].decode()
        out[name] = sha256_bytes(b[off:off + size]) if typ != 8 else "NOBITS"
    return out

def build_cuda(tag, fixed=None):
    if fixed:                                   # the SAME absolute path for every build: tests whether the build directory is what makes bytes differ
        w = Path(fixed); shutil.rmtree(w, ignore_errors=True); w.mkdir(parents=True)
    else:
        w = Path(tempfile.mkdtemp(prefix="atalla-cuda-" + tag + "-"))
    tgz = w / "src.tgz"
    urllib.request.urlretrieve("https://codeload.github.com/Atalla-AI/atalla-cuda/tar.gz/" + ATALLA_CUDA_SHA, tgz)
    with tarfile.open(tgz) as t:
        for m in t.getmembers():
            assert not m.name.startswith("/") and ".." not in m.name.split("/") and not m.issym() and not m.islnk(), m.name
        t.extractall(w, filter="data")
    root = w / ("atalla-cuda-" + ATALLA_CUDA_SHA); lib = w / "libatalla_cuda.so"
    t0 = time.time()
    code, out = sh(["nvcc", "-std=c++17", "-gencode", "arch=compute_120,code=sm_120", "-cudart", "static", "-Xcompiler", "-fPIC", "-shared", "-I", str(root / "include"),
                    "-Xcompiler", "-ffile-prefix-map=%s=." % root, str(root / "src/runtime/runtime.cu"), str(root / "src/kernels/row_fingerprint.cu"),
                    str(root / "src/kernels/numeric_quality_scan.cu"), "-o", str(lib)], 900, cwd=w)
    return {"dir": w, "exit": code, "seconds": round(time.time() - t0, 1), "lib": lib, "tgz_sha256": sha256_file(tgz), "out": sanitize(out, 300)}

if not build_on:
    ev.skip("atalla-cuda double build", "ALLOW_NATIVE_BUILD off")
elif not (nvcc_ok and cc_ok):
    ev.block("BLOCKED_PLATFORM", "no nvcc or no compute capability 12.0 GPU in this session")
else:
    b1, b2 = build_cuda("one"), build_cuda("two")
    ev.check("both builds exited 0", b1["exit"] == 0 and b2["exit"] == 0, outs=[b1["out"], b2["out"]])
    ev.check("both source tarballs are identical bytes", b1["tgz_sha256"] == b2["tgz_sha256"], sha256=b1["tgz_sha256"])
    if b1["exit"] == 0 and b2["exit"] == 0:
        h1, h2 = sha256_file(b1["lib"]), sha256_file(b2["lib"])
        s1, s2 = elf_sections(b1["lib"]), elf_sections(b2["lib"])
        diff = sorted(n for n in set(s1) | set(s2) if s1.get(n) != s2.get(n))
        ev.fact("atalla_cuda_commit", ATALLA_CUDA_SHA); ev.fact("build_sha256", [h1, h2]); ev.fact("bytes", Path(b1["lib"]).stat().st_size)
        ev.fact("identical_across_two_clean_builds", h1 == h2); ev.fact("differing_elf_sections", diff)
        ev.fact("reproducibility_verdict", "REPRODUCED (two identical builds, this toolchain, this session)" if h1 == h2 else "NOT_REPRODUCIBLE (sections differ: %s)" % diff)
        ev.check("each ELF section hash was computed", len(s1) > 5 and len(s2) > 5, sections=len(s1))
        code, dyn = sh(["readelf", "-d", str(b1["lib"])], 30); ev.fact("needed", re.findall(r"NEEDED.*\[(.*?)\]", dyn)); ev.fact("rpath", re.findall(r"(?:RPATH|RUNPATH).*\[(.*?)\]", dyn))
        code, syms = sh(["readelf", "-V", str(b1["lib"])], 30); ev.fact("glibc_max", sorted(set(re.findall(r"GLIBC_[0-9.]+", syms)), key=lambda s: [int(x) for x in s[6:].split(".")])[-1:])
        ev.fact("cuobjdump", "NOT_RUN: not installed" if not shutil.which("cuobjdump") else "available")
        ev.fact("same_bytes_gpu_tests", "not run here; use the exact bytes with atalla-cuda's tests (see notebook 19 / evidence)")

# %% [markdown]
# ## C. Same absolute build path, built twice (isolates the build directory as a cause)

# %%
if build_on and nvcc_ok and cc_ok:
    FIXED = "/tmp/atalla-cuda-fixed-path"
    fa = build_cuda("fixed-1", FIXED); ha = sha256_file(fa["lib"]) if fa["exit"] == 0 else None
    keep = Path("/tmp/atalla-cuda-fixed-first.so"); shutil.copy(fa["lib"], keep) if ha else None
    fb = build_cuda("fixed-2", FIXED); hb = sha256_file(fb["lib"]) if fb["exit"] == 0 else None
    ev.check("both fixed-path builds exited 0", fa["exit"] == 0 and fb["exit"] == 0)
    if ha and hb:
        sa, sb = elf_sections(keep), elf_sections(fb["lib"]); dd = sorted(n for n in set(sa) | set(sb) if sa.get(n) != sb.get(n))
        ev.fact("fixed_path_build_sha256", [ha, hb]); ev.fact("fixed_path_identical", ha == hb); ev.fact("fixed_path_differing_sections", dd)
        ev.fact("path_hypothesis", "identical bytes at a fixed absolute path" if ha == hb else "at a fixed absolute path the differing sections shrink to %s (compare section C of the two clean-directory builds above)" % dd)
    # D. does stripping the local symbol table (what differs) make the pair identical? Stripped copies only; the build outputs stay as built.
    if ha and hb and shutil.which("strip"):
        def stripped(src, tag):
            dst = Path("/tmp/atalla-stripped-" + tag + ".so"); shutil.copy(src, dst)
            code, out = sh(["strip", "--strip-unneeded", str(dst)], 60); return dst, code
        s1_, c1_ = stripped(keep, "a"); s2_, c2_ = stripped(fb["lib"], "b")
        if c1_ == 0 and c2_ == 0:
            sh1, sh2 = sha256_file(s1_), sha256_file(s2_)
            ev.fact("stripped_fixed_path_sha256", [sh1, sh2]); ev.fact("stripped_fixed_path_identical", sh1 == sh2)
            ev.fact("stripped_differing_sections", sorted(n for n in set(elf_sections(s1_)) | set(elf_sections(s2_)) if elf_sections(s1_).get(n) != elf_sections(s2_).get(n)))
            code, dyn = sh(["nm", "-D", "--defined-only", str(s1_)], 30); ev.check("the public ABI symbols survive stripping", all(x in dyn for x in ("atalla_row_fingerprint", "atalla_numeric_quality_scan", "atalla_abi_version")))
        for f in (s1_, s2_):
            f.unlink(missing_ok=True)
    keep.unlink(missing_ok=True)

# %%
status = ev.finalize("GPU_VALIDATED" if gpu_on and not ev.data["blocks"] and any("GPU result equals" in c["name"] and c["ok"] for c in ev.data["checks"]) else "CPU_VALIDATED")
print(json.dumps({"status": status, "reproducibility": ev.data["facts"].get("reproducibility_verdict"), "tiny_identical": ev.data["facts"].get("tiny_identical_across_two_clean_builds"),
                  "differing_sections": ev.data["facts"].get("differing_elf_sections"), "path_hypothesis": ev.data["facts"].get("path_hypothesis"), "stripped_identical": ev.data["facts"].get("stripped_fixed_path_identical"), "stripped_diff": ev.data["facts"].get("stripped_differing_sections")}))
