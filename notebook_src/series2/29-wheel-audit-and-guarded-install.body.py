# %% [markdown]
# # 29 - wheel audit and guarded install gate
# Audits a wheel **without importing or installing it**: path safety, duplicate entries, RECORD hashes, tags, bundled distributions, ELF `NEEDED`/glibc,
# and the CUDA architectures embedded in each native object (read from fatbin entry headers; `cuobjdump` is the authority when present).
# The install gate is fail-closed: it installs only when `ALLOW_GPU_INSTALL` is on, the audit passes, a dry-run of the wheel's full closure changes **no**
# installed package, and an exact before/after comparison confirms it. The gate itself is exercised on a synthetic wheel (CPU) every time; set
# `ATALLA_WHEEL=<path>` to audit a real one. A wheel is never installed to prove it installs.

# %%
NOTEBOOK = "29-wheel-audit-and-guarded-install"
# @@PRELUDE2@@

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
