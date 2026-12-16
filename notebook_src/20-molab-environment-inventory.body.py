# %% [markdown]
# # 20 - molab environment inventory
#
# Read-only. Works **before** Atalla or RAPIDS is installed: it uses only the standard library and the interpreter and `pip` that
# molab already gave this notebook. It installs nothing, starts no GPU job and sends nothing anywhere.
#
# * Records every installed distribution with its `Requires-Dist`, `Provides-Extra`, wheel tags and `RECORD` digest, the Python ABI,
#   platform, `pip` and `marimo` versions, `pip check`, NVIDIA GPU facts from `nvidia-smi`, and (only if CuPy is installed) the CUDA
#   driver/runtime API numbers from a fresh same-interpreter probe.
# * Three fingerprints: `versions`, `metadata` (moves when dependency edges change even if no version does) and `environment`
#   (ABI, platform, GPU, driver, runtime).
# * **Inventory only.** It says what is installed, not what works. It is not GPU evidence and promotes nothing.
# * Nothing about hostnames, user names, paths, environment variables or UUIDs is written. Download the evidence ZIP before the
#   session ends and keep it: molab's environment can change between sessions, and this snapshot is how that is noticed.

# %%
NOTEBOOK = "20-molab-environment-inventory"

# @@PRELUDE@@

# %%
import hashlib as _hashlib
import importlib.util as _importlib_util
import re as _re
import shutil as _shutil

SNAPSHOT_SCHEMA = "atalla.env-snapshot/1"  # shared with the SDK's atalla.compatibility (CI compares the two implementations)


def inv_canon(name):
    return _re.sub(r"[-_.]+", "-", name).lower()


def inv_digest(value):
    return _hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def inv_redact(requirement):
    """A direct reference may carry credentials or a local path; the snapshot is shipped, so neither is kept."""
    return re.sub(r"@\s*(?:file:\S+|[a-z+]+://[^/\s]*@\S+)", "@ <redacted-url>", requirement)


def inv_requires_digest(requires):
    return None if requires is None else inv_digest(sorted(requires))  # None = unknown, [] = genuinely none


def inv_fingerprints(snapshot):
    platform_info = snapshot.get("platform", {})
    versions = inv_digest({
        "python": platform_info.get("python"), "abi": platform_info.get("abi"), "machine": platform_info.get("machine"),
        "glibc": platform_info.get("glibc"), "pip": snapshot.get("tools", {}).get("pip"),
        "distributions": sorted((inv_canon(d["name"]), d["version"]) for d in snapshot["distributions"])})
    metadata_rows = [[inv_canon(d["name"]), d["version"], inv_requires_digest(d.get("requires_dist")),
                      None if d.get("provides_extra") is None else sorted(d["provides_extra"]), d.get("wheel_tags"),
                      d.get("record_sha256")]
                     for d in sorted(snapshot["distributions"], key=lambda d: inv_canon(d["name"]))]
    gpu, runtime = snapshot.get("gpu") or {}, snapshot.get("runtime") or {}
    environment = inv_digest({"platform": snapshot.get("platform"), "pip": snapshot.get("tools", {}).get("pip"),
                              "gpu": {k: gpu.get(k) for k in ("model", "compute_capability", "memory_mib", "driver")},
                              "runtime": {k: runtime.get(k) for k in ("driver_api", "runtime_api", "cupy")}})
    return {"versions": versions, "metadata": inv_digest(metadata_rows), "environment": environment}


def inv_run(argv, timeout):
    done = run_command(argv, timeout=timeout)  # prelude helper: no shell, bounded, never raises
    return done["code"], (done["stdout"] + done["stderr"])


def inv_gpu():
    exe = _shutil.which("nvidia-smi")
    if not exe:
        return None
    code, text = inv_run([exe, "--query-gpu=name,compute_cap,memory.total,driver_version", "--format=csv,noheader,nounits"], 20)
    if code != 0 or not text.strip():
        return {"error": "nvidia-smi failed"}
    first = [part.strip() for part in text.strip().splitlines()[0].split(",")]
    if len(first) != 4:
        return {"error": "unexpected nvidia-smi output"}
    return {"model": first[0], "compute_capability": first[1], "memory_mib": first[2], "driver": first[3]}


INV_RUNTIME_PROBE = ("import json,cupy;print(json.dumps({'driver_api':cupy.cuda.runtime.driverGetVersion(),"
                     "'runtime_api':cupy.cuda.runtime.runtimeGetVersion(),'cupy':cupy.__version__}))")


def inv_runtime():
    if _importlib_util.find_spec("cupy") is None:
        return None
    code, text = inv_run([sys.executable, "-c", INV_RUNTIME_PROBE], 120)
    if code != 0:
        return {"error": "cupy import or runtime query failed", "tail": sanitize(text[-300:])}
    return json.loads(text.strip().splitlines()[-1])


def inv_nvcc():
    exe = _shutil.which("nvcc")
    if not exe:
        return None
    code, text = inv_run([exe, "--version"], 20)
    found = _re.search(r"release (\d+\.\d+).*?V(\d+\.\d+\.\d+)", text, _re.S)
    return {"release": found.group(1), "version": found.group(2)} if found else {"error": "unparsed"}


def inv_collect():
    seen, duplicates = {}, []
    for dist in importlib.metadata.distributions():
        raw_name = dist.metadata["Name"]
        if not raw_name:
            continue
        key = inv_canon(raw_name)
        requires = sorted(inv_redact(r) for r in dist.requires or [])
        wheel = dist.read_text("WHEEL") or ""
        tags = sorted(line.split(":", 1)[1].strip() for line in wheel.splitlines() if line.startswith("Tag:")) or None
        record = dist.read_text("RECORD")
        entry = {"name": key, "version": dist.version, "requires_dist": requires,
                 "provides_extra": sorted(dist.metadata.get_all("Provides-Extra") or []),
                 "metadata_digest": inv_requires_digest(requires), "wheel_tags": tags,
                 "record_sha256": _hashlib.sha256(record.encode()).hexdigest() if record else None}
        if key in seen:
            duplicates.append(key)
            if seen[key]["version"] != entry["version"]:
                seen[key].setdefault("conflicting_versions", []).append(entry["version"])
            continue
        seen[key] = entry
    libc = platform.libc_ver()
    snapshot = {
        "schema": SNAPSHOT_SCHEMA, "source": "live-inventory", "captured": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platform": {"python": platform.python_version(), "abi": f"cp{sys.version_info.major}{sys.version_info.minor}",
                     "machine": platform.machine(), "glibc": libc[1] if libc[0] == "glibc" and libc[1] else None, "os": platform.system()},
        "tools": {"pip": seen.get("pip", {}).get("version"), "marimo": seen.get("marimo", {}).get("version")},
        "distributions": [seen[k] for k in sorted(seen)], "duplicates": sorted(set(duplicates)),
        "gpu": inv_gpu(), "runtime": inv_runtime(), "toolchain": {"nvcc": inv_nvcc()}, "pip_check": None,
        "unknown": ["active_extras", "loaded_native_libraries"], "note": "notebook 20 (stdlib collector)"}
    code, text = inv_run([sys.executable, "-m", "pip", "check"], 300)
    snapshot["pip_check"] = {"exit": code, "lines": [sanitize(line[:300]) for line in text.splitlines() if line.strip()][:50]}
    snapshot["fingerprint"] = inv_fingerprints(snapshot)["versions"]
    snapshot["fingerprints"] = inv_fingerprints(snapshot)
    return snapshot

# %% [markdown]
# ## Collect

# %%
os.environ.setdefault("ATALLA_CPU_ONLY", "1")
OUTPUT_ROOT = resolve_output_root()
OUT, WORK = prepare_output(NOTEBOOK, OUTPUT_ROOT)
ev = Evidence(NOTEBOOK, "Read-only inventory of this environment (no installs, no GPU work)", OUT)
ev.set_backend("cpu", "cpu", gpu=False)
snapshot = inv_collect()
SNAPSHOT_FILE = OUT / "environment-snapshot.json"
SNAPSHOT_FILE.write_text(json.dumps(snapshot, indent=1, sort_keys=True) + "\n")  # not run through sanitize(): it would corrupt version strings
snapshot_bytes = SNAPSHOT_FILE.read_bytes()

# %% [markdown]
# ## Self-checks (the snapshot is internally consistent and clean)

# %%
_dists = snapshot["distributions"]
_blob = json.dumps(snapshot)
_names = [d["name"] for d in _dists]
ev.check("snapshot has distributions with unique canonical names", bool(_dists) and len(set(_names)) == len(_names), count=len(_dists))
ev.check("every distribution has a version", all(d["version"] for d in _dists))
ev.check("the three fingerprints recompute to the recorded values", snapshot["fingerprints"] == inv_fingerprints(snapshot))
ev.check("Requires-Dist is recorded for every distribution (empty list = none, never missing)", all(d["requires_dist"] is not None for d in _dists))
ev.check("the pip version is recorded (marimo's version too when marimo is installed; otherwise it is recorded as null)", bool(snapshot["tools"]["pip"]),
         pip=snapshot["tools"]["pip"], marimo=snapshot["tools"]["marimo"])
def _inv_keys(value):
    if isinstance(value, dict):
        for k, v in value.items():
            yield str(k).lower()
            yield from _inv_keys(v)
    elif isinstance(value, list):
        for v in value:
            yield from _inv_keys(v)


ev.check("no host name, user name, home path or environment dump in the snapshot",
         all(token not in _blob for token in ("/home/", "/Users/", "/root/", "/media/", "/tmp/"))
         and not ({"environ", "env", "hostname", "uuid", "token", "password"} & set(_inv_keys(snapshot))))
ev.check("the snapshot document is the same bytes that will be shipped", SNAPSHOT_FILE.read_bytes() == snapshot_bytes)
ev.check("pip check was run and recorded", snapshot["pip_check"] is not None, exit=snapshot["pip_check"]["exit"])
try:
    from atalla.compatibility import schema as _sdk_schema  # optional: only when the SDK happens to be installed
    ev.check("the SDK's own validator accepts the snapshot", _sdk_schema.validate_snapshot(snapshot) == [])
except ImportError:
    ev.skip("SDK validator", "atalla-ai is not installed (not needed for this notebook)")
ev.data["extra"] = {"fingerprints": snapshot["fingerprints"], "distributions": len(_dists), "duplicates": snapshot["duplicates"],
                    "pip_check_exit": snapshot["pip_check"]["exit"], "gpu_observed": snapshot["gpu"] is not None,
                    "cupy_runtime_observed": snapshot["runtime"] is not None, "nvcc": snapshot["toolchain"]["nvcc"]}
ev.limit("Inventory only: it records what is installed, not what works. It is not GPU or runtime evidence.")
ev.limit("Active extras and loaded native library versions are unknown; wheel tags and RECORD digests exist only for wheel installs.")
if snapshot["gpu"] is None:
    ev.limit("No NVIDIA GPU was visible (nvidia-smi absent): GPU fields are unknown, not zero.")
ev.artifact(SNAPSHOT_FILE, "environment-snapshot", rows=len(_dists))
ev.finalize(success_status="PASS")
ev.write()
print(ev.summary())
print("fingerprints:", json.dumps(snapshot["fingerprints"], indent=1))
