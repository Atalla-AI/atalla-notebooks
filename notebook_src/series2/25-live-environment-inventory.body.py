# %% [markdown]
# # 25 - live environment inventory and resource truth (read-only)
# Standard library only. Installs nothing, downloads nothing, starts no GPU process. Records the interpreter and ABI, **effective** CPU and
# memory limits (affinity, cgroup v1/v2), tools, GPU facts from `nvidia-smi`, installed versus imported versions of the packages that decide
# compatibility, `pip check` and a fingerprint of every installed distribution. A larger number shown by `/proc` is not an entitlement:
# the lowest effective limit is the one to plan with. This is inventory, not GPU evidence.

# %%
NOTEBOOK = "25-live-environment-inventory"
# @@PRELUDE2@@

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
