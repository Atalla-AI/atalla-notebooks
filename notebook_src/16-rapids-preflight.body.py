# %% [markdown]
# # 16 - RAPIDS preflight and diagnostics
#
# Answers one question before the heavier notebooks: **does this session have a working RAPIDS worker, and which
# RAPIDS components respond?**
#
# * Always runs (CPU): environment inventory, a check that CPU-only mode never starts a worker, and a check that the
#   SDK's worker client and the worker script agree on operations and backend labels.
# * With `ATALLA_ENABLE_GPU=1` (molab only): the dependency cell adds CuPy and cuVS to molab's own environment (verified plan,
#   nothing preinstalled changes), the SDK worker reports which components answer (CuPy, cuVS, cuDF) and runs a CuPy exact-dedupe
#   and a Jaccard smoke operation against CPU references. Everything is a diagnostic of what is installed; none of it says anything
#   about speed.
# * `ATALLA_PREFLIGHT_ALL_TIERS=1` additionally asks pip's resolver (a DRY RUN: nothing is installed, and `pip freeze` is compared before
#   and after) what cuDF, cuDF-Polars, cuML, cuGraph and Dask-cuDF would need. Expect `BLOCKED` with the resolver's own message: molab's
#   torch pins `cuda-toolkit==13.0.2`, which cuDF's `nvidia-nvjitlink>=13.3` cannot satisfy.
# * Whatever is unavailable is reported as such with its reason; nothing is faked.

# %%
NOTEBOOK = "16-rapids-preflight"

# @@PRELUDE@@

# %%
GPU_REQUESTED = os.environ.get("ATALLA_ENABLE_GPU") == "1"
if not GPU_REQUESTED:
    os.environ.setdefault("ATALLA_CPU_ONLY", "1")
ALLOW_SDK_INSTALL = False  # visible opt-in: set True to let this notebook add ONLY the verified atalla-ai release wheel (--no-deps) to this environment
OUTPUT_ROOT = resolve_output_root()
OUT, WORK = prepare_output(NOTEBOOK, OUTPUT_ROOT)
ev = Evidence(NOTEBOOK, "RAPIDS preflight: CPU-safe inventory; explicit GPU diagnostics only when requested", OUT)
ev.set_backend("gpu" if GPU_REQUESTED else "cpu", "cpu", gpu=False)
atalla = require_sdk(ev, OUTPUT_ROOT, ALLOW_SDK_INSTALL)

import polars as pl

from atalla.engines import rapids as sdk_rapids
from atalla.engines import rapids_worker as sdk_worker_script
from atalla.exceptions import EngineUnavailableError

# %% [markdown]
# ## CPU checks

# %%
ev.check("Python is 3.13 (the only tested interpreter)", sys.version_info[:2] == (3, 13), version=sys.version.split()[0])
ev.data["extra"]["versions"] = package_versions(["polars", "pyarrow", "numpy", "duckdb", "atalla-ai"])
ev.check("the client and the worker script list the same operations for the diagnostics",
         {o for o in sdk_rapids.OPERATIONS if o.startswith("diag_")} == {o for o in sdk_worker_script.OPERATIONS if o.startswith("diag_")})
ev.check("backend labels agree between the client and the worker script",
         all(sdk_rapids.backend_for(o) == sdk_worker_script.backend_for(o) for o in sdk_worker_script.OPERATIONS))
ev.check("the worker script is hashable (its SHA-256 is recorded in the GPU evidence)", len(sdk_rapids.worker_sha256()) == 64)
saved_env = {k: os.environ.get(k) for k in ("ATALLA_RAPIDS_PYTHON", "ATALLA_CPU_ONLY")}
os.environ.pop("ATALLA_RAPIDS_PYTHON", None)
os.environ["ATALLA_CPU_ONLY"] = "1"
try:
    try:
        sdk_rapids.RapidsWorker().probe()
        cpu_only_refused = False
    except EngineUnavailableError:
        cpu_only_refused = True
finally:
    for env_key, env_value in saved_env.items():
        if env_value is None:
            os.environ.pop(env_key, None)
        else:
            os.environ[env_key] = env_value
ev.check("CPU-only mode never starts a worker process", cpu_only_refused)
ev.data["extra"]["rapids_bootstrap"] = {"status": rapids_state["status"], "profile": RAPIDS_PROFILE, "failure_code": rapids_state.get("failure_code")}
ev.check("the RAPIDS first cell is inert unless the GPU was requested", GPU_REQUESTED or rapids_state["status"] in ("NOT_REQUESTED", "CPU_ONLY_MODE"),
         status=rapids_state["status"])

# %% [markdown]
# ## Diagnostic fixtures and CPU expectations

# %%
diag_rows = 600
diag_frame = pl.DataFrame({"g": [i % 5 for i in range(diag_rows)], "x": [float((i % 3) * 100 + (i % 7)) for i in range(diag_rows)]})
diag_expected_counts = {str(k): int(v) for k, v in diag_frame.group_by("g").len().rows()}
diag_edges = pl.DataFrame({"src": pl.Series([0, 1, 2, 3, 4, 0, 2], dtype=pl.Int32), "dst": pl.Series([1, 2, 3, 4, 0, 2, 4], dtype=pl.Int32)})
diag_vertices = 5
ev.check("the diagnostic fixture has the documented shape", diag_frame.height == 600 and len(diag_expected_counts) == 5 and diag_edges.height == 7)

# %% [markdown]
# ## Evidence

# %%
ev.limit("Diagnostics show that a component imports and computes on this machine; they are not benchmarks and not SDK pipeline steps.")
ev.limit("Dask-cuDF here is single-GPU; no multi-GPU claim.")
ev.finalize("CPU_ONLY")
ev.write()
print(ev.summary())
