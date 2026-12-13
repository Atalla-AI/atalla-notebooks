# %% [markdown]
# # 18 - SDK operation benchmark (CPU always; GPU worker only when requested)
#
# A **measurement**, not a verdict. It times three SDK operations on synthetic data: `filter`, `dedupe_exact` and
# `aggregate`.
#
# * CPU: Polars, one warm-up plus `ATALLA_BENCH_REPS` timed runs (default 5), median and p95.
# * GPU (`ATALLA_ENABLE_GPU=1`, molab only): `dedupe_exact` on CuPy through the SDK RAPIDS worker (filter and aggregate need cuDF, which cannot be
#   added to molab's environment, so they are listed as not run). Every timed run is
#   **end to end** - interpreter start, Parquet write and read, the GPU work with a device synchronization, the result
#   Parquet and the hash checks - because that is what a pipeline pays. The worker's own reported seconds are kept
#   separately. A GPU result only counts when it equals the CPU result.
# * The notebook never writes "faster" or "slower": it records numbers, row counts and the environment. Small inputs
#   will usually favor the CPU because of the fixed start-up and transfer costs.
# * Rows: `ATALLA_BENCH_ROWS` (default 200000, at most 2000000).

# %%
NOTEBOOK = "18-gpu-benchmark"

# @@PRELUDE@@

# %%
GPU_REQUESTED = os.environ.get("ATALLA_ENABLE_GPU") == "1"
if not GPU_REQUESTED:
    os.environ.setdefault("ATALLA_CPU_ONLY", "1")
ALLOW_SDK_INSTALL = False  # visible opt-in: set True to let this notebook add ONLY the verified atalla-ai release wheel (--no-deps) to this environment
OUTPUT_ROOT = resolve_output_root()
OUT, WORK = prepare_output(NOTEBOOK, OUTPUT_ROOT)
ev = Evidence(NOTEBOOK, "operation timings: CPU reference always; GPU worker end to end only when requested", OUT)
ev.set_backend("gpu" if GPU_REQUESTED else "cpu", "cpu", gpu=False)
atalla = require_sdk(ev, OUTPUT_ROOT, ALLOW_SDK_INSTALL)

import random
import statistics
import time

import polars as pl

from atalla.transforms import tabular

BENCH_ROWS = max(1000, min(int(os.environ.get("ATALLA_BENCH_ROWS", "200000")), 2_000_000))
BENCH_REPS = max(3, min(int(os.environ.get("ATALLA_BENCH_REPS", "5")), 20))

# %% [markdown]
# ## Synthetic data

# %%
bench_generator = random.Random(20261214)
bench_frame = pl.DataFrame({
    "key": [bench_generator.randint(0, BENCH_ROWS // 4) for _ in range(BENCH_ROWS)],
    "grp": [bench_generator.randint(0, 99) for _ in range(BENCH_ROWS)],
    "value": [bench_generator.randint(-1000, 1000) for _ in range(BENCH_ROWS)],
})
ev.data["extra"]["bench"] = {"rows": BENCH_ROWS, "reps": BENCH_REPS, "columns": bench_frame.columns,
                             "dtypes": {k: str(v) for k, v in bench_frame.schema.items()}}
BENCH_AGGREGATIONS = [{"function": "count"}, {"function": "sum", "column": "value"}, {"function": "max", "column": "value"}]


def timed(function):
    """Warm-up once, then BENCH_REPS timed runs. Returns (last result, seconds list)."""
    function()
    seconds, result = [], None
    for _ in range(BENCH_REPS):
        started = time.perf_counter()
        result = function()
        seconds.append(time.perf_counter() - started)
    return result, seconds


def summarize(seconds):
    ordered = sorted(seconds)
    return {"median_s": statistics.median(ordered), "p95_s": ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))],
            "min_s": ordered[0], "runs": len(ordered)}


# %% [markdown]
# ## CPU reference timings

# %%
cpu_results, cpu_timings = {}, {}
for operation_name, cpu_call in {
    "filter": lambda: tabular.filter_rows(bench_frame, "value", "gt", 0),
    "dedupe_exact": lambda: tabular.dedupe_exact(bench_frame, ["key"]),
    "aggregate": lambda: tabular.aggregate(bench_frame, ["grp"], BENCH_AGGREGATIONS),
}.items():
    cpu_results[operation_name], runs = timed(cpu_call)
    cpu_timings[operation_name] = summarize(runs)
ev.check("filter keeps exactly the rows with value > 0 and rejects the rest",
         cpu_results["filter"][0].height == sum(1 for v in bench_frame["value"].to_list() if v > 0)
         and cpu_results["filter"][0].height + cpu_results["filter"][1].height == BENCH_ROWS)
kept, dropped = cpu_results["dedupe_exact"]
ev.check("dedupe_exact keeps one row per key and accounts for every row",
         kept.height == len(set(bench_frame["key"].to_list())) and kept.height + dropped.height == BENCH_ROWS)
ev.check("aggregate counts add up to the input rows and groups equal the distinct values",
         int(cpu_results["aggregate"]["count"].sum()) == BENCH_ROWS and cpu_results["aggregate"].height == bench_frame["grp"].n_unique())
ev.data["extra"]["cpu_timings"] = cpu_timings
print({k: round(v["median_s"], 4) for k, v in cpu_timings.items()})

# %% [markdown]
# ## Evidence

# %%
ev.limit("Synthetic integer data on one machine and one session; timings include no warm cache guarantees and prove no general speedup.")
ev.limit("The CPU numbers are Polars on whatever CPU this session has; the GPU numbers (separate stage) include process start and Parquet transfers.")
ev.finalize("CPU_ONLY")
ev.write()
print(ev.summary())
