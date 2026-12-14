# molab-native dependencies (notebooks 10-13, 16, 18)

**Status: designed and CPU-tested. No GPU execution of this design exists.** The evidence below comes from pip's resolver run as a dry run
against an *emulated* copy of molab's preinstalled package list (the 384-package `pip list` of 2026-12-13). It is not a molab run, and the
package index changes over time.

## Why the earlier attempt failed

The executed notebook 10 installed the SDK and RAPIDS wheels into `--target` folders. That split one environment into several:
`cudf` imported `numba.cuda` and found molab's numba 0.68 next to a separately installed numba-cuda; `cuml` could not find `libcuml.so`;
the unconstrained SDK install pulled polars 2.2.0, which cuDF-Polars (`polars<2.2`) rejects. Cupy, RMM and cuDF-Polars probes passed;
cuDF, Dask-cuDF, cuML and cuGraph failed (`GPU_NOT_RUN`, `GPU_VALIDATION_FAILED`).

## The real conflicts (not only the `--target` split)

molab ships polars 2.0.0, pyarrow 26.0.0, pandas 3.0.6, numpy 2.4.6, numba 0.68.0, torch 2.11.0 and CUDA 13.0 libraries. The SDK
(0.1.0a5) needs duckdb `>=1.5.6,<1.6`, polars `>=2.0`, pyarrow `>=24`, pydantic `>=2.11`, sqlglot `>=30,<31`, typer, PyYAML: **all already met**.
RAPIDS is the problem: 26.8 and 26.10 cap polars (`<1.43`, `<1.45`), 26.8 caps pyarrow `<24` and pandas `<3.0.4`; 26.12 fits polars but
needs numba `<0.65` (a downgrade) and `nvidia-nvjitlink>=13.4`. And **torch 2.11 pins `cuda-toolkit[...nvjitlink...]==13.0.2`, which pins
`nvidia-nvjitlink==13.0.88.*`**. pip does not check pins that arrive through an extra, so stock pip would silently upgrade nvJitLink to
13.5.79 and downgrade numba/llvmlite/nvcc, leaving torch's declared requirements broken (`pip check` would not necessarily say so).

## Design

The dependency step (`notebook_src/native_deps_canonical.py`) runs in the notebook's own interpreter after the SDK release is verified. It asks the SDK's
canonical engine (`atalla.compatibility.resolver.plan_profile`) for a FRESH plan against this exact environment: pip dry run, full requirement graph with
extras and markers, wheel tags, hashes, protected baseline. Only an `ACCEPT` plan can be installed, only with `ATALLA_ALLOW_GPU_INSTALL=1`, and only through
the SDK's guarded installer (`--no-deps --require-hashes --only-binary=:all:`, post-install check). A blocked plan reports `DEPENDENCY_BLOCKED` with the
resolver's reasons and installs nothing. No virtual environment, uv environment, `--target`, launcher, `main` function or library-path edit is used.
The earlier independent policy engine (`native_deps.py`) was removed on 2026-12-14. Notebook 09 keeps its historical isolated full-RAPIDS first cell as an
optional path; it is not a molab-native recommendation.

## Dry-run results (`evidence/dec15-resolver-evidence.json`)

| Tier | Requested | Result | Effect on preinstalled packages |
|---|---|---|---|
| cupy | `cupy-cuda13x` | **OK** | adds 1 package, changes none |
| cuvs | `cuvs-cu13==26.6.*` | **OK** (second round, once torch's nvJitLink pin is respected) | adds 7 (cuvs, libcuvs, libraft, librmm, pylibraft, rmm 26.6.0, rapids-logger), changes none |
| rmm (standalone) | `rmm-cu13` | OK | adds 3, changes none; not used by any notebook |
| cuDF | `cudf-cu13` | **BLOCKED** | no release resolves with torch's pins respected |
| cuDF-Polars | `cudf-polars-cu13` | **BLOCKED** | same |
| Dask-cuDF | `dask-cudf-cu13` | **BLOCKED** | same |
| cuML | `cuml-cu13` | **BLOCKED** | same |
| cuGraph | `cugraph-cu13` | **BLOCKED** | same |

Consequences: notebooks 10, 12, 13 and 18 use the SDK worker's **CuPy-only exact dedupe** (`dedupe_exact_cupy`, hash grouping with a
byte-for-byte check) and, in 10, Jaccard; 11 uses cuVS; `filter`, `profile`, `aggregate` and the cuDF diagnostics cannot run in the shared
molab environment and are reported as not run, with the reason, never faked. Notebook 09 keeps its historical isolated environment (venv),
the only place the full cuDF/cuML/cuGraph cross-check can run. Notebook 16 with `ATALLA_PREFLIGHT_ALL_TIERS=1` repeats the blocked-tier
dry runs inside a real session and checks that `pip freeze` did not change.

## What is not known

* Whether CuPy 14 / cuVS 26.6 run on the founder's GPU (sm_120, CUDA 13.2 driver) - never run.
* Whether the real CuPy executes the dedupe code the way the NumPy stand-in does in CPU tests.
* Whether molab's environment still matches the 2026-12-13 snapshot.

## If you want cuDF anyway

Use an isolated environment (notebook 09's design), accepting that it is a second environment; or wait for a RAPIDS release whose metadata
fits molab's pins (re-run the dry-run preflight: it is cheap and installs nothing).
