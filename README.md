# atalla-notebooks

Sixteen numbered notebooks for validating and using [Atalla](https://github.com/Atalla-AI/atalla).
They come in **two formats**; the numbering does not tell you which.

| Range | Format | Source of truth | May be edited? |
| --- | --- | --- | --- |
| 00–08 | historical molab validation notebooks, copied **byte for byte** from the 2026-12-12 molab export. 00 and 07 are native `marimo.App` wrappers; 01–06 and 08 are plain scripts. | the files themselves, pinned by SHA-256 in `NOTEBOOK_MANIFEST.json` | **No.** A test fails if a byte changes. |
| 09–15 | marimo apps (Python 3.13): title, imports, [opt-in RAPIDS first cell in 09 and 13], Atalla checks, [GPU stage in 09], evidence download, status gate | `notebook_src/` (shared prelude + one body each + `rapids_first_cell.py`), composed by `scripts/build_marimo_notebooks.py` | edit `notebook_src/`, rebuild |

Not all sixteen are GUI notebooks and not all are GUI-free. `scripts/build_notebooks.py` (which once rewrote
everything as marimo apps) is retired.

## What each notebook validated, and what it did not

"Historical" is the status recorded in the molab export; "new" is what the laptop test suite checks.
Historical statuses are evidence of one session each, not guarantees.

| # | Notebook | Historical status (2026-12-12 molab) | Notes |
| --- | --- | --- | --- |
| 00 | environment inventory | RECORDED | |
| 01 | Python dependency preflight | PASS | |
| 02 | RAPIDS installation validation | ATTENTION | a later run: `cudaErrorInsufficientDriver` (CUDA 13.5 runtime pulled in by RAPIDS 26.08 vs a 13.2 driver) |
| 03 | DuckDB and Hugging Face | PASS | |
| 04 | Sirius | BLOCKED_IO_URING | molab platform limitation; experimental, non-blocking, not bypassed |
| 05 | sm_120 compiler preflight | PASS | nvcc 13.4 built and ran an sm_120 kernel |
| 06 | sm_120 build and smoke | SMOKE_PASSED | library sha256 `f7ca0480…`; reports `release_status UNVALIDATED` |
| 07 | sm_120 correctness | PASS (12 passed, 0 skipped) | tested a *different* library (`7f6af5a9…`) than 06 built; reports `UNVALIDATED` |
| 08 | DuckDB/Polars/cuDF benchmark | MEASURED | **CPU only**: `cudf` is null and that session had no GPU |
| 09–15 | rewritten | — | see below |

## Notebooks 09–15 (marimo)

```
marimo edit 09-data-profiling-and-quality.py                  # molab or a GPU machine: runs every cell
python3.13 scripts/run_notebooks.py --output-dir atalla-output  # laptop/CI: Atalla cells only, 09..15 in order
```

| # | What it does | Default status |
| --- | --- | --- |
| 09 | real `atalla.quality.assess.assess` on synthetic tickets, cross-checked with Polars, DuckDB and pure Python; read-only check | PASS |
| 10 | exact dedup (NaN, -0.0, null, Unicode) and lexical MinHash near-dup vs independent references; PII candidates (positive, negative, documented limits) | PASS |
| 11 | NumPy cosine top-k reference; cuVS only with `ATALLA_ENABLE_GPU=1`, in a subprocess, with real search and comparison | CPU_ONLY |
| 12 | SFT/chat JSONL, leakage-aware split and RAG chunks, with round-trip, determinism and provenance checks (no training) | PASS |
| 13 | load → profile → dedup → normalize → PII → validate → Parquet/JSONL → manifest → independent re-hash and tamper tests | CPU_ONLY |
| 14 | Firebase **metadata** registration payload from 13's hand-off; `EMULATOR_VALIDATED` only against a local emulator | PAYLOAD_READY |
| 15 | consolidates evidence you supply; conservative gates; `GPU_TESTED` only when every GPU gate passed | PASS (self-tests); verdict in the report |

A notebook can be `DEPENDENCY_BLOCKED`, `GPU_UNAVAILABLE`, `FAILED`, … and says so; `PASS` is always scoped
to the checks listed in its evidence.

### Cells, the GPU first cell and lost output

* Every notebook: title, imports (the founder's import block, verbatim from `notebook_src/rapids_first_cell_reference.py`),
  the Atalla checks, an evidence cell with **download buttons** and a status gate. Notebooks 09 and 13 additionally carry the
  **RAPIDS first cell** (`notebook_src/rapids_bootstrap.py`) directly after the imports; 09 also has a GPU stage cell.
  10, 11, 12, 14 and 15 start no GPU process and install nothing (10/11/12 GPU phases are not implemented yet).
* The first cell is **opt-in**: set `ATALLA_ENABLE_GPU=1` (or `ATALLA_ENGINE=gpu`) once, before opening the notebook. It never runs
  with `ATALLA_CPU_ONLY=1`. It checks `nvidia-smi`, builds a venv in the system temp folder, turns the pip dry-run report into a
  hash-pinned requirements file and installs exactly that, runs the founder's seven probes, and exposes `rapids_python`.
  Differences from the founder's reference script are listed at the top of the cell. The resolution and the freeze describe **that
  session only** - they are not a lock for other sessions. Cuvs is not part of it.
* Notebook 09's GPU stage runs the founder's validated cuDF/CuPy/RMM/cuDF-Polars/Dask-cuDF/cuML/cuGraph cross-check (embedded as
  `notebook_src/gpu_stage_09_child.py`) in `rapids_python`, links it to the CPU evidence by dataset SHA-256, CPU evidence hash, SDK pin and
  child hash, and then runs the SDK's RAPIDS worker (`atalla-ai >= 0.1.0a3`) for `dedupe_exact` and `filter` against the same pipeline on the
  CPU. Evidence: `rapids-integration/rapids-integration.json` (`atalla.rapids-integration/2`; the founder's /1 files remain valid history).
* Marimo output disappears with the session; download the ZIPs from the last cell. Notebooks 14 and 15 read earlier notebooks' evidence
  from `ATALLA_OUTPUT_DIR`: run 09-15 in one session or give 15 `ATALLA_EVIDENCE_PATHS`.
* `scripts/run_notebooks.py` and the tests run the cells without the marimo UI; the bootstrap cell is inert there, and the launcher
  refuses to run it when a GPU is requested and allowed.

### SDK dependency (the notebook-09 failure, fixed)

The earlier notebook 09 skipped installing the SDK and then crashed with `ModuleNotFoundError: atalla`.
Now every SDK notebook first verifies that the importable `atalla` is the `atalla-ai` distribution with the
expected API. If not, it writes `DEPENDENCY_BLOCKED` evidence, prints a reproducible command and stops (exit status 2 under `run_notebooks.py`). **Nothing is installed unless you set `ATALLA_ALLOW_INSTALL=1`**, which installs the pinned commit
(`da38f6dd77a49027ef78b1947887c57e5e31da5a`, override with `ATALLA_SDK_REF=<40-hex>`) with `pip --target` into `<output>/_sdk/`; never the
system Python.

    python3.13 -m pip install --target ./sdk "atalla-ai @ git+https://github.com/Atalla-AI/atalla@da38f6dd77a49027ef78b1947887c57e5e31da5a"
    PYTHONPATH=./sdk python3.13 09-data-profiling-and-quality.py

### Configuration

| Variable | Meaning |
| --- | --- |
| `ATALLA_OUTPUT_DIR` | where `<notebook>/evidence.json`, `<notebook>-evidence.zip` and exports go (default `./atalla-output`) |
| `ATALLA_ALLOW_INSTALL=1`, `ATALLA_SDK_REF` | opt-in pinned SDK install. `ATALLA_SDK_REF` must be exactly 40 hex characters; anything else is refused (`SDK_REF_INVALID`) before the SDK is accepted or pip runs. A set override also requires the installed SDK to be a VCS install of that exact commit |
| `ATALLA_STRICT_PROVENANCE=1` | require a commit-verified SDK even without an override |
| `ATALLA_REQUIRE_SDK=1` | tests only: a missing SDK fails the positive tests instead of skipping them (CI sets it) |
| `ATALLA_ENGINE=gpu` (13), `ATALLA_ENABLE_GPU=1` (11) | explicit GPU phases, molab only |
| `ATALLA_HANDOFF_PATH`, `ATALLA_WORKSPACE_ID` (14); `ATALLA_FIREBASE_*` | registration payload and optional loopback emulator |
| `ATALLA_EVIDENCE_PATHS`, `ATALLA_EXPECTED_SDK_COMMIT`, `ATALLA_EXPECTED_CUDA_COMMIT`, `ATALLA_NATIVE_PROVENANCE` (15) | evidence inputs and identity pins |

Evidence is sanitized (tokens, URLs, UUIDs, e-mails, home paths, IPs removed; dataset files are listed by hash
only). Full tracebacks stay in `<output>/<notebook>/private/`, which is never zipped.

## Tests

    python3.13 -m pytest -q tests          # needs pytest; SDK-dependent tests skip without atalla-ai

00–08 are checked byte-for-byte; 09–15 are checked statically and executed in fresh interpreters. Nothing
here runs a GPU operation or installs a package. `marimo check` is not used on 09–15 (wrong format).

## molab

Follow the [molab restrictions](https://marimo.io/pages/molab/restrictions): interactive use only; no remote
control, tunnels, services or unattended jobs. Paste a notebook, run it yourself, download the evidence.
Native binaries are tracked in [atalla-cuda](https://github.com/Atalla-AI/atalla-cuda) and are experimental.

## How the SDK is verified (09-13)

Before any SDK code runs, the notebook locates `atalla` without importing it, matches that file against the installed
`atalla-ai` distribution's `RECORD` (path and file hashes), and only then imports it and checks the real API and version.
Failures stop with exit code 2, status `DEPENDENCY_BLOCKED`, and one stable code: `SDK_NOT_IMPORTABLE`,
`SDK_METADATA_MISSING`, `SDK_SHADOWED`, `SDK_IMPORT_FAILED`, `SDK_API_MISMATCH`, `SDK_VERSION_MISMATCH`,
`SDK_REF_INVALID`, `SDK_PROVENANCE_MISMATCH`, `SDK_PROVENANCE_UNKNOWN`, `SDK_INSTALL_FAILED`.
Evidence records `sdk.provenance` levels (`api_compatible`, `version_verified`, `origin_verified`, `record_verified`,
`commit_verified`, `artifact_verified`). A wheel runs in compatibility mode but is **never** `commit_verified`;
`artifact_verified` is always false because no approved build record exists. These checks show local consistency,
not authenticity. Notebook 15 reports `SDK_PROVENANCE_VERIFIED` or `SDK_PROVENANCE_UNVERIFIED` separately from
`CPU_ALPHA_READY`; evidence that predates this field counts as unverified. Editable installs are not supported.
