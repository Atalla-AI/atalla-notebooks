# atalla-notebooks

Sixteen numbered notebooks for validating and using [Atalla](https://github.com/Atalla-AI/atalla).
They come in **two formats**; the numbering does not tell you which.

| Range | Format | Source of truth | May be edited? |
| --- | --- | --- | --- |
| 00–08 | historical molab validation notebooks, copied **byte for byte** from the 2026-12-12 molab export. 00 and 07 are native `marimo.App` wrappers; 01–06 and 08 are plain scripts. | the files themselves, pinned by SHA-256 in `NOTEBOOK_MANIFEST.json` | **No.** A test fails if a byte changes. |
| 09–15 | marimo apps (Python 3.13): title, imports, [opt-in dependency cell in 10-13, 16, 18; isolated RAPIDS first cell in 09], Atalla checks, [GPU stage in 09], evidence download, status gate | `notebook_src/` (shared prelude + one body each + `rapids_first_cell.py`), composed by `scripts/build_marimo_notebooks.py` | edit `notebook_src/`, rebuild |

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

### Cells, the GPU dependency cell and lost output

* Every notebook: title, imports (the founder's import block, verbatim from `notebook_src/rapids_first_cell_reference.py`),
  the Atalla checks, an evidence cell with **download buttons** and a status gate.
* **Notebooks 10, 11, 12, 13, 16 and 18 carry the molab-native dependency step** (`notebook_src/native_deps_canonical.py`), which runs right after the release-verified SDK step and uses the SDK's own resolver and guarded installer (no second policy engine).
  It is an ordinary Python cell: no virtual environment, no uv environment, no `--target` folder, no custom launcher, no library-path edits.
  It is **opt-in** (`ATALLA_ENABLE_GPU=1`; installing an ACCEPT plan additionally needs `ATALLA_ALLOW_GPU_INSTALL=1`) and never runs with `ATALLA_CPU_ONLY=1`. Notebooks 23 and 24 are the focused CuPy and cuVS validations; run them first.
  1. It reads what molab preinstalled and **reuses** every requested package that is already installed.
  2. For the rest it asks pip's own resolver (`pip install --dry-run --report`) what is needed.
  3. It **verifies that plan against the declared requirements of everything that stays installed**, including pins that arrive through
     extras (torch pins `cuda-toolkit==13.0.2`, whose `nvjitlink` extra pins `nvidia-nvjitlink==13.0.88.*`; pip does not check that chain).
     A violated requirement becomes a constraint and pip resolves again; if no plan keeps everything, the cell reports
     `DEPENDENCY_BLOCKED` with the resolver's message and installs **nothing**.
  4. It installs exactly the verified plan (`--no-deps --require-hashes --only-binary=:all:`, hashes from the resolver report, index hosts
     allow-listed), compares `pip check` before and after, and probes in a fresh process (this kernel never imports a GPU library).
  What it can install (checked in a dry run against the molab snapshot of 2026-12-13): **CuPy** (adds only `cupy-cuda13x`) and **cuVS 26.6**
  (adds seven packages). It cannot install cuDF, cuDF-Polars, Dask-cuDF, cuML or cuGraph without breaking molab's declared pins - see
  [docs/MOLAB_NATIVE_DEPENDENCIES.md](docs/MOLAB_NATIVE_DEPENDENCIES.md). Those are reported, not forced.
  GPU work then runs in a fresh worker process of the SDK in the same environment (`ATALLA_RAPIDS_PYTHON=current`).
  Recovery needs no switch: an installed package is reused, so re-running only repeats the probes.
* **Notebook 09 keeps its historical isolated-environment first cell** (`notebook_src/rapids_bootstrap.py`: venv in the system temp folder,
  hash-pinned cuDF stack, the founder's seven probes). It is the only place the full cuDF/cuML/cuGraph cross-check can run, and it is not part
  of the molab-native design. Notebook 09's GPU stage runs the founder's validated cross-check (`notebook_src/gpu_stage_09_child.py`)
  in that interpreter and then the SDK worker's cuDF `dedupe_exact` and `filter`.
* GPU stages of 10-13, 16 and 18 write `rapids-integration/rapids-integration.json` (`atalla.rapids-integration/2`); operations name the
  backend that actually ran (`cupy-gpu`, `cuvs-gpu`), what could not run is listed under `not_run` with a reason, and nothing is a pass without a
  GPU result equal to the CPU result. No GPU run of any of this has been recorded yet.
* Marimo output disappears with the session; download the ZIPs from the last cell. Notebooks 14 and 15 read earlier notebooks' evidence
  from `ATALLA_OUTPUT_DIR`: run 09-15 in one session or give 15 `ATALLA_EVIDENCE_PATHS`.
* `scripts/run_notebooks.py` and the tests run the cells without the marimo UI; the dependency cell is inert there.

### SDK dependency

Every SDK notebook first verifies that the importable `atalla` is the `atalla-ai` distribution with the expected API. If not, it writes
`DEPENDENCY_BLOCKED` evidence, prints a reproducible command and stops (exit status 2 under `run_notebooks.py`). **Nothing is installed unless
you set `ATALLA_ALLOW_INSTALL=1`**, which runs `pip install --no-deps` of the pinned commit (`notebook_src/pins.json`; override with
`ATALLA_SDK_REF=<40-hex>`) into the notebook's own environment - no target folder - and then checks that every requirement of the SDK is
already met by the installed packages (molab's preinstalled polars, pyarrow, duckdb, pydantic, sqlglot, typer and PyYAML meet them). Unmet
requirements are reported as `SDK_REQUIREMENTS_UNMET`, not installed behind your back.

    python3.13 -m pip install --no-deps "atalla-ai @ git+https://github.com/Atalla-AI/atalla@<pinned commit>"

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

## Notebooks 20–22: environment inventory, dependency plans, drift (CPU, read-only)

Two formats of each, generated from the same `notebook_src/NN-*.body.py`: **ordinary `# %%` cell scripts in `paste/`** (paste each block into a molab
cell, or run top to bottom) and **import-only native marimo apps** in the repository root (no `main`, guard or `app.run`).

| Notebook | Needs | Does | Does not |
|---|---|---|---|
| `20-molab-environment-inventory` | nothing (standard library) | snapshot of every installed distribution with `Requires-Dist`, `Provides-Extra`, wheel tags, `RECORD` digest; ABI, platform, `pip`/`marimo`, `pip check`, `nvidia-smi` facts, CuPy driver/runtime API numbers if CuPy exists; three fingerprints (`versions`, `metadata`, `environment`); evidence ZIP | install anything; say what *works* |
| `21-molab-dependency-plan` | the SDK (`ATALLA_ALLOW_INSTALL=1` once) | `pip install --dry-run --report` per profile with every installed package pinned, checked by `atalla.compatibility`; blocked plans show the dependency chain | install anything; promote a profile; prove GPU compatibility |
| `22-molab-compatibility-drift` | the SDK | diff of two snapshots incl. metadata changes at an unchanged version; re-evaluates saved plans against the newer snapshot; always runs a labelled **synthetic** self-test | observe molab between your snapshots |

Environment variables: `ATALLA_PROFILES`, `ATALLA_PLAN_NETWORK=0`, `ATALLA_NVIDIA_INDEX=1`, `ATALLA_SNAPSHOT` (21); `ATALLA_SNAPSHOT_A`, `ATALLA_SNAPSHOT_B`,
`ATALLA_PLANS_A` (22). An `ACCEPT` plan means *metadata-compatible with that exact environment now*; it is not GPU validation. Notebooks 09–19 keep the
`if __name__ == "__main__"` guard (existing headless tooling); notebook 09 still carries the historical venv first cell and is **not yet** rewritten to the
molab-native profile.

## Tests

    python3.13 -m pytest -q tests          # needs pytest; SDK-dependent tests skip without atalla-ai

The SDK tests need exactly the pinned SDK (`notebook_src/pins.json`, currently 0.1.0a22) and no other copy of it. A second `atalla-ai` anywhere on the
path (for example a user-site install in `~/.local/lib/python3.13/site-packages`) is reported as `SDK_DUPLICATE_DISTRIBUTIONS` and makes about 30 tests
fail. Run them with the user site switched off and the pinned wheel installed:

    PYTHONNOUSERSITE=1 PYTHONPATH=<folder with the pinned atalla-ai installed via pip --target> python3.13 -m pytest -q tests

(`pip list | grep atalla` shows a stray copy.) CI installs the pinned wheel into a clean runner, so it is not affected.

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

## 26 - public PyPI to Studio

`26-pypi-to-studio-cloud-e2e.py` installs `atalla==0.1.0a18` from pypi.org in a molab RTX PRO 6000 sandbox, builds a synthetic support and
sales project (SDK pipelines on CPU engines; cuDF, cuML and cuVS on the GPU, checked against plain Python), runs Qwen3.5-4B on the Atalla
vLLM build and connects Atalla Studio. It was run on 2026-12-19; nothing runs until its button is pressed.

## 27 - persistent GPU workspace

`27-persistent-gpu-data-engineering-assistant.py` keeps datasets, a classifier, a vector index and Qwen3.5-4B resident on a molab RTX PRO 6000
between requests (`atalla.session`). Before running it, install the SDK into the notebook (`python -m pip install --no-deps atalla==0.1.0a20
atalla-ai==0.1.0a20`) on a sandbox that has the Atalla vLLM build (see Notebook 26) and a READY RAPIDS overlay. The model loads from a button;
rerunning cells reuses the session; nothing is unloaded except by the explicit shutdown cell. Edit `notebook_src/persistent_workspace_cells.py`
(plain `# %%` cells, usable on their own) and rebuild with `scripts/build_persistent_notebook.py`. It was run with the released wheel on 2026-12-19.

## Notebook 28: RAPIDS, Atalla AI and Qwen on one GPU, explained in Studio

`28-rapids-qwen-studio-gpu-workspace.py` is a flat script of `# %%` cells (no `main()`): paste each block into its own molab cell.
It needs molab Python 3.13, an RTX PRO 6000, `atalla==0.1.0a20`, a trusted RAPIDS overlay and the Atalla SM120 vLLM build.
It keeps the synthetic data, a cuML classifier, cuVS indexes and Qwen3.5-4B resident, records the measured operations in a GPU table and
index, and lets Atalla Studio's **GPU workspace → Ask** answer from them. Studio connect needs your own connect code.

`archive/` (local only, not in git) holds marimo notebooks gathered from the rest of the workspace; `archive/INDEX.tsv` maps each
original path and SHA-256 to the copy that was kept.
