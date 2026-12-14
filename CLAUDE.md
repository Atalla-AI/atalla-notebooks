# atalla-notebooks (public, Apache-2.0)

- Two formats. 00-08: immutable byte-for-byte copies of the 2026-12-12 molab export (00 and 07 are native
  marimo wrappers, the rest plain scripts); `NOTEBOOK_MANIFEST.json` pins their SHA-256. Never edit,
  regenerate or "fix" them. 09-15: marimo apps (2026-12-13 owner decision, replacing the plain scripts),
  generated from `notebook_src/` by `scripts/build_marimo_notebooks.py` (edit the source, rebuild, then
  `scripts/update_manifest.py`). The owner's raw RAPIDS script is the immutable reference `notebook_src/rapids_first_cell_reference.py` (its hash is pinned in tests); the historical venv first cell `rapids_bootstrap.py` is retired (09 migrated 2026-12-15; the generator refuses a GPU notebook without a NATIVE_TIERS entry); 09-13, 16 and 18 use `native_deps_canonical.py` (after the SDK step; fresh `plan_profile`, install only an ACCEPT plan with `ATALLA_ALLOW_GPU_INSTALL=1` through `executor.install`, else `DEPENDENCY_BLOCKED`; no second policy engine). 23/24 share `gpu_validation.py`; only Atalla worker evidence may set gpu=true.
- `scripts/build_notebooks.py` is retired on purpose; do not revive it.
- 09-15: no two cells may define the same public name (the body must not reuse `name`, `result`, `key`,
  `base`, `env`, `root`, `python`, ...), no `SystemExit` (use `NotebookExit`), no `input()`, magics or shell
  escapes (tests enforce this). Tests/CI never start a GPU process: the bootstrap cell is inert without the opt-in and is tested with a fake subprocess.
  Only the dependency/bootstrap cell installs GPU packages (only with ATALLA_ENABLE_GPU=1); the SDK install (`pip install --no-deps`, in place) needs `ATALLA_ALLOW_INSTALL=1`. Never add cuDF-class packages to the native tiers: they conflict with molab's torch pins (docs/MOLAB_NATIVE_DEPENDENCIES.md).
- Test: `python3.13 -m pytest -q tests` with `atalla-ai` importable (CI installs the pin in
  `notebook_src/pins.json`). No GPU code runs in CI or on the laptop; the founder runs molab sessions.
- PASS is scoped. Never describe 08 as a GPU benchmark or 00-08 as all GPU-passing.
