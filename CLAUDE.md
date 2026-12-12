# atalla-notebooks (public, Apache-2.0)

- Two formats. 00-08: immutable byte-for-byte copies of the 2026-12-12 molab export (00 and 07 are native
  marimo wrappers, the rest plain scripts); `NOTEBOOK_MANIFEST.json` pins their SHA-256. Never edit,
  regenerate or "fix" them. 09-15: marimo apps (2026-12-13 owner decision, replacing the plain scripts),
  generated from `notebook_src/` by `scripts/build_marimo_notebooks.py` (edit the source, rebuild, then
  `scripts/update_manifest.py`). The owner's raw RAPIDS script is the immutable reference `notebook_src/rapids_first_cell_reference.py` (its hash is pinned in tests); the active first cell is `rapids_bootstrap.py` (opt-in, hash-pinned install, only 09 and 13).
- `scripts/build_notebooks.py` is retired on purpose; do not revive it.
- 09-15: no two cells may define the same public name (the body must not reuse `name`, `result`, `key`,
  `base`, `env`, `root`, `python`, ...), no `SystemExit` (use `NotebookExit`), no `input()`, magics or shell
  escapes (tests enforce this). Tests/CI never start a GPU process: the bootstrap cell is inert without the opt-in and is tested with a fake subprocess.
  Only the bootstrap cell installs packages (only with ATALLA_ENABLE_GPU=1); the SDK install needs `ATALLA_ALLOW_INSTALL=1`.
- Test: `python3.13 -m pytest -q tests` with `atalla-ai` importable (CI installs the pin in
  `notebook_src/pins.json`). No GPU code runs in CI or on the laptop; the founder runs molab sessions.
- PASS is scoped. Never describe 08 as a GPU benchmark or 00-08 as all GPU-passing.
