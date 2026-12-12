# atalla-notebooks (public, Apache-2.0)

- Two formats. 00-08: immutable byte-for-byte copies of the 2026-12-12 molab export (00 and 07 are native
  marimo wrappers, the rest plain scripts); `NOTEBOOK_MANIFEST.json` pins their SHA-256. Never edit,
  regenerate or "fix" them. 09-15: plain Python 3.13, generated from `notebook_src/` by
  `scripts/build_plain_notebooks.py` (edit the source, rebuild, then `scripts/update_manifest.py`).
- `scripts/build_notebooks.py` is retired on purpose; do not revive it.
- 09-15 must stay free of `main`, `__main__` guards, marimo, widgets, `input()`, magics and shell escapes
  (tests enforce this). Never install packages at import; installs need `ATALLA_ALLOW_INSTALL=1`.
- Test: `python3.13 -m pytest -q tests` with `atalla-ai` importable (CI installs the pin in
  `notebook_src/pins.json`). No GPU code runs in CI or on the laptop; the founder runs molab sessions.
- PASS is scoped. Never describe 08 as a GPU benchmark or 00-08 as all GPU-passing.
