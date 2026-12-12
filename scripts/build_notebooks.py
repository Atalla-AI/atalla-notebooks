"""RETIRED. This generator used to rewrite all sixteen notebooks as GUI-style native marimo apps.

Why it was retired (2026-12-12):
* Notebooks 00-08 are immutable copies of the molab-exported 2026-12-12 sources (some are plain
  scripts, 00 and 07 are native marimo wrappers). Regenerating them would destroy the historical
  record that NOTEBOOK_MANIFEST.json pins by SHA-256.
* Notebooks 09-15 are marimo apps (imports, RAPIDS, Atalla, evidence and gate cells). They are composed by
  scripts/build_marimo_notebooks.py from notebook_src/.

Use `python3.13 scripts/build_marimo_notebooks.py` for 09-15. Nothing generates 00-08.
"""

import sys

if __name__ == "__main__":
    sys.exit(__doc__ + "\nRefusing to run: see scripts/build_marimo_notebooks.py.")
