# What is tracked and what is not

- Every marimo notebook script is tracked: `00-35`, `series2_apps/`, `paste/`, `molab-live/`, `founder/` and the historical copies under `archive/`
  (`archive/INDEX.tsv` lists their hashes). Nothing that is a notebook is ignored.
- Ignored on purpose: `__marimo__/session/*.json` (marimo's local run cache with cell outputs: not a notebook, regenerated on every run; decision
  2026-12-30: keep ignored unless the owner asks otherwise), `__pycache__/`, `.pytest_cache/`, data files (`*.csv`, `*.parquet`, `*.jsonl`, `*.zip`) and `.env`.
- `archive/evidence/2026-12-14/originals-live-nb21/21-molab-dependency-plan.ipynb` (2.4 MB) is large because one cell stored a 2.2 MB output. It is kept
  on purpose (the owner asked for all notebooks to be uploaded); it was scanned for tokens, e-mail addresses and sandbox ids and none were found.
  The workspace scanner warns about files over 2 MB; this one is the known exception. Its `.py` twin is next to it.
