# atalla-notebooks (public, Apache-2.0)

- Generated from `scripts/notebook_specs.py`; never hand-edit the notebooks.
- The founder runs GPU/molab sessions personally. Never automate molab.
- Local test: `python3.13 -m pytest tests` with marimo and atalla on PYTHONPATH.
- Pins `SDK_COMMIT` and `CUDA_COMMIT`; update them when those repos change.
