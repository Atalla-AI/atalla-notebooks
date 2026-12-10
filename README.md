# atalla-notebooks

Sixteen self-contained [marimo](https://docs.marimo.io/) notebooks for validating
and using [Atalla](https://github.com/Atalla-AI/atalla). Each probes the session
it runs in, does nothing until you press a button, and offers a sanitized
evidence zip.

    marimo edit 09-data-profiling-and-quality.py

| # | Notebook | Needs | Verified headlessly on CPU |
| --- | --- | --- | --- |
| 00 | environment inventory | – | yes |
| 01 | dependency preflight | – | format only |
| 02 | RAPIDS installation validation | GPU | format only |
| 03 | DuckDB and Hugging Face | – | format only |
| 04 | Sirius | GPU CC ≥ 7.5, io_uring | format only |
| 05 | sm_120 compiler preflight | CC 12.0, nvcc | format only |
| 06 | sm_120 build and smoke | CC 12.0, nvcc, CuPy | format only |
| 07 | sm_120 correctness | CC 12.0, nvcc, CuPy, pytest | format only |
| 08 | DuckDB/Polars/cuDF benchmark | cuDF optional | yes (CPU engines) |
| 09–10 | profiling, dedup and privacy | Atalla | yes |
| 11 | embedding similarity and cuVS | cuVS optional | yes (NumPy path) |
| 12–13 | training data, SDK end to end | Atalla | yes |
| 14–15 | artifact registration, release evidence | – | yes |

**No GPU result exists yet.** Nothing here is evidence of GPU correctness or speed
until you run it and keep the exported zip.

## molab

Follow the [molab restrictions](https://marimo.io/pages/molab/restrictions):
interactive use only; no remote control, tunnels, services or unattended jobs.
Upload one notebook, press the buttons yourself, download the evidence.

Edit `scripts/notebook_specs.py`, not the generated files, then regenerate:
`cd scripts && python3.13 notebook_specs.py`.
