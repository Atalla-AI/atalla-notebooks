# Notebook 31 run, 2026-12-30

Run as a script (all `# %%` cells in order) on the molab RTX PRO 6000 Blackwell session `ses-5223fdd1a7a4` with `atalla-ai 0.1.0a22` from PyPI,
against the resident Qwen3.5-27B-FP8 (`model_loads` stayed 1) and the 14 restored Notebook 30 objects.

Differences from the notebook as shipped: `CONNECT_STUDIO = False` (the relay was already connected with a connect code, so no approval link was needed);
launched detached through the pair helper, not pasted into the live notebook cells.

Result: execution `succeeded`, steps load 0.0013 s, by_region 0.1117 s, explain 2.4788 s. Measured revenue by region (cents): south 494888150, central 492205865,
east 480316961, north 479760581, west 471421242, (missing) 27328933. The model answer named south and quoted 494888150 from the evidence.
`same_execution` true (the Studio-visible execution id equals the run id).

`nb31-evidence.json` was fetched through the pair helper, whose output filter replaced long hex values (hashes) with `<redacted>`; counts, ids and timings are intact.
Label: GPU_RUN, synthetic data, one session; not a benchmark.
