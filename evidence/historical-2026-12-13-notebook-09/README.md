# Historical evidence: founder's molab notebook 09 run (2026-12-13)

Copied unchanged. These are **historical inputs**, not reruns and not produced by the notebooks in this repository.

| File | SHA-256 | Holds |
| --- | --- | --- |
| 2277-85-EpAhs1tQ.zip | `61cd3718c807ad7de4f3f0936b44cef564fbcef54061141a393eebf8eb95de63` | evidence.json, profile-summary.json |
| 4187-85-B0ylDecD.zip | `cd4d1d1c7f84db501cb69166327cb015004a4cb0a595912c1c4d7a2aa508e945` | gpu-results.json, cpu-reference.json, atalla-cpu-evidence.json, profile-summary.json |

* Dataset (synthetic, not shipped): SHA-256 `4d36a061832a8ade696442355d1d26ed54906223b680edb70c674732805f8dd6`, 217 rows.
* SDK 0.1.0a1 at `da38f6dd77a49027ef78b1947887c57e5e31da5a` (commit-verified in the local-consistency sense, not artifact-authenticated).
* CPU report: PASS, 19/19 checks, 1 skipped. Standalone GPU report (`atalla.rapids-integration/1`): GPU_INTEGRATION_PASS, 26/26, on
  NVIDIA RTX PRO 6000 Blackwell Server Edition, compute capability 12.0, driver and runtime 13.2, Python 3.13.11,
  cudf-cu13 26.8.1, rmm-cu13 26.8.0, cudf-polars-cu13 26.8.1, dask-cudf-cu13 26.8.1, cuml-cu13 26.8.0, cugraph-cu13 26.8.0,
  cupy-cuda13x 14.1.1, polars 1.42.1, pyarrow 23.0.1, numpy 2.4.6 (the observed working subset - not a transitive lock).
* Scope: independent RAPIDS cross-checks of CPU-validated synthetic data. Not the SDK's GPU backend, not a benchmark, not cuVS.
  The evidence hashes detect corruption; they are not signatures.
