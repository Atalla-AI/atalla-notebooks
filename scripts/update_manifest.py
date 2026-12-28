"""Regenerate NOTEBOOK_MANIFEST.json (hashes are computed, the descriptive fields live below).

    python3.13 scripts/update_manifest.py            # rewrite
    python3.13 scripts/update_manifest.py --check    # exit 1 when the checked-in file is stale

Notebooks 00-08 are verified against their recorded hashes and are never rewritten.
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ARCHIVE_SHA256 = "aad08abc9113f9dcd054a1f59c845952451e7fd68ea9bc273486d9bbc253cfa0"
SDK_PIN = json.loads((ROOT / "notebook_src" / "pins.json").read_text())["SDK_PIN"]

LEGACY = {
    "00-environment-inventory": ("native-marimo-wrapper", "cpu", "RECORDED", "Environment inventory only."),
    "01-python-dependency-preflight": ("plain-script", "cpu", "PASS", "Mentions marimo in text only."),
    "02-rapids-installation-validation": ("plain-script", "gpu", "ATTENTION",
                                          "RAPIDS 26.08 install; a later run hit cudaErrorInsufficientDriver (CUDA runtime newer than the driver)."),
    "03-duckdb-huggingface-validation": ("plain-script", "cpu", "PASS", ""),
    "04-sirius-gpu-validation": ("plain-script", "gpu", "BLOCKED_IO_URING",
                                 "molab platform limitation; experimental and non-blocking. Not bypassed."),
    "05-native-sm120-compiler-preflight": ("plain-script", "gpu", "PASS", "nvcc 13.4 compiled and ran an sm_120 kernel."),
    "06-native-sm120-build-and-smoke": ("plain-script", "gpu", "SMOKE_PASSED",
                                        "Built atalla-cuda 9dc8023; library sha256 f7ca0480... Reports release_status UNVALIDATED."),
    "07-native-sm120-correctness": ("native-marimo-wrapper", "gpu", "PASS",
                                    "12 passed, 0 failed, 0 skipped (cpu+gpu interpreters). Tested library sha256 7f6af5a9... differs from 06. "
                                    "Reports release_status UNVALIDATED (mixed-process library-cache behavior not fixed)."),
    "08-duckdb-polars-cudf-benchmark": ("plain-script", "cpu", "MEASURED",
                                        "CPU-only benchmark: cudf is null and the session had no GPU. Not a GPU benchmark pass."),
}
PLAIN = {
    "09-data-profiling-and-quality": ("cpu+optional-gpu", "CPU PASS expected; GPU stage status only from a molab run", "assess() on synthetic tickets vs Polars/DuckDB; 26 standalone RAPIDS checks plus SDK worker dispatch, never run on a GPU yet"),
    "10-deduplication-and-privacy": ("cpu+optional-gpu", "CPU PASS expected; GPU stage status only from a molab run", "exact/near dedup and PII candidates vs references; GPU exact dedupe and CuPy Jaccard never run on a GPU yet"),
    "11-embedding-similarity-and-cuvs": ("cpu+optional-gpu", "CPU_ONLY expected; cuVS evidence only from a molab run", "cuVS (isolated interpreter via the SDK worker) never run on a GPU yet"),
    "12-ai-training-dataset-preparation": ("cpu+optional-gpu", "CPU PASS expected; GPU stage status only from a molab run", "SFT/chat JSONL, split, RAG chunks; optional GPU exact dedupe never run on a GPU yet"),
    "13-atalla-sdk-end-to-end": ("cpu+optional-gpu", "CPU_ONLY expected; GPU_VALIDATED only from a molab run with ATALLA_ENGINE=gpu", "cuDF phase never run on a GPU yet"),
    "14-firebase-artifact-integration": ("cpu", "PAYLOAD_READY (offline); EMULATOR_VALIDATED only with local emulators", ""),
    "15-release-evidence-export": ("cpu", "PASS (gate self-tests); release verdict in evidence", "reads atalla.rapids-integration/1 and /2+"),
    "16-rapids-preflight": ("cpu+optional-gpu", "CPU_ONLY expected; diagnostics only from a molab run", "cuDF-Polars, Dask-cuDF, RMM, cuML, cuGraph diagnostics never run on a GPU yet"),
    "17-duckdb-marimo-sql": ("cpu", "PASS expected", "DuckDB vs Polars vs the SDK sql step; marimo SQL preview is not evidence"),
    "18-gpu-benchmark": ("cpu+optional-gpu", "CPU_ONLY expected; GPU timings only from a molab run", "measurement only; no speedup claim"),
    "19-sm120-same-binary": ("cpu", "NOT_RUN without 06/07 evidence", "compares library hashes of supplied 06/07 evidence; builds nothing"),
    "20-molab-environment-inventory": ("cpu", "PASS expected (inventory only; not GPU evidence)", "stdlib-only snapshot of installed packages with Requires-Dist, three fingerprints, GPU facts; works before the SDK is installed"),
    "21-molab-dependency-plan": ("cpu", "PASS expected (plans only; ACCEPT is not GPU validation)", "pip dry-run plans per profile verified by atalla.compatibility; installs nothing"),
    "23-molab-native-cupy-gpu-validation": ("cpu+gpu-opt-in", "CPU_ONLY by default; GPU_VALIDATED only from a founder-run molab session with ENABLE_GPU and ALLOW_GPU_INSTALL", "never run on a GPU yet; fresh canonical plan, guarded CuPy install, CPU-referenced Atalla dedupe/Jaccard"),
    "24-molab-native-cuvs-gpu-validation": ("cpu+gpu-opt-in", "CPU_ONLY by default; GPU_VALIDATED only from a founder-run molab session with ENABLE_GPU and ALLOW_GPU_INSTALL", "never run on a GPU yet; fresh canonical plan, guarded cuVS install, exact-reference top-k"),
    "25-molab-gpu-dashboard": ("cpu+gpu-opt-in", "CPU_ONLY unless run in a molab GPU session; the report is IMPORTED_NOTEBOOK_EVIDENCE, never server evidence", "canonical atalla.engines.gpu_suite.run_suite in per-library worker processes; bounded charts; Studio-compatible atalla.gpu-analytics/1 export with SHA-256; optional pinned Qwen3.5-4B in its own process; installs nothing"),
    "26-pypi-to-studio-cloud-e2e": ("gpu-opt-in", "Runs only on a molab RTX PRO 6000 after its button; the report is IMPORTED_NOTEBOOK_EVIDENCE", "public PyPI atalla 0.1.0a18; synthetic support/sales project on cuDF/cuML/cuVS checked against plain Python; Qwen3.5-4B on the Atalla vLLM build; Studio connect cell"),
    "27-persistent-gpu-data-engineering-assistant": ("gpu-opt-in", "Runs only on a molab RTX PRO 6000; its model and Studio steps wait for their buttons", "atalla 0.1.0a19 persistent session: data and Qwen3.5-4B stay resident; GPU figures checked against plain Python; run on 2026-12-19 with the released wheel"),
    "22-molab-compatibility-drift": ("cpu", "PASS expected (self-test synthetic; comparison needs your snapshots)", "snapshot drift incl. metadata changes at unchanged versions; re-evaluates saved plans"),
}
BUILDERS = {"27-persistent-gpu-data-engineering-assistant": "build_persistent_notebook.py"}
PASTE = ["20-molab-environment-inventory", "21-molab-dependency-plan", "22-molab-compatibility-drift", "23-molab-native-cupy-gpu-validation", "24-molab-native-cuvs-gpu-validation"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build() -> dict:
    notebooks = []
    for name, (fmt, mode, observed, note) in LEGACY.items():
        file = ROOT / f"{name}.py"
        notebooks.append({"file": file.name, "sha256": sha(file), "format": fmt, "origin": "molab export 2026-12-12 (immutable copy)",
                          "immutable": True, "expected_mode": mode, "observed_historical_state": observed,
                          "notes": note, "new_test_status": "py_compile only (no execution on the laptop)",
                          "remaining_validation": "re-run in molab if its claim is needed again"})
    for name, (mode, expectation, note) in PLAIN.items():
        file = ROOT / f"{name}.py"
        notebooks.append({"file": file.name, "sha256": sha(file), "format": "marimo-app",
                          "origin": f"generated from notebook_src/ by scripts/{BUILDERS.get(name, 'build_marimo_notebooks.py')}", "immutable": False,
                          "expected_mode": mode, "expected_status": expectation, "notes": note,
                          **({} if name in BUILDERS else {"sdk_pin": SDK_PIN}), "remaining_validation":
                          "GPU path pending a founder-run molab session" if "gpu" in mode else "none beyond CI"})
    for name in PASTE:
        file = ROOT / "paste" / f"{name}.py"
        notebooks.append({"file": f"paste/{name}.py", "sha256": sha(file), "format": "cell-paste-script",
                          "origin": "generated from notebook_src/ by scripts/build_marimo_notebooks.py", "immutable": False,
                          "expected_mode": "cpu", "notes": "ordinary '# %%' cells of the same notebook; no main function, guard or app.run",
                          "sdk_pin": SDK_PIN, "remaining_validation": "none beyond CI"})
    file = ROOT / "28-rapids-qwen-studio-gpu-workspace.py"
    notebooks.append({"file": file.name, "sha256": sha(file), "format": "cell-paste-script", "origin": "hand-written", "immutable": False,
                      "expected_mode": "gpu-opt-in", "expected_status": "Runs only on a molab RTX PRO 6000; Studio connect waits for its button",
                      "notes": "atalla 0.1.0a20: RAPIDS data and Qwen3.5-4B resident; measured operations indexed with cuVS for Studio Ask; "
                               "run on 2026-12-20", "remaining_validation": "owner's Studio connect"})
    file = ROOT / "29-connect-molab-to-studio.py"
    notebooks.append({"file": file.name, "sha256": sha(file), "format": "cell-paste-script", "origin": "hand-written", "immutable": False,
                      "expected_mode": "cpu", "expected_status": "Connects a molab notebook to Studio; needs a Connect code typed at run time",
                      "notes": "no token in source; uses atalla.login when present, else cloud_worker; nothing uploaded",
                      "new_test_status": "py_compile only (no execution on the laptop)", "remaining_validation": "founder's Studio connect"})
    file = ROOT / "30-rapids-qwen27b-data-engineering.py"
    notebooks.append({"file": file.name, "sha256": sha(file), "format": "cell-paste-script", "origin": "hand-written", "immutable": False,
                      "expected_mode": "gpu-opt-in", "expected_status": "Runs only on a molab RTX PRO 6000 with an SDK that lists Qwen3.5-27B-FP8; refuses otherwise",
                      "notes": "Atalla SDK built-in vLLM + RAPIDS 26.12 + Qwen3.5-27B-FP8 (31 GB) resident beside the data; derived from notebook 28",
                      "new_test_status": "py_compile only (no execution on the laptop)", "remaining_validation": "GPU run on the first SDK that lists the model"})
    file = ROOT / "31-atalla-studio-workflow-run.py"
    notebooks.append({"file": file.name, "sha256": sha(file), "format": "cell-paste-script", "origin": "hand-written", "immutable": False,
                      "expected_mode": "gpu-opt-in", "expected_status": "Attaches to an existing GPU session; refuses when there is none or the SDK has no workflow runner",
                      "notes": "one typed workflow run by the SDK's WorkflowRunner, tracked online, narrated by the resident model; no transport code; creates nothing unless ALLOW_SYNTHETIC_FIXTURE",
                      "new_test_status": "py_compile only (no execution on the laptop)", "remaining_validation": "the owner's run on a GPU session with an SDK release that has the runner"})
    # 09 replaced the failed historical notebook (ModuleNotFoundError: atalla)
    return {"schema": "atalla.notebook-manifest/1", "source_archive_sha256": SOURCE_ARCHIVE_SHA256,
            "sdk": {"distribution": "atalla-ai", "repository": "Atalla-AI/atalla", "pin": SDK_PIN},
            "notebooks": notebooks}


def main(argv):
    text = json.dumps(build(), indent=2) + "\n"
    target = ROOT / "NOTEBOOK_MANIFEST.json"
    if "--check" in argv:
        return 0 if target.exists() and target.read_text() == text else 1
    target.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
