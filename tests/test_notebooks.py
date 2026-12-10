"""Format check, inert-open check, and headless execution of the CPU notebooks."""

import runpy
import subprocess
import sys
from pathlib import Path

import marimo as mo
import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted(ROOT.glob("[0-9][0-9]-*.py"))


def test_all_sixteen_present():
    assert [p.name[:2] for p in NOTEBOOKS] == [f"{i:02}" for i in range(16)]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_native_marimo_format(path):
    done = subprocess.run([sys.executable, "-m", "marimo", "check", "--strict", str(path)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_opening_runs_nothing(path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = runpy.run_path(str(path))["app"]
    _, definitions = app.run()
    assert "results" not in definitions


class Pressed:
    """Stands in for a clicked run button."""

    value = True

    def __init__(self, *args, **kwargs):
        pass


# 01-04 install packages and 05-07 need nvcc, so they are exercised in molab only.
@pytest.mark.parametrize("name, expected", [
    ("00-environment-inventory", "RECORDED"),
    ("08-duckdb-polars-cudf-benchmark", "MEASURED"),
    ("09-data-profiling-and-quality", "PASS"),
    ("10-deduplication-and-privacy", "PASS"),
    ("11-embedding-similarity-and-cuvs", "CPU_ONLY"),
    ("12-ai-training-dataset-preparation", "PASS"),
    ("13-atalla-sdk-end-to-end", "PASS"),
    ("14-firebase-artifact-integration", "NEEDS_MANIFEST"),
    ("15-release-evidence-export", "GPU_VALIDATION_PENDING"),
])
def test_cpu_execution(name, expected, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    # Only "Run" is pressed; the install button stays unpressed.
    real = mo.ui.run_button
    monkeypatch.setattr(mo.ui, "run_button",
                        lambda *a, label="", **k: Pressed() if label == "Run" else real(label=label))
    _, definitions = runpy.run_path(str(ROOT / f"{name}.py"))["app"].run()
    assert definitions["results"]["status"] == expected
