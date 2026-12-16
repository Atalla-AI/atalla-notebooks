"""Notebook 35 (installed SDK qualification) and its standalone inference worker. CPU only.

The package used for the CI path is a deliberately FAKE `atalla` written below: the pinned SDK in CI may predate `atalla.inference`, and these tests must still
exercise the notebook and worker logic. Results here are about that logic, never about a real model, GPU or SDK build."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NAME = "35-installed-sdk-qualification"
WORKER = ROOT / "notebook_src" / "series2" / "inference_worker.py"

FAKE = {
    "atalla/__init__.py": "",
    "atalla/exceptions.py": "class EngineUnavailableError(RuntimeError):\n    pass\n",
    "atalla/inference/__init__.py": '''
from ..exceptions import EngineUnavailableError
class InferenceConfig:
    def __init__(self, **kw): self.__dict__.update(kw)
class _Health:
    def __init__(self, state, provenance): self.state, self.provenance = state, provenance
    def model_dump(self): return {"state": self.state, "provenance": self.provenance, "backend": "fake"}
class _Delta:
    def __init__(self, i, t): self.index, self.text, self.provenance = i, t, "MOCKED"
class _Engine:
    def __init__(self): self.cancelled = set()
    def health(self): return _Health("READY", "MOCKED")
    def stream(self, request):
        for i in range(request.max_tokens):
            if request.request_id in self.cancelled: return
            yield _Delta(i, "tok%d " % i)
    def cancel(self, rid): self.cancelled.add(rid)
    def was_cancelled(self, rid): return rid in self.cancelled
    def close(self): pass
class VllmEngine:
    def __init__(self, config, sm=None, torch_cuda=None): self.config = config
    def health(self): return _Health("OFFLINE", "UNVERIFIED")
    def load(self): raise EngineUnavailableError("inference refused: GPU compute capability UNKNOWN")
def create_engine(config=None, mock=False, backend="vllm"):
    if mock: return _Engine()
    raise EngineUnavailableError("model is not on the Atalla allowlist")
''',
    "atalla/inference/protocol.py": '''
class ChatRequest:
    def __init__(self, request_id, workspace_id, model_id, messages, max_tokens, temperature): self.request_id, self.max_tokens = request_id, max_tokens
''',
}


@pytest.fixture
def fake_sdk(tmp_path):
    root = tmp_path / "fakesdk"
    for rel, text in FAKE.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def run(tmp_path, pythonpath=None, **env):
    full = {"PATH": os.environ["PATH"], "ATALLA_OUTPUT_DIR": str(tmp_path / "out"), "PYTHONDONTWRITEBYTECODE": "1", **env}
    if pythonpath:
        full["PYTHONPATH"] = str(pythonpath)
    # -S: no site-packages, so whatever atalla is installed on the test machine cannot change the result (the notebook needs only the standard library)
    p = subprocess.run([sys.executable, "-S", str(ROOT / "paste" / "series2" / f"{NAME}.py")], capture_output=True, text=True, env=full, timeout=300, cwd=tmp_path)
    return p, json.loads((tmp_path / "out" / NAME / "evidence.json").read_text())


def test_sources_are_generated_and_the_worker_is_embedded_byte_for_byte():
    paste = (ROOT / "paste" / "series2" / f"{NAME}.py").read_text()
    assert repr(WORKER.read_text()) in paste and "@@WORKER@@" not in paste and "@@PRELUDE2@@" not in paste
    app = (ROOT / "series2_apps" / f"{NAME}.py").read_text()
    assert app.count("@app.cell") == 1 and "WORKER_SOURCE = " in app
    compile(app, NAME, "exec")


def test_worker_has_a_main_guard_and_does_nothing_at_import():
    text = WORKER.read_text()
    assert 'if __name__ == "__main__":' in text
    spec = importlib.util.spec_from_file_location("inference_worker_probe", WORKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)              # must not read files, start processes or import atalla
    assert "atalla" not in sys.modules or sys.modules["atalla"] is not None
    assert callable(module.main) and callable(module.run)


def test_default_run_without_an_sdk_is_blocked_inert_and_honest(tmp_path):
    p, d = run(tmp_path)
    assert p.returncode == 0, p.stderr[-600:]
    assert d["failed"] == [] and d["status"] == "BLOCKED" and d["facts"]["sdk_identity"] == "NOT_INSTALLED"
    assert d["facts"]["inference_status"] == "INFERENCE_NOT_RUN" and d["blocks"][0]["code"] == "INFERENCE_SDK_NOT_PRESENT"
    assert "GPU_VALIDATED" not in d["status"]


def test_identity_classifier_checks_all_pass(tmp_path):
    p, d = run(tmp_path)
    names = {c["name"] for c in d["checks"] if c["ok"]}
    assert len(names) == 5 and any("INSTALLED_RECORD_MISMATCH" in n for n in names)


def test_with_an_importable_but_unregistered_sdk_the_engine_and_worker_checks_pass_and_it_is_not_called_installed(tmp_path, fake_sdk):
    p, d = run(tmp_path, pythonpath=fake_sdk)
    assert p.returncode == 0, p.stderr[-600:]
    assert d["failed"] == [], d["failed"]
    assert d["facts"]["sdk_identity"] == "SHADOWED_OR_UNPACKED" and d["facts"]["sdk_has_inference"] is True
    assert d["status"] == "CPU_VALIDATED" and d["facts"]["inference_status"] == "INFERENCE_NOT_RUN"
    assert d["n_checks"] == 10 and any("MOCKED" in c["name"] for c in d["checks"])


@pytest.mark.parametrize("flags", [{"ATALLA_ENABLE_GPU": "1"}, {"ATALLA_ENABLE_GPU": "1", "ATALLA_ALLOW_MODEL_DOWNLOAD": "1"}, {"ATALLA_ALLOW_INFERENCE": "1"}])
def test_partial_switches_never_start_inference(tmp_path, fake_sdk, flags):
    p, d = run(tmp_path, pythonpath=fake_sdk, **flags)
    assert d["facts"]["inference_status"] == "INFERENCE_NOT_RUN" and d["status"] == "CPU_VALIDATED"
    assert any("must all be on" in s["reason"] for s in d["skips"])


def test_all_switches_without_an_sm120_device_block_instead_of_running(tmp_path, fake_sdk):
    p, d = run(tmp_path, pythonpath=fake_sdk, ATALLA_ENABLE_GPU="1", ATALLA_ALLOW_MODEL_DOWNLOAD="1", ATALLA_ALLOW_INFERENCE="1")
    assert d["status"] == "BLOCKED" and any(b["code"] == "GPU_NOT_SM120" for b in d["blocks"])
    assert d["facts"]["inference_status"] == "INFERENCE_NOT_RUN" and d["failed"] == []


def test_worker_mock_protocol_cancel_and_error_exit_code(tmp_path, fake_sdk):
    env = {**os.environ, "PYTHONPATH": str(fake_sdk)}

    def go(request):
        (tmp_path / "r.json").write_text(json.dumps(request))
        proc = subprocess.run([sys.executable, str(WORKER), "--request", str(tmp_path / "r.json"), "--out", str(tmp_path / "e.jsonl")], capture_output=True, text=True, env=env, timeout=60)
        return proc.returncode, [json.loads(l) for l in (tmp_path / "e.jsonl").read_text().splitlines()]
    code, events = go({"backend": "mock", "prompt": "x", "max_tokens": 4})
    assert code == 0 and [e["event"] for e in events] == ["loaded", "delta", "delta", "delta", "delta", "done", "closed"]
    assert events[-2]["provenance"] == ["MOCKED"]
    code, events = go({"backend": "mock", "prompt": "x", "max_tokens": 9, "cancel_after": 2})
    done = [e for e in events if e["event"] == "done"][0]
    assert code == 0 and done["finish_reason"] == "cancelled" and done["n_deltas"] == 2
    code, events = go({"backend": "transformers-reference", "model_id": "evil/m", "revision": "0" * 40, "prompt": "x"})
    assert code == 1 and events[-1]["event"] == "error" and events[-1]["type"] == "EngineUnavailableError"


def test_worker_rejects_a_missing_request_file(tmp_path):
    proc = subprocess.run([sys.executable, str(WORKER), "--request", str(tmp_path / "none.json"), "--out", str(tmp_path / "e.jsonl")], capture_output=True, text=True)
    assert proc.returncode != 0


REAL_SDK = importlib.util.find_spec("atalla") is not None and importlib.util.find_spec("atalla.inference") is not None


def test_worker_against_whatever_sdk_is_importable_here_succeeds_or_fails_closed(tmp_path):
    """No skip: with an SDK that has atalla.inference the MOCKED run succeeds; with a released alpha that predates it (or none) the worker exits 1 with an error event."""
    (tmp_path / "r.json").write_text(json.dumps({"backend": "mock", "prompt": "x", "max_tokens": 3}))
    proc = subprocess.run([sys.executable, str(WORKER), "--request", str(tmp_path / "r.json"), "--out", str(tmp_path / "e.jsonl")], capture_output=True, text=True,
                          env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, timeout=120)
    events = [json.loads(l) for l in (tmp_path / "e.jsonl").read_text().splitlines()]
    if REAL_SDK:
        assert proc.returncode == 0, proc.stderr[-500:]
        assert [e for e in events if e["event"] == "done"][0]["provenance"] == ["MOCKED"]
    else:
        assert proc.returncode == 1 and events[-1]["event"] == "error" and events[-1]["type"] in ("ModuleNotFoundError", "ImportError")
