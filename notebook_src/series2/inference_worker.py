"""Standalone Atalla inference worker (Python 3.13). Does nothing at import; runs only through ``main()``.

    python3.13 inference_worker.py --request request.json --out events.jsonl

The request is JSON: backend ("mock" | "transformers-reference" | "vllm"), model_id, revision, prompt, max_tokens, cancel_after (int or null), dtype.
Events are JSON lines: loaded, delta, done, closed, or error. Only the installed ``atalla`` package is used; nothing is installed or downloaded here
except by the engine's own pinned, allowlisted model load. No credential is read or sent. A worker process exits after one request, so GPU memory is
released by the operating system and the parent can measure it.
"""
import argparse
import hashlib
import json
import sys
import time


def emit(handle, **event):
    handle.write(json.dumps(event, sort_keys=True, default=str) + "\n")
    handle.flush()


def cuda_allocated_mib():
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return None
    return round(torch.cuda.memory_allocated() / 2 ** 20, 1)


def weight_hashes(model_id, revision):
    """SHA-256 of the cached safetensors files of this exact revision (never downloads)."""
    try:
        from pathlib import Path

        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(model_id, revision=revision, local_files_only=True, token=False,
                                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"]))   # the SDK downloads exactly these
        out = {}
        for path in sorted(root.glob("*.safetensors")):
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1 << 22), b""):
                    digest.update(block)
            out[path.name] = digest.hexdigest()
        return out
    except Exception as error:  # evidence of the failure, not a crash of the worker
        return {"unavailable": type(error).__name__}


def run(request, out):
    import atalla
    from atalla.inference import InferenceConfig, create_engine
    from atalla.inference.protocol import ChatRequest

    backend = request.get("backend", "mock")
    started = time.monotonic()
    if backend == "mock":
        engine = create_engine(mock=True)
    else:
        config = InferenceConfig(model_id=request["model_id"], revision=request["revision"], dtype=request.get("dtype", "bfloat16"),
                                 max_model_len=request.get("max_model_len", 1024))
        engine = create_engine(config, backend=backend)
        engine.load()
    emit(out, event="loaded", backend=backend, atalla_file=getattr(atalla, "__file__", None), seconds=round(time.monotonic() - started, 2),
         cuda_allocated_mib=cuda_allocated_mib(), health=engine.health().model_dump(),
         weights=None if backend == "mock" else weight_hashes(request["model_id"], request["revision"]))
    chat = ChatRequest(request_id=request.get("request_id", "acceptance-0001"), workspace_id="acceptance", model_id=request.get("model_id", "mock"),
                       messages=[{"role": "user", "content": request["prompt"]}], max_tokens=int(request.get("max_tokens", 32)), temperature=0.0)
    cancel_after, parts, provenance = request.get("cancel_after"), [], set()
    for delta in engine.stream(chat):
        parts.append(delta.text)
        provenance.add(delta.provenance)
        emit(out, event="delta", index=delta.index, chars=len(delta.text))
        if cancel_after is not None and len(parts) == cancel_after:
            engine.cancel(chat.request_id)
    cancelled = bool(getattr(engine, "was_cancelled", lambda _r: False)(chat.request_id))
    emit(out, event="done", text="".join(parts), n_deltas=len(parts), provenance=sorted(provenance), finish_reason="cancelled" if cancelled else "stop_or_length",
         cuda_allocated_mib=cuda_allocated_mib())
    engine.close()
    emit(out, event="closed", cuda_allocated_mib=cuda_allocated_mib())


def main(argv=None):
    parser = argparse.ArgumentParser(description="Atalla inference worker")
    parser.add_argument("--request", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    with open(args.request, encoding="utf-8") as handle:
        request = json.load(handle)
    with open(args.out, "w", encoding="utf-8") as out:
        try:
            run(request, out)
        except BaseException as error:  # reported as an event; the exit code carries the failure
            emit(out, event="error", type=type(error).__name__, message=str(error)[:300])
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
