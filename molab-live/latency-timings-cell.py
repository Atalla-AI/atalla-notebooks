# Atalla: Assistant latency timings (paste into ONE marimo cell on molab; needs the running GPU session, sends 5 short chat requests)
import json, re, time, uuid, statistics
from atalla.session import GpuSession, DEFAULT_ROOT
from atalla.session.chat import SessionChatEngine
from atalla.inference.transport import ChatService

_s = GpuSession.attach(DEFAULT_ROOT)
_svc = ChatService(SessionChatEngine(_s), "default")
_sm = _svc.status()["served_model"] or {}
_prompts = ["Say hello in five words.", "What is 17 multiplied by 23? Answer with only the number.",
            "Name two uses of a GPU for data work, briefly.", "Which model is serving this session? Be brief.",
            "Reply with exactly the single word PONG."]
_rows = []
for _p in _prompts:
    _rid = "req-lat-" + uuid.uuid4().hex[:10]
    _req = _svc.validate({"request_id": _rid, "workspace_id": "default", "model_id": _sm.get("model_id"), "max_tokens": 60,
                          "messages": [{"role": "user", "content": _p}]})
    _svc.acquire(_rid); _t0 = time.perf_counter(); _first = _text = None; _n = 0; _finish = None
    for _f in _svc.stream(_req):
        _d = _f.decode() if isinstance(_f, bytes) else _f; _now = time.perf_counter() - _t0
        if _first is None: _first = _now
        if "event: delta" in _d:
            _n += 1
            if _text is None: _text = _now
        _m = re.findall(r'"finish": ?"(\w+)"', _d); _finish = _m[-1] if _m else _finish
    _rows.append({"firstFrameS": round(_first or 0, 3), "firstTextS": round(_text or 0, 3), "totalS": round(time.perf_counter() - _t0, 3),
                  "deltas": _n, "finish": _finish})

def _pct(v, q): v = sorted(v); return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]
_summary = {k: {"median": round(statistics.median(r[k] for r in _rows), 3), "p95": round(_pct([r[k] for r in _rows], 0.95), 3)} for k in ("firstFrameS", "firstTextS", "totalS")}
timings = {"schema": "atalla.notebook-latency/1", "measured": "NOTEBOOK-SIDE (ChatService on the GPU session; not the browser and not the relay)",
           "model": _sm.get("model_id"), "backend": _sm.get("backend"), "provenance": _sm.get("provenance"), "requests": len(_rows),
           "samples": _rows, "summary": _summary, "numbers_only": True}
print(json.dumps(timings, indent=2))
