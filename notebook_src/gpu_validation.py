# ---- shared helpers of the GPU validation notebooks 23 and 24 (inlined next to the prelude; no second policy engine) ----
# Planning and installation are the SDK's own: atalla.compatibility.resolver.plan_profile (fresh dry run against THIS environment) and
# atalla.compatibility.executor.install (freshness + artifact re-verification, pip --no-deps --require-hashes --only-binary, post-install check).
# Statuses are kept apart: inventory, planning, SDK bootstrap, independent hardware smoke, and the ACTUAL Atalla GPU computation.
# Only the last one may set gpu=true. A PyTorch/CuPy smoke test proves the library works, never that Atalla ran on the GPU.
GV_SQUARES_1024 = sum(i * i for i in range(1024))  # exact integer reference (357389824), never a hard-coded float
GV_SMOKE_TORCH = (
    "import json, sys\n"
    "try:\n"
    "    import torch\n"
    "except ImportError:\n"
    "    print(json.dumps({'status': 'NOT_RUN', 'reason': 'torch is not installed'})); sys.exit(0)\n"
    "if not torch.cuda.is_available():\n"
    "    print(json.dumps({'status': 'GPU_UNAVAILABLE', 'torch': torch.__version__, 'build_cuda': torch.version.cuda})); sys.exit(0)\n"
    "x = torch.arange(1024, dtype=torch.int64, device='cuda')\n"
    "got = int((x * x).sum().item()); torch.cuda.synchronize()\n"
    "e = torch.empty(0, dtype=torch.int64, device='cuda').sum().item()\n"
    "print(json.dumps({'status': 'PASS' if got == %d and e == 0 else 'FAILED', 'sum_squares': got, 'empty_sum': e, 'torch': torch.__version__,\n"
    "                  'build_cuda': torch.version.cuda, 'device': torch.cuda.get_device_name(0), 'synchronized': True}))\n"
) % GV_SQUARES_1024
GV_SMOKE_CUPY = (
    "import json, sys\n"
    "try:\n"
    "    import cupy as c\n"
    "except ImportError:\n"
    "    print(json.dumps({'status': 'NOT_RUN', 'reason': 'cupy is not installed'})); sys.exit(0)\n"
    "out = []\n"
    "for n in (0, 1, 7, 1024):\n"
    "    x = c.arange(n, dtype=c.int64); got = int((x * x).sum().item()); c.cuda.runtime.deviceSynchronize()\n"
    "    out.append([n, got, sum(i * i for i in range(n))])\n"
    "again = int((c.arange(1024, dtype=c.int64) ** 2).sum().item())\n"
    "ok = all(g == e for _, g, e in out) and again == %d and isinstance(c.arange(3), c.ndarray)\n"
    "print(json.dumps({'status': 'PASS' if ok else 'FAILED', 'cases': out, 'repeat': again, 'cupy': c.__version__,\n"
    "                  'runtime_api': int(c.cuda.runtime.runtimeGetVersion()), 'device': c.cuda.runtime.getDeviceProperties(0)['name'].decode(),\n"
    "                  'synchronized': True}))\n"
) % GV_SQUARES_1024
GV_PRELOAD_NVIDIA = (
    "import ctypes, importlib.metadata as md\n"
    "from pathlib import Path\n"
    "for names, prefixes in ((('nvidia-nvjitlink', 'nvidia-nvjitlink-cu13'), ('libnvJitLink.so.',)), (('nvidia-cublas', 'nvidia-cublas-cu13'), ('libcublasLt.so.', 'libcublas.so.')),\n"
    "                        (('nvidia-cusparse', 'nvidia-cusparse-cu13'), ('libcusparse.so.',)), (('nvidia-cusolver', 'nvidia-cusolver-cu13'), ('libcusolver.so.',)),\n"
    "                        (('nvidia-curand', 'nvidia-curand-cu13'), ('libcurand.so.',)), (('nvidia-nccl-cu13',), ('libnccl.so.',))):\n"
    "    files = None\n"
    "    for n in names:\n"
    "        try:\n"
    "            files = md.files(n)\n"
    "        except md.PackageNotFoundError:\n"
    "            files = None\n"
    "        if files:\n"
    "            break\n"
    "    for prefix in prefixes if files else ():\n"
    "        m = next((Path(str(f.locate())) for f in files if f.name.startswith(prefix) and Path(str(f.locate())).is_file()), None)\n"
    "        if m is not None:\n"
    "            try:\n"
    "                ctypes.CDLL(str(m), ctypes.RTLD_GLOBAL)\n"
    "            except OSError:\n"
    "                pass\n"
)
GV_SMOKE_RMM_CUVS = GV_PRELOAD_NVIDIA + (
    "import json, sys\n"
    "try:\n"
    "    import cupy as c, numpy as np, rmm\n"
    "    from rmm import pylibrmm\n"
    "    from cuvs.neighbors import brute_force as bf\n"
    "except ImportError as e:\n"
    "    print(json.dumps({'status': 'NOT_RUN', 'reason': ('import failed: ' + type(e).__name__ + ': ' + str(e))[:300]})); sys.exit(0)\n"
    "buf = pylibrmm.device_buffer.DeviceBuffer(size=1 << 20); n = buf.size; del buf\n"
    "x = c.asarray([[0., 0.], [0., 1.], [9., 9.], [9., 8.]], dtype=c.float32)\n"
    "idx = bf.build(x, metric='sqeuclidean'); d, nb = bf.search(idx, x, 1); c.cuda.runtime.deviceSynchronize()\n"
    "ok = c.asarray(nb).ravel().tolist() == [0, 1, 2, 3] and n == 1 << 20\n"
    "print(json.dumps({'status': 'PASS' if ok else 'FAILED', 'rmm': rmm.__version__, 'synchronized': True}))\n"
)


def gv_child_json(code: str, timeout: int = 300) -> dict:
    """Run ``code`` in a NORMAL fresh child of this same interpreter (no -S, no -I, no custom paths); its last stdout line is JSON."""
    done = run_command([sys.executable, "-c", code], timeout=timeout)
    lines = [line for line in str(done.get("stdout", "")).splitlines() if line.strip().startswith("{")]
    if done.get("code") == 0 and lines:
        try:
            return json.loads(lines[-1])
        except ValueError:
            pass
    return {"status": "FAILED", "exit": done.get("code"), "stderr": sanitize(str(done.get("stderr", ""))[-400:])}


def gv_flag(variable: bool, environment: str) -> bool:
    return bool(variable) or os.environ.get(environment) == "1"


def gv_gpu_requested(ev, enable: bool) -> tuple[bool, str | None]:
    """(run GPU stages?, reason if not). The laptop/CI CPU-only mode and the missing opt-in both stop here without touching anything."""
    cpu_only = os.environ.get("ATALLA_CPU_ONLY") == "1" or os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1")
    if not enable:
        return False, "GPU stages are off: set ENABLE_GPU = True (or ATALLA_ENABLE_GPU=1) in a GPU session"
    if cpu_only:
        return False, "CPU-only mode (ATALLA_CPU_ONLY=1 or CUDA_VISIBLE_DEVICES is empty): no GPU process is started and nothing is installed"
    return True, None


def gv_plan_and_install(ev, snapshot, profile: str, allow_install: bool, stamp: str, historical: dict):
    """Fresh canonical plan for ``profile``; install only an ACCEPT plan, only with the opt-in, only through the SDK's guarded installer.

    ``historical`` is the wheel identity of an earlier real plan: reported as a comparison, never trusted as permission."""
    from atalla.compatibility import executor as gv_executor
    from atalla.compatibility import resolver as gv_resolver

    plan = gv_resolver.plan_profile(snapshot, profile, nvidia_index=False)
    additions = [f"{a['name']}=={a['version']}" for a in (plan.get("verdict") or {}).get("additions", [])]
    wheels = {a["name"]: a.get("sha256") for a in (plan.get("verdict") or {}).get("additions", [])}
    comparison = {name: ("same" if wheels.get(name) == digest else "different" if name in wheels else "not-in-new-plan") for name, digest in historical.items()}
    record = {"profile": profile, "status": plan["status"], "install_allowed": plan["install_allowed"], "additions": additions,
              "plan_id": (plan.get("plan_record") or {}).get("plan_id"), "historical_wheel_comparison": comparison, "install": None}
    plan_file = OUT / f"plan-{profile}-{stamp}.json"
    plan_file.write_text(json.dumps(plan, indent=1, sort_keys=True, default=str) + "\n")
    ev.artifact(plan_file, "dependency-plan")
    if plan.get("report"):
        report_file = OUT / f"report-{profile}-{stamp}.json"
        report_file.write_text(json.dumps(plan["report"], indent=1, sort_keys=True) + "\n")
        ev.artifact(report_file, "pip-dry-run-report")
    if plan["status"] != "ACCEPT":
        record["install"] = {"status": "NOT_ATTEMPTED", "reason": f"the fresh plan is {plan['status']}; nothing is forced"}
    elif not additions:
        record["install"] = {"status": "NOT_NEEDED", "reason": "every requested package is already installed and verified"}
    elif not allow_install:
        record["install"] = {"status": "NOT_ATTEMPTED", "reason": "ALLOW_GPU_INSTALL is False; set it True (or ATALLA_ALLOW_GPU_INSTALL=1) and run again"}
    else:
        outcome = gv_executor.install(plan["plan_record"], plan["report"], plan["requirements"], confirm=True)
        record["install"] = {"status": outcome["status"], "problems": outcome.get("problems", []), "post": outcome.get("post"),
                             "pip_tail": sanitize(str(outcome.get("pip_tail", ""))[-600:]), "advice": outcome.get("advice")}
        importlib.invalidate_caches()
    return plan, record


def gv_classification(**parts) -> dict:
    """Separate status vocabulary; the Atalla GPU computation is the only entry that may justify gpu=true."""
    return {key: parts.get(key, "NOT_RUN") for key in ("inventory", "planning", "sdk_bootstrap", "independent_smoke", "install", "atalla_gpu_computation")}


def gv_atalla_evidence_ok(evidence: dict | None, backend: str) -> bool:
    """An Atalla GPU result counts only with the worker's own evidence: expected backend, device, synchronization, same interpreter, no fallback."""
    r = (evidence or {}).get("rapids") or {}
    return bool(r.get("backend") == backend and r.get("device") and r.get("synchronized") is True and r.get("same_interpreter") is True and r.get("worker_sha256"))
