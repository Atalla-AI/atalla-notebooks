# %% [markdown]
# # 11 - Vector similarity and cuVS
#
# * Always runs: a deterministic NumPy cosine top-k reference (cross-checked against a pure-Python
#   one) and the SDK's CPU `embedding_pairs`. Edge cases: ties, zero/NaN vectors, empty and tiny
#   inputs, dimension/dtype handling, scale invariance, recall@k mechanics.
# * Optional GPU (`ATALLA_ENABLE_GPU=1`, molab only): a **subprocess** imports cuVS, builds a
#   brute-force index, searches on the GPU, synchronizes, copies the result back and logs package
#   versions, CUDA runtime/driver and the real cuVS signatures. Importing cuVS alone proves nothing.
# * Status: `CPU_ONLY` (GPU not requested), `GPU_UNAVAILABLE` (requested but not usable, e.g. a CUDA
#   runtime newer than the driver), `GPU_VALIDATED` (real search matched the reference), `FAILED`.
# * The vectors are synthetic numbers. This says nothing about the quality of language embeddings.

# %%
NOTEBOOK = "11-embedding-similarity-and-cuvs"

# @@PRELUDE@@

# %%
GPU_REQUESTED = os.environ.get("ATALLA_ENABLE_GPU") == "1"
if not GPU_REQUESTED:
    os.environ.setdefault("ATALLA_CPU_ONLY", "1")
OUTPUT_ROOT = resolve_output_root()
OUT, WORK = prepare_output(NOTEBOOK, OUTPUT_ROOT)
ev = Evidence(NOTEBOOK, "vector top-k: CPU reference always; cuVS only when explicitly requested", OUT)
ev.set_backend("gpu" if GPU_REQUESTED else "cpu", "cpu", gpu=False)
atalla = require_sdk(ev, OUTPUT_ROOT)

import math
import random

from atalla.ai import similarity
from atalla.exceptions import AtallaError

try:
    import numpy as np
except ImportError:  # the NumPy reference is part of this notebook's contract
    np = None
    ev.skip("numpy reference", "NumPy is not installed; install it (pip --target) to run the NumPy reference")

# %% [markdown]
# ## References


# %%
def py_unit(vector):
    norm = math.sqrt(math.fsum(x * x for x in vector))
    return [x / norm for x in vector] if norm else None


def py_topk(base, queries, k):
    """Pure-Python cosine top-k; ties break by lower index; zero vectors score 0."""
    units = [py_unit(v) for v in base]
    result = []
    for q in queries:
        uq = py_unit(q)
        scores = [(math.fsum(a * b for a, b in zip(uq, u)) if uq and u else 0.0) for u in units]
        order = sorted(range(len(base)), key=lambda i: (-scores[i], i))[:k]
        result.append([(i, scores[i]) for i in order])
    return result


def np_topk(base, queries, k):
    base64, q64 = np.asarray(base, dtype=np.float64), np.asarray(queries, dtype=np.float64)

    def unit(m):
        n = np.linalg.norm(m, axis=1, keepdims=True)
        return np.divide(m, n, out=np.zeros_like(m), where=n > 0)

    sims = unit(q64) @ unit(base64).T
    order = np.argsort(-sims, axis=1, kind="stable")[:, :k]
    return order, np.take_along_axis(sims, order, axis=1), sims


def recall_at_k(found, truth):
    hits = sum(len(set(f) & set(t)) for f, t in zip(found, truth))
    total = sum(len(t) for t in truth)
    return hits / total if total else 1.0


# %% [markdown]
# ## Deterministic synthetic vectors

# %%
N, DIM, K = 300, 16, 5
if np is not None:
    gen = np.random.default_rng(20261212)
    centers = gen.normal(size=(6, DIM)) * 3
    labels = gen.integers(0, 6, size=N)
    vectors = (centers[labels] + gen.normal(size=(N, DIM)) * 0.4).astype(np.float32)
    vectors[10] = vectors[3]        # exact duplicate pair: guaranteed tie
    vectors[11] = vectors[3] * 7.5  # same direction, different scale
    base_list = vectors.tolist()
else:
    rng = random.Random(1)
    base_list = [[rng.gauss(0, 1) for _ in range(DIM)] for _ in range(N)]
    base_list[10] = list(base_list[3])
    base_list[11] = [x * 7.5 for x in base_list[3]]

# %% [markdown]
# ## CPU checks

# %%
if np is not None:
    queries = base_list[:40]
    order, scores, sims = np_topk(base_list, queries, K)
    py = py_topk(base_list[:60], queries[:12], K)
    order_small, _, _ = np_topk(base_list[:60], queries[:12], K)
    ev.check("NumPy and pure-Python top-k agree (indices)", [[i for i, _ in row] for row in py] == order_small.tolist())
    ev.check("every query finds itself first or tied-first (cosine 1.0)",
             all(abs(scores[i][0] - 1.0) < 1e-9 for i in range(len(queries))))
    ev.check("scores are non-increasing per row", bool(np.all(np.diff(scores, axis=1) <= 1e-12)))
    ev.check("tie handling: duplicate vectors 3/10/11 appear lowest index first for query 3",
             order[3][:3].tolist() == [3, 10, 11], got=order[3][:3].tolist())
    ev.check("scale invariance: x*7.5 is as similar to the query as x", abs(sims[3][11] - sims[3][3]) < 1e-9)
    ev.check("float32 and float64 inputs give the same top-k",
             np_topk(np.asarray(base_list, dtype=np.float64), queries, K)[0].tolist() == order.tolist())

    # SDK embedding_pairs (CPU, quadratic) vs the NumPy reference
    subset = base_list[:120]
    threshold = 0.95
    sdk_pairs = {(a, b) for a, b, _ in similarity.embedding_pairs(subset, threshold)}
    _, _, full = np_topk(subset, subset, 1)
    reference = {(i, j) for i in range(len(subset)) for j in range(i + 1, len(subset))
                 if full[i, j] >= threshold and abs(full[i, j] - threshold) > 1e-9}
    border = {(i, j) for i in range(len(subset)) for j in range(i + 1, len(subset))
              if abs(full[i, j] - threshold) <= 1e-9}
    ev.check("SDK embedding_pairs equals the NumPy reference (precision and recall 1.0)",
             (sdk_pairs - border) == reference, sdk=len(sdk_pairs), reference=len(reference))
    ev.check("the duplicate pair (3, 10) and scaled pair (3, 11) are found", {(3, 10), (3, 11)} <= sdk_pairs)
    truth = [[j for j in range(len(subset)) if j != i and full[i, j] >= threshold] for i in range(len(subset))]
    found = [[b if a == i else a for a, b in sdk_pairs if i in (a, b)] for i in range(len(subset))]
    ev.check("recall@threshold computed per row is 1.0", recall_at_k(found, truth) == 1.0)
    non_empty = [row for row in truth if row]
    ev.check("the recall metric does detect a degraded result",
             bool(non_empty) and recall_at_k([row[:-1] for row in non_empty], non_empty) < 1.0)
else:
    py = py_topk(base_list[:60], base_list[:6], K)
    ev.check("pure-Python reference finds each query first", all(row[0][0] == i or row[0][1] > 0.999 for i, row in enumerate(py)))

# edge cases that must not crash and must be explicit
ev.check("empty input gives no pairs", similarity.embedding_pairs([]) == [])
ev.check("a single vector gives no pairs", similarity.embedding_pairs([[1.0, 0.0]]) == [])
edge = [[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [float("nan"), 1.0], [0.0, 1.0]]
ev.check("zero and NaN vectors are excluded, the valid duplicate is found",
         [(a, b) for a, b, _ in similarity.embedding_pairs(edge, 0.99)] == [(1, 2)])
try:
    similarity.embedding_pairs([[1.0, 0.0], [1.0, 0.0, 0.0]])
    mismatch_rejected = False
except AtallaError:
    mismatch_rejected = True
ev.check("different dimensions are rejected with an SDK error", mismatch_rejected)
try:
    similarity.embedding_pairs([[1.0]] * 5001)
    limit_enforced = False
except AtallaError:
    limit_enforced = True
ev.check("the CPU row limit (5000) is enforced", limit_enforced)
ev.check("integer vectors are accepted", [(a, b) for a, b, _ in similarity.embedding_pairs([[1, 0], [2, 0]], 0.99)] == [(0, 1)])
if np is not None:
    small_order, _, _ = np_topk(base_list[:3], base_list[:2], 10)
    ev.check("k larger than the data returns every vector once", small_order.shape == (2, 3))

# %% [markdown]
# ## Optional GPU path (subprocess, real compute)

# %%
GPU_SCRIPT = r'''
import importlib.metadata as md, importlib.util, inspect, json, sys
result = {"stage": "start", "status": "GPU_UNAVAILABLE"}
try:
    if importlib.util.find_spec("cuvs") is None or importlib.util.find_spec("cupy") is None:
        result["reason"] = "cuvs and/or cupy are not installed in this interpreter"
    else:
        import cupy as cp
        import numpy as np
        from cuvs.neighbors import brute_force
        result["stage"] = "imported"
        for name in ("cuvs", "cupy", "numpy", "libcuvs", "pylibraft", "rmm", "cuda-bindings", "cuda-toolkit"):
            for candidate in (name, name + "-cu13", name + "-cuda13x"):
                try:
                    result.setdefault("versions", {})[name] = md.version(candidate); break
                except md.PackageNotFoundError:
                    pass
        result["signatures"] = {"build": str(inspect.signature(brute_force.build)),
                                "search": str(inspect.signature(brute_force.search))}
        data = np.load(sys.argv[1])
        base, queries, k = data["base"], data["queries"], int(data["k"])
        result["cuda"] = {"runtime": cp.cuda.runtime.runtimeGetVersion(),
                          "driver": cp.cuda.runtime.driverGetVersion(),
                          "compute_capability": cp.cuda.Device().compute_capability}
        result["stage"] = "device-initialized"
        base_d, queries_d = cp.asarray(base), cp.asarray(queries)
        index = brute_force.build(base_d, metric="inner_product")
        distances, neighbors = brute_force.search(index, queries_d, k)
        cp.cuda.Stream.null.synchronize()
        result["stage"] = "searched"
        result["neighbors"] = cp.asnumpy(cp.asarray(neighbors)).tolist()
        result["distances"] = cp.asnumpy(cp.asarray(distances)).tolist()
        result["synchronized"] = True
        result["status"] = "SEARCHED"
except BaseException as exc:
    result["error_type"] = type(exc).__name__
    result["error"] = str(exc)[:500]
    result["status"] = "GPU_UNAVAILABLE" if result["stage"] in ("start", "imported", "device-initialized") else "FAILED"
print("RESULT:" + json.dumps(result))
'''
STATUS = "CPU_ONLY"
if not GPU_REQUESTED:
    ev.skip("cuVS GPU search", "ATALLA_ENABLE_GPU is not 1; run this notebook in molab with a GPU to validate")
elif os.environ.get("CUDA_VISIBLE_DEVICES") in {"", "-1"}:
    ev.skip("cuVS GPU search", "CUDA_VISIBLE_DEVICES hides every GPU")
    STATUS = "GPU_UNAVAILABLE"
elif np is None:
    ev.skip("cuVS GPU search", "needs NumPy")
    STATUS = "GPU_UNAVAILABLE"
else:
    ev.data["environment"]["gpu"] = gpu_info()
    unit = lambda m: (m / np.linalg.norm(m, axis=1, keepdims=True)).astype(np.float32)
    gpu_base, gpu_queries = unit(np.asarray(base_list, dtype=np.float64)), unit(np.asarray(base_list[:40], dtype=np.float64))
    npz = WORK / "vectors.npz"
    np.savez(npz, base=gpu_base, queries=gpu_queries, k=K)
    script = WORK / "gpu_search.py"
    script.write_text(GPU_SCRIPT)
    done = run_command([sys.executable, str(script), str(npz)], timeout=600)
    line = next((x for x in done["stdout"].splitlines() if x.startswith("RESULT:")), None)
    remote = json.loads(line[7:]) if line else {"status": "GPU_UNAVAILABLE", "error": done["stderr"][-300:]}
    ev.data["extra"]["gpu_subprocess"] = {k: v for k, v in remote.items() if k not in ("neighbors", "distances")}
    if remote["status"] == "SEARCHED":
        ref_order, ref_scores, ref_sims = np_topk(gpu_base, gpu_queries, K)
        got = remote["neighbors"]
        truth_sets = []
        for qi in range(len(got)):
            cutoff = ref_scores[qi][-1] - 1e-5  # any index tied with the k-th score is an acceptable neighbor
            truth_sets.append([j for j in range(len(gpu_base)) if ref_sims[qi, j] >= cutoff])
        accepted = sum(all(n in truth_sets[qi] for n in row) for qi, row in enumerate(got)) / len(got)
        recall = recall_at_k(got, [row.tolist() for row in ref_order])
        gpu_scores = np.asarray(remote["distances"])
        ev.data["extra"]["gpu_recall_at_k"] = round(recall, 4)
        ev.check("GPU search ran, synchronized and returned k neighbors per query",
                 remote.get("synchronized") is True and all(len(r) == K for r in got))
        ev.check("GPU neighbors are within tolerance of the CPU reference (tie-aware)", accepted >= 0.99, accepted=accepted)
        ev.check("GPU recall@k against the CPU reference is at least 0.99", recall >= 0.99, recall=recall)
        ev.check("GPU inner-product scores match the reference scores", float(np.max(np.abs(gpu_scores - ref_scores))) < 1e-3)
        ev.set_backend("gpu", "cuvs-gpu", gpu=True)
        STATUS = "GPU_VALIDATED"
    elif remote["status"] == "FAILED":
        ev.check("GPU search completes after the device was initialized", False, stage=remote.get("stage"), error=remote.get("error_type"))
    else:
        ev.note("cuVS GPU search unavailable: " + str(remote.get("reason") or remote.get("error")))
        STATUS = "GPU_UNAVAILABLE"

# %% [markdown]
# ## Evidence

# %%
ev.limit("Synthetic numeric vectors: no claim about real language-embedding quality.")
ev.limit("Cosine similarity via inner product on unit vectors; the SDK's CPU path is quadratic and capped at 5000 rows.")
if STATUS == "GPU_UNAVAILABLE":
    ev.limit("GPU requested but unavailable: nothing here validates cuVS.")
ev.finalize(STATUS if not ev.failed_checks() else "FAILED")
ev.write()
print(ev.summary())
if ev.data["status"] == "FAILED":
    raise SystemExit(1)
