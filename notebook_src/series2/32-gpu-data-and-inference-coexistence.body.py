# %% [markdown]
# # 32 - GPU data engineering and inference in one process (coexistence)
# Runs Atalla-style GPU data operations (CuPy exact dedupe, cuVS brute-force neighbours) and a Transformers generation **in the same Python process
# and on the same GPU**, interleaved, each checked against an independent CPU reference. Proves the already-installed stacks coexist for this
# bounded case; it says nothing about cuDF/cuML/cuGraph (blocked, see notebook 26) or about vLLM (not installed). VRAM is measured before/after.

# %%
NOTEBOOK = "32-gpu-data-and-inference-coexistence"
# @@PRELUDE2@@

# %%
ENABLE_GPU = False
ALLOW_INFERENCE = False
MODEL_DIR = "/tmp/atalla-hf-qwen05b"
ev = Evidence(NOTEBOOK, "CuPy/cuVS + Transformers in one process; installed stacks only")
g, inf = flag(ENABLE_GPU, "ATALLA_ENABLE_GPU"), flag(ALLOW_INFERENCE, "ATALLA_ALLOW_INFERENCE")
if not (g and inf):
    ev.skip("coexistence run", "needs ENABLE_GPU and ALLOW_INFERENCE")
    print(json.dumps({"status": ev.finalize("NOT_RUN")}))
elif not (Path(MODEL_DIR) / "model.safetensors").exists():
    ev.block("MODEL_NOT_DOWNLOADED", "run notebook 30 first")
    print(json.dumps({"status": ev.finalize()}))
else:
    import gc, numpy as np, torch, cupy as cp
    from cuvs.neighbors import brute_force
    from transformers import AutoTokenizer, AutoModelForCausalLM
    rng = np.random.default_rng(11)
    keys = rng.integers(0, 3000, 100_000, dtype=np.int64); X = rng.standard_normal((2048, 32)).astype(np.float32); Q = X[:32] + 0.01 * rng.standard_normal((32, 32)).astype(np.float32)
    def data_ops():
        u = cp.asnumpy(cp.unique(cp.asarray(keys))); cp.cuda.Stream.null.synchronize()
        d, nn = brute_force.search(brute_force.build(cp.asarray(X), metric="sqeuclidean"), cp.asarray(Q), 5); cp.cuda.Stream.null.synchronize()
        nn = cp.asnumpy(cp.asarray(nn)); ref = np.argsort(((Q[:, None, :] - X[None]) ** 2).sum(-1), axis=1)[:, :5]
        return bool(np.array_equal(u, np.unique(keys))), float(np.mean([len(set(a) & set(b)) / 5 for a, b in zip(nn, ref)]))
    ok, recall = data_ops(); ev.check("data operations before the model are correct", ok and recall >= 0.999, recall=recall)
    torch.cuda.synchronize(); free0, total = torch.cuda.mem_get_info()
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, trust_remote_code=False).to("cuda").eval()
    enc = tok(tok.apply_chat_template([{"role": "user", "content": "Name one use of deduplication."}], tokenize=False, add_generation_prompt=True), return_tensors="pt").to("cuda")
    with torch.inference_mode(): o1 = model.generate(**enc, do_sample=False, max_new_tokens=24, pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize(); text1 = tok.decode(o1[0, enc.input_ids.shape[1]:], skip_special_tokens=True)
    ok2, recall2 = data_ops(); ev.check("data operations WITH the model resident are still correct", ok2 and recall2 >= 0.999, recall=recall2)
    with torch.inference_mode(): o2 = model.generate(**enc, do_sample=False, max_new_tokens=24, pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    ev.check("generation after data operations equals generation before them (deterministic)", bool((o1 == o2).all()) and len(text1.strip()) > 3, text=sanitize(text1, 100))
    free1, _ = torch.cuda.mem_get_info(); ev.fact("vram_free_mib_before_after_model", [free0 >> 20, free1 >> 20]); ev.fact("vram_total_mib", total >> 20)
    ev.check("both stacks stayed within a bounded share of VRAM (< 3 GiB used by this notebook)", (free0 - free1) < 3 * 2**30, used_mib=(free0 - free1) >> 20)
    del model, enc, o1, o2; gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    ok3, recall3 = data_ops(); ev.check("data operations after unloading the model are correct", ok3 and recall3 >= 0.999)
    ev.fact("scope", "cupy 14.x + cuvs 26.6 + torch/transformers installed stacks; not cuDF/cuML/cuGraph; not vLLM")
    print(json.dumps({"status": ev.finalize("TRANSFORMERS_GPU_VALIDATED"), "text": sanitize(text1, 100)}))
