# %% [markdown]
# # 26 - dependency planner: individual and combined profiles (read-only)
# For each requirement set, runs pip's own resolver in `--dry-run` with **every installed package pinned as a constraint**, so a plan can never
# silently change torch, Triton, numba or anything else preinstalled. `ACCEPT` means "pip can satisfy it without changing a baseline package"
# (a no-op is `NOT_NEEDED`). `BLOCKED` records the exact conflict chain. With `EXPLORE_RELAXED` on, it additionally relaxes the named pins one
# at a time to *enumerate* every conflicting edge; that result is `NON_INSTALLABLE` by construction and is never a plan.
# Nothing is installed. `ACCEPT` is not GPU validation. Needs network access to the package index.

# %%
NOTEBOOK = "26-dependency-planner"
# @@PRELUDE2@@

# %%
ENABLE_NETWORK = False        # visible control: allow the dry-run resolver to contact the package index
EXPLORE_RELAXED = False       # visible control: enumerate conflict edges by relaxing pins (NON_INSTALLABLE output)
NVIDIA_INDEX = False          # visible control: also allow the NVIDIA index for NVIDIA/RAPIDS names
SETS = {"cudf": ["cudf-cu13"], "cudf-polars": ["cudf-polars-cu13"], "dask-cudf": ["dask-cudf-cu13"], "cuml": ["cuml-cu13"],
        "cugraph": ["cugraph-cu13"], "rmm": ["rmm-cu13"], "cupy": ["cupy-cuda13x"], "cuvs": ["cuvs-cu13"],
        "vllm-official": ["vllm==0.25.1"], "rapids+vllm": ["vllm==0.25.1", "cudf-cu13"]}
if os.environ.get("ATALLA_PLAN_SETS"):          # comma-separated subset of SETS
    SETS = {k: v for k, v in SETS.items() if k in os.environ["ATALLA_PLAN_SETS"].split(",")}
ev = Evidence(NOTEBOOK, "Read-only pip dry-run plans against the live baseline; ACCEPT is metadata only")
net = flag(ENABLE_NETWORK, "ATALLA_PLAN_NETWORK")
explore = flag(EXPLORE_RELAXED, "ATALLA_EXPLORE_RELAXED")
baseline = dist_versions()
ev.fact("baseline_distributions", len(baseline))
ev.fact("baseline_fingerprint", sha256_bytes(json.dumps(sorted(baseline.items()), separators=(",", ":")).encode())[:16])
ev.check("a baseline of installed distributions was read", len(baseline) > 10)
before = dict(baseline)

# %% [markdown]
# ## Plans

# %%
plans = {}
if not net:
    ev.skip("dry-run plans", "ENABLE_NETWORK off (set ENABLE_NETWORK = True or ATALLA_PLAN_NETWORK=1)")
else:
    for name, reqs in SETS.items():
        print("planning", name, flush=True)   # progress: long silent cells can lose their connection
        code, rep, text = pip_dry_run(reqs, baseline, extra_index="https://pypi.nvidia.com" if NVIDIA_INDEX or os.environ.get("ATALLA_NVIDIA_INDEX") == "1" else None)
        entry = {"requirements": reqs, "pip_exit": code}
        if rep is not None:
            inst = {re.sub(r"[-_.]+", "-", e["metadata"]["name"]).lower(): e["metadata"]["version"] for e in rep.get("install", [])}
            changed = {n: "%s->%s" % (baseline[n], v) for n, v in inst.items() if n in baseline and baseline[n] != v}
            entry.update({"status": "NOT_NEEDED" if not inst else ("BLOCKED" if changed else "ACCEPT"), "would_install": len(inst), "baseline_changes": changed})
        else:
            chain = conflict_block(text)
            entry.update({"status": "BLOCKED", "failure": "RESOLUTION_IMPOSSIBLE" if "ResolutionImpossible" in text else "RESOLVER_FAILED",
                          "conflict_chain": [sanitize(l, 220) for l in chain][:10], "blocking_pin": constrained_name(chain)})
        plans[name] = entry
        print("  ->", entry["status"], entry.get("blocking_pin") or "", flush=True)
        ev.check("%s: a defined verdict was reached" % name, entry["status"] in ("ACCEPT", "BLOCKED", "NOT_NEEDED"), status=entry["status"])
        if entry["status"] == "BLOCKED":
            ev.block("BLOCKED_DEPENDENCY", "%s cannot be installed without changing the managed baseline" % name, profile=name, blocking_pin=entry.get("blocking_pin"))
ev.fact("plans", plans)

# %% [markdown]
# ## Exploratory relaxation (NON_INSTALLABLE)

# %%
explored = {}
if explore and net:
    for name in [n for n, p in plans.items() if p.get("status") == "BLOCKED"]:
        relaxed, edges, final = [], [], None
        print("exploring", name, flush=True)
        cons = dict(baseline)
        for _ in range(30):
            code, rep, text = pip_dry_run(SETS[name], cons, 800)
            if rep is not None:
                inst = {re.sub(r"[-_.]+", "-", e["metadata"]["name"]).lower(): e["metadata"]["version"] for e in rep.get("install", [])}
                final = {"new": sum(1 for n in inst if n not in baseline), "baseline_changed": {n: "%s->%s" % (baseline[n], v) for n, v in inst.items() if n in baseline and baseline[n] != v}}
                break
            chain = conflict_block(text); pin = constrained_name(chain)
            edges.append(" | ".join(sanitize(l, 160) for l in chain)[:300])
            if not pin or pin not in cons:
                final = {"stuck": sanitize(" | ".join(chain), 300)}; break
            relaxed.append(pin); cons.pop(pin)
        explored[name] = {"INSTALLABLE": False, "label": "NON_INSTALLABLE exploratory enumeration", "relaxed_in_order": relaxed, "edges": edges, "result": final}
    ev.fact("exploratory_relaxed", explored)
elif explore:
    ev.skip("exploratory relaxation", "needs ENABLE_NETWORK")
else:
    ev.skip("exploratory relaxation", "EXPLORE_RELAXED off")

# %%
after = dist_versions()
ev.check("planning changed no installed package (before == after)", after == before)
ev.fact("installs_performed", 0)
status = ev.finalize("ACCEPT" if plans and not ev.data["blocks"] else "CPU_VALIDATED")
print(json.dumps({"status": status, "plans": {k: [v.get("status"), v.get("blocking_pin"), len(v.get("baseline_changes") or {})] for k, v in plans.items()}}))
