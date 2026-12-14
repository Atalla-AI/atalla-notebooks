# %% [markdown]
# # 34 - release evidence export with fail-closed admissibility gates
# Collects the `evidence.json` files produced by notebooks 25-33 in this session, re-hashes them, checks each against the admission rules, and exports one ZIP
# with a manifest. **The verdict is conservative:** a notebook that failed, a claim without a measurement behind it, a missing notebook, or any vLLM/native-wheel
# status other than a real validation makes the corresponding gate `NOT_ADMISSIBLE`. Exporting evidence never publishes anything and never grants a release.

# %%
NOTEBOOK = "34-release-evidence-export"
# @@PRELUDE2@@

# %%
ev = Evidence(NOTEBOOK, "Evidence export and admissibility gates")
root = ev.out.parent
found = {}
for p in sorted(root.glob("*/evidence.json")):
    if p.parent.name == NOTEBOOK: continue
    try:
        found[p.parent.name] = (json.loads(p.read_text()), sha256_file(p))
    except (OSError, ValueError):
        ev.check("%s evidence is readable JSON" % p.parent.name, False)
ev.fact("notebooks_found", sorted(found))
EXPECTED = ["25-live-environment-inventory", "26-dependency-planner", "27-native-sm120-build-and-reproducibility", "28-vllm-source-build-preflight", "29-wheel-audit-and-guarded-install",
            "30-transformers-gpu-reference-inference", "31-streaming-structured-tools-cancel", "32-gpu-data-and-inference-coexistence", "33-local-transport-contract-and-notebook-chat"]
ev.fact("missing_notebooks", [n for n in EXPECTED if n not in found])
problems = {}
for name, (d, h) in found.items():
    p = []
    if d.get("schema") != "atalla.series2-evidence/1": p.append("unknown schema")
    if d.get("status") not in STATUSES: p.append("undefined status")
    if d.get("status") == "FAILED" or d.get("failed"): p.append("has failed checks")
    if d.get("status") in ("GPU_VALIDATED", "TRANSFORMERS_GPU_VALIDATED") and not (d.get("n_checks", 0) > 0 and d.get("n_passed") == d.get("n_checks")): p.append("GPU claim without all checks passing")
    if d.get("status") == "TRANSFORMERS_GPU_VALIDATED" and "vllm" not in json.dumps(d.get("facts", {})).lower(): p.append("reference-backend claim does not state it is not vLLM")
    if re.search(r"hf_[A-Za-z0-9]{8,}|ghp_[A-Za-z0-9]{8,}|https?://[^\s\"']*token=", json.dumps(d)): p.append("possible credential in evidence")
    problems[name] = p
    ev.check("%s: evidence is admissible as recorded" % name, not p, problems=p)
def status_of(n): return found.get(n, ({}, ""))[0].get("status", "NOT_RUN")
f = lambda n, k: found.get(n, ({}, ""))[0].get("facts", {}).get(k)
gates = {
    "dependency_governance_plans": "ADMISSIBLE_AS_PLAN_ONLY" if status_of("26-dependency-planner") in ("ACCEPT", "BLOCKED") and not problems.get("26-dependency-planner") else "NOT_ADMISSIBLE",
    "native_sm120_same_bytes": "NOT_ADMISSIBLE" if status_of("27-native-sm120-build-and-reproducibility") not in ("GPU_VALIDATED",) else "EXPERIMENTAL_ONLY (no round-trip, no portability audit, no release)",
    "reproducible_build": "EXPERIMENTAL: %s" % (f("27-native-sm120-build-and-reproducibility", "reproducibility_verdict") or "UNKNOWN"),
    "transformers_reference_inference": "ADMISSIBLE_AS_REFERENCE_ONLY" if status_of("30-transformers-gpu-reference-inference") == "TRANSFORMERS_GPU_VALIDATED" and not problems.get("30-transformers-gpu-reference-inference") else "NOT_ADMISSIBLE",
    "vllm_sm120_validated": "NOT_ADMISSIBLE (INFERENCE_NOT_RUN: no vLLM was built or run)",
    "native_inference_wheel_release": "NOT_ADMISSIBLE",
    "compatibility_rate_over_90_percent": "NOT_ADMISSIBLE (needs >=20 distinct cases across >=3 fresh snapshots)"}
ev.fact("gates", gates)
ev.check("no gate that depends on vLLM is marked admissible", not any(k.startswith(("vllm", "native_inference")) and v.startswith("ADMISSIBLE") for k, v in gates.items()))
manifest = {"schema": "atalla.series2-export/1", "created": utc_now(), "evidence": {n: {"sha256": h, "status": d["status"], "checks": "%s/%s" % (d.get("n_passed"), d.get("n_checks"))} for n, (d, h) in found.items()}, "gates": gates}
(ev.out / "export-manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
with zipfile.ZipFile(ev.out / "release-evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.write(ev.out / "export-manifest.json", "export-manifest.json")
    for n in found: z.write(root / n / "evidence.json", "%s/evidence.json" % n)
ev.artifact(ev.out / "release-evidence.zip", "export-zip")
status = ev.finalize("CPU_VALIDATED")
print(json.dumps({"status": status, "export_zip_sha256": ev.data["artifacts"][0]["sha256"], "gates": gates}))
