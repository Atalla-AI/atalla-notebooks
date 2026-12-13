# %% [markdown]
# # 22 - molab compatibility drift
#
# Compares two environment snapshots and explains what changed and why a compatibility decision changed.
#
# * A snapshot is the `environment-snapshot.json` from notebook 20 or 21 (or the evidence ZIP that contains it).
#   Set `ATALLA_SNAPSHOT_A` (earlier) and `ATALLA_SNAPSHOT_B` (later); without `ATALLA_SNAPSHOT_B` the live environment is used.
# * It reports added, removed and changed packages, **dependency-metadata changes at an unchanged version** (the case a version diff misses),
#   and which of the three fingerprints (`versions`, `metadata`, `environment`) moved.
# * With `ATALLA_PLANS_A=<notebook 21 evidence ZIP>` it re-evaluates the *same* pip dry-run reports against snapshot B with the canonical
#   verifier and lists every profile whose decision changed, with the blocking chain.
# * A built-in self-test of the drift logic always runs on clearly labelled **synthetic** snapshots. It is not an observation of molab.
# * Needs the SDK: set `ATALLA_ALLOW_INSTALL=1` once if it is not installed yet. Installs nothing else, uses no GPU, no network.

# %%
NOTEBOOK = "22-molab-compatibility-drift"

# @@PRELUDE@@

# %%
os.environ.setdefault("ATALLA_CPU_ONLY", "1")
ALLOW_SDK_INSTALL = False  # visible opt-in: set True to let this notebook add ONLY the verified atalla-ai release wheel (--no-deps) to this environment
OUTPUT_ROOT = resolve_output_root()
OUT, WORK = prepare_output(NOTEBOOK, OUTPUT_ROOT)
ev = Evidence(NOTEBOOK, "Snapshot drift and changed compatibility decisions (CPU only, read-only)", OUT)
ev.set_backend("cpu", "cpu", gpu=False)
atalla = require_sdk(ev, OUTPUT_ROOT, ALLOW_SDK_INSTALL)

import copy

from atalla.compatibility import inventory as drift_inventory
from atalla.compatibility import policy as drift_policy
from atalla.compatibility import scenarios as drift_scenarios
from atalla.compatibility import schema as drift_schema

DRIFT_MAX_MEMBER_BYTES = 20 * 1024 * 1024


def drift_read_member(path, member):
    """A JSON document from a plain file or from exactly one named member of an evidence ZIP (size-capped, no extraction to disk)."""
    path = Path(path)
    if path.suffix != ".zip":
        if path.stat().st_size > DRIFT_MAX_MEMBER_BYTES:
            raise ValueError("file too large")
        return json.loads(path.read_text())
    with zipfile.ZipFile(path) as bundle:
        if member not in bundle.namelist():
            raise ValueError(f"{member} is not in {path.name}")
        if bundle.getinfo(member).file_size > DRIFT_MAX_MEMBER_BYTES:
            raise ValueError("member too large")
        return json.loads(bundle.read(member))


def drift_decision(snapshot, report, requirements):
    verdict = drift_policy.verify_plan(snapshot, report, requirements)
    return {"status": verdict.status, "codes": sorted(verdict.codes()),
            "chains": [" -> ".join(v["chain"]) + f" ({v['code']})" for v in verdict.violations][:8]}

# %% [markdown]
# ## Self-test of the drift logic (synthetic snapshots, labelled as such)

# %%
drift_a = drift_scenarios.model_baseline()
drift_b = copy.deepcopy(drift_a)
next(d for d in drift_b["distributions"] if d["name"] == "torch")["requires_dist"] = ["numpy", "triton>=3"]  # same version, new edge
drift_inventory.seal(drift_b)
drift_c = copy.deepcopy(drift_a)
next(d for d in drift_c["distributions"] if d["name"] == "numpy")["version"] = "2.5.0"
drift_inventory.seal(drift_c)
drift_d = copy.deepcopy(drift_a)
drift_d["gpu"] = {"model": "synthetic", "compute_capability": "12.0", "memory_mib": "1", "driver": "600.0"}
drift_inventory.seal(drift_d)
ev.check("self-test: identical snapshots show no drift", drift_inventory.diff(drift_a, copy.deepcopy(drift_a))["identical"])
ev.check("self-test: a metadata change at an unchanged version is detected and only the metadata fingerprint moves",
         drift_inventory.diff(drift_a, drift_b)["metadata_changed_same_version"] == ["torch"]
         and drift_a["fingerprints"]["versions"] == drift_b["fingerprints"]["versions"]
         and drift_a["fingerprints"]["metadata"] != drift_b["fingerprints"]["metadata"])
ev.check("self-test: a version change moves the versions fingerprint", drift_a["fingerprints"]["versions"] != drift_c["fingerprints"]["versions"]
         and drift_inventory.diff(drift_a, drift_c)["changed"] == [("numpy", "2.4.6", "2.5.0")])
ev.check("self-test: a driver change moves only the environment fingerprint",
         drift_a["fingerprints"]["environment"] != drift_d["fingerprints"]["environment"]
         and drift_a["fingerprints"]["versions"] == drift_d["fingerprints"]["versions"])
drift_report = {"install": [drift_scenarios.entry("cupy-cuda13x", "14.1.1", ["numpy>=2"], file="cupy_cuda13x-14.1.1-cp313-cp313-manylinux2014_x86_64.whl")]}
drift_old = drift_decision(drift_a, drift_report, ["cupy-cuda13x"])
drift_new = drift_decision(drift_c, drift_report, ["cupy-cuda13x"])
ev.check("self-test: the same artifacts are ACCEPT on A", drift_old["status"] == "ACCEPT")
drift_capped = copy.deepcopy(drift_a)
next(d for d in drift_capped["distributions"] if d["name"] == "numpy")["version"] = "1.26.4"
drift_inventory.seal(drift_capped)
drift_flip = drift_decision(drift_capped, drift_report, ["cupy-cuda13x"])
ev.check("self-test: a numpy downgrade flips the decision to BLOCKED and names the chain",
         drift_flip["status"] == "BLOCKED" and any("cupy-cuda13x -> numpy" in c for c in drift_flip["chains"]), chains=drift_flip["chains"])

# %% [markdown]
# ## Your snapshots

# %%
drift_real = {"compared": False}
drift_path_a, drift_path_b = os.environ.get("ATALLA_SNAPSHOT_A"), os.environ.get("ATALLA_SNAPSHOT_B")
if drift_path_a:
    drift_snap_a = drift_read_member(drift_path_a, "environment-snapshot.json")
    drift_snap_b = (drift_read_member(drift_path_b, "environment-snapshot.json") if drift_path_b
                    else drift_inventory.collect_live(with_gpu=True, with_pip_check=False))
    drift_problems = drift_schema.validate_snapshot(drift_snap_a) + drift_schema.validate_snapshot(drift_snap_b)
    ev.check("both snapshots are valid and self-consistent", not drift_problems, problems=drift_problems[:4])
    if not drift_problems:
        drift_diff = drift_inventory.diff(drift_snap_a, drift_snap_b)
        drift_real = {"compared": True, "diff": {k: drift_diff[k] for k in ("added", "removed", "changed", "metadata_changed_same_version", "identical")},
                      "moved": [k for k in ("versions", "metadata", "environment") if drift_snap_a["fingerprints"][k] != drift_snap_b["fingerprints"][k]],
                      "sources": [drift_snap_a["source"], drift_snap_b["source"]]}
        drift_changes = []
        if os.environ.get("ATALLA_PLANS_A"):
            drift_plans_a = drift_read_member(os.environ["ATALLA_PLANS_A"], "plans-summary.json")
            for drift_row in drift_plans_a["plans"]:
                drift_member = f"report-{drift_row['profile']}.json"
                try:
                    drift_saved = drift_read_member(os.environ["ATALLA_PLANS_A"], drift_member)
                except ValueError:
                    drift_changes.append({"profile": drift_row["profile"], "note": "no pip report was saved for this profile (blocked or failed): nothing to re-evaluate"})
                    continue
                drift_reqs = drift_read_member(os.environ["ATALLA_PLANS_A"], f"plan-{drift_row['profile']}.json")["requirements"]
                drift_before, drift_after = drift_decision(drift_snap_a, drift_saved, drift_reqs), drift_decision(drift_snap_b, drift_saved, drift_reqs)
                drift_changes.append({"profile": drift_row["profile"], "before": drift_before["status"], "after": drift_after["status"],
                                      "changed": drift_before != drift_after, "why": drift_after["chains"]})
            drift_real["decision_changes"] = drift_changes
            ev.check("every re-evaluated decision is a defined state", all(c.get("after", "ACCEPT") in {"ACCEPT", "BLOCKED", "UNVERIFIED"} for c in drift_changes))
else:
    ev.skip("comparison of your snapshots", "ATALLA_SNAPSHOT_A is not set (the self-test above still ran)")
drift_file = OUT / "drift-report.json"
drift_file.write_text(json.dumps({"real": drift_real, "synthetic_self_test_only": not drift_real["compared"]}, indent=1, sort_keys=True, default=str) + "\n")
ev.artifact(drift_file, "drift-report")
ev.data["extra"] = drift_real
ev.limit("The self-test uses synthetic snapshots. Only the section 'Your snapshots' says anything about a real environment.")
ev.limit("Re-evaluation applies the same saved pip reports to snapshot B; it does not re-run pip, so index changes are not seen (use notebook 21).")
ev.finalize(success_status="PASS")
ev.write()
print(ev.summary())
print(json.dumps(drift_real, indent=1, default=str)[:3000])
