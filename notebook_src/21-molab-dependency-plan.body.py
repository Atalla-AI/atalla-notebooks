# %% [markdown]
# # 21 - molab dependency plan (read-only)
#
# Asks pip's own resolver, in a **dry run**, what each Atalla profile would need in *this* session, with every package that is
# already installed pinned so the plan cannot change one, then checks the answer with the SDK's canonical compatibility engine
# (`atalla.compatibility`): full requirement graph including extras and markers, wheel ABI/platform tags, hashes, origins,
# pre-existing conflicts. Nothing is installed.
#
# * Profiles planned (default `molab-native-cupy,molab-native-cuvs,full-rapids`; set `ATALLA_PROFILES` to narrow it). A blocked plan is a
#   valid, useful answer and is reported with the dependency chain that blocks it. It never edits a profile's channel.
# * `ACCEPT` means "metadata-compatible with this exact environment right now". It is **not** GPU validation.
# * `ATALLA_PLAN_NETWORK=0` skips the dry runs (no network): only the inventory checks run.
# * `ATALLA_NVIDIA_INDEX=1` also allows the official NVIDIA package index, for NVIDIA/RAPIDS package names only.
# * Needs the SDK: set `ATALLA_ALLOW_INSTALL=1` once (in place, `--no-deps`, strictly verified) if it is not installed yet.
# * Optional: `ATALLA_SNAPSHOT=<path>` compares this session with a snapshot from notebook 20.

# %%
NOTEBOOK = "21-molab-dependency-plan"

# @@PRELUDE@@

# %%
os.environ.setdefault("ATALLA_CPU_ONLY", "1")
ALLOW_SDK_INSTALL = False  # visible opt-in: set True to let this notebook add ONLY the verified atalla-ai release wheel (--no-deps) to this environment
OUTPUT_ROOT = resolve_output_root()
OUT, WORK = prepare_output(NOTEBOOK, OUTPUT_ROOT)
ev = Evidence(NOTEBOOK, "Read-only dependency plans for this environment (pip dry run + canonical verifier; nothing installed)", OUT)
ev.set_backend("cpu", "cpu", gpu=False)
atalla = require_sdk(ev, OUTPUT_ROOT, ALLOW_SDK_INSTALL)

from atalla.compatibility import inventory as plan_inventory
from atalla.compatibility import profiles as plan_profiles
from atalla.compatibility import resolver as plan_resolver
from atalla.compatibility import schema as plan_schema

# %% [markdown]
# ## Snapshot of this environment

# %%
plan_before = plan_inventory.collect_live(with_gpu=True, with_pip_check=True)
ev.check("the live snapshot is valid and self-consistent", plan_schema.validate_snapshot(plan_before) == [])
ev.check("every distribution's Requires-Dist is known (empty list = none)", all(d["requires_dist"] is not None for d in plan_before["distributions"]))
ev.check("pip check baseline recorded", plan_before["pip_check"] is not None, exit=(plan_before["pip_check"] or {}).get("exit"))
plan_given = os.environ.get("ATALLA_SNAPSHOT")
if plan_given:
    plan_notebook20 = json.loads(Path(plan_given).read_text())
    plan_problems = plan_schema.validate_snapshot(plan_notebook20)
    ev.check("the snapshot from notebook 20 is valid", not plan_problems, problems=plan_problems[:3])
    ev.data["extra"]["same_environment_as_notebook_20"] = plan_notebook20.get("fingerprints") == plan_before["fingerprints"]
    ev.data["extra"]["notebook_20_difference"] = plan_inventory.diff(plan_notebook20, plan_before)
plan_snapshot_file = OUT / "environment-snapshot.json"
plan_snapshot_file.write_text(json.dumps(plan_before, indent=1, sort_keys=True) + "\n")
ev.artifact(plan_snapshot_file, "environment-snapshot", rows=len(plan_before["distributions"]))

# %% [markdown]
# ## Dry-run plans

# %%
plan_wanted = [p.strip() for p in os.environ.get("ATALLA_PROFILES", "molab-native-cupy,molab-native-cuvs,full-rapids").split(",") if p.strip()]
plan_unknown = [p for p in plan_wanted if p not in plan_profiles.PROFILES or not plan_profiles.PROFILES[p]["packages"]]
ev.check("every requested profile exists and has installable packages", not plan_unknown, unknown=plan_unknown)
plan_results = {}
if os.environ.get("ATALLA_PLAN_NETWORK") == "0":
    ev.skip("dry-run plans", "ATALLA_PLAN_NETWORK=0")
else:
    for plan_name in [p for p in plan_wanted if p not in plan_unknown]:
        plan_results[plan_name] = plan_resolver.plan_profile(plan_before, plan_name, nvidia_index=os.environ.get("ATALLA_NVIDIA_INDEX") == "1")

plan_table = []
for plan_name, plan_one in plan_results.items():
    plan_verdict = plan_one.get("verdict", {})
    plan_status = plan_one["status"]
    ev.check(f"{plan_name}: a decision was reached and it is one of the defined states",
             plan_status in {"ACCEPT", "BLOCKED", "UNVERIFIED", "RESOLVER_FAILED"}, status=plan_status)
    ev.check(f"{plan_name}: install_allowed is true only for ACCEPT", plan_one["install_allowed"] == (plan_status == "ACCEPT"))
    ev.check(f"{plan_name}: the plan never changes a package that is already installed",
             plan_status in {"BLOCKED", "RESOLVER_FAILED"} or plan_verdict.get("baseline_unchanged") is True)
    ev.check(f"{plan_name}: the profile channel was not touched by planning", plan_one["profile_channel"] == plan_profiles.PROFILES[plan_name]["channel"])
    plan_table.append({"profile": plan_name, "channel": plan_one["profile_channel"], "status": plan_status,
                       "additions": [f"{a['name']}=={a['version']}" for a in plan_verdict.get("additions", [])],
                       "failure_class": plan_one.get("resolver", {}).get("failure_class"),
                       "why": (plan_one.get("explanation") or plan_one.get("resolver", {}).get("conflict") or [])[:6],
                       "unverified": plan_verdict.get("unverified", [])[:10],
                       "preexisting_conflicts": plan_verdict.get("preexisting", [])[:5], "plan_id": (plan_one.get("plan_record") or {}).get("plan_id")})
    plan_file = OUT / f"plan-{plan_name}.json"
    plan_file.write_text(json.dumps(plan_one, indent=1, sort_keys=True, default=str) + "\n")
    ev.artifact(plan_file, "dependency-plan")
    if plan_one.get("report"):
        plan_report_file = OUT / f"report-{plan_name}.json"
        plan_report_file.write_text(json.dumps(plan_one["report"], indent=1, sort_keys=True) + "\n")
        ev.artifact(plan_report_file, "pip-dry-run-report")

# %% [markdown]
# ## Did the dry runs leave the environment untouched?

# %%
plan_after = plan_inventory.collect_live(with_gpu=False)
if plan_results:
    ev.check("the environment is byte-for-byte the same after the dry runs (versions and metadata fingerprints)",
             plan_after["fingerprints"]["versions"] == plan_before["fingerprints"]["versions"]
             and plan_after["fingerprints"]["metadata"] == plan_before["fingerprints"]["metadata"],
             before=plan_before["fingerprints"]["versions"][:12], after=plan_after["fingerprints"]["versions"][:12])
ev.data["extra"].update({"fingerprints": plan_before["fingerprints"], "plans": plan_table,
                         "network": os.environ.get("ATALLA_PLAN_NETWORK") != "0"})
ev.limit("Dry-run plans are metadata only: nothing was installed or imported, and no GPU was used.")
ev.limit("ACCEPT does not mean the packages work on this GPU/driver; only a founder-run GPU notebook can show that.")
ev.limit("The decision is valid for this exact environment fingerprint and the index contents at this moment; re-plan after any change.")
plan_summary_file = OUT / "plans-summary.json"
plan_summary_file.write_text(json.dumps({"fingerprints": plan_before["fingerprints"], "plans": plan_table}, indent=1, sort_keys=True) + "\n")
ev.artifact(plan_summary_file, "plans-summary")
ev.finalize(success_status="PASS")
ev.write()
print(ev.summary())
for plan_row in plan_table:
    print(f"{plan_row['profile']:24} {plan_row['status']:16} channel={plan_row['channel']:12} +{len(plan_row['additions'])} packages")
    for plan_line in plan_row["why"][:3]:
        print("    ", plan_line)
