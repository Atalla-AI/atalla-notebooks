# %% [markdown]
# # 09 - Data profiling and quality (CPU checks, marimo notebook on Python 3.13)
#
# Runs the real `atalla.quality.assess.assess` on a deterministic synthetic support-ticket CSV and
# cross-checks every headline number with independent Polars, DuckDB and pure-Python counts.
#
# * Default run: tiny, CPU only. Set `ATALLA_ALLOW_INSTALL=1` to let the notebook
#   install the pinned `atalla-ai` commit into an isolated folder (never into the system Python).
# * Earlier failure fixed here: the previous notebook 09 ran `from atalla...` after skipping the
#   install, so it died with `ModuleNotFoundError`. This version verifies the SDK first and reports
#   `DEPENDENCY_BLOCKED` with a reproducible command instead.
# * PASS is scoped to: the SDK's read-only assessment of this synthetic CSV on the CPU.
#   Nothing here claims anonymization, GPU execution or real-data quality.

# %%
NOTEBOOK = "09-data-profiling-and-quality"

# @@PRELUDE@@

# %%
import csv
import random

ALLOW_SDK_INSTALL = False  # visible opt-in: set True to let this notebook add ONLY the verified atalla-ai release wheel (--no-deps) to this environment
OUTPUT_ROOT = resolve_output_root()
OUT, WORK = prepare_output(NOTEBOOK, OUTPUT_ROOT)
ev = Evidence(NOTEBOOK, "cpu: SDK assess() on synthetic tickets, cross-checked with Polars and DuckDB", OUT)
ev.set_backend("cpu", "cpu", gpu=False)
atalla = require_sdk(ev, OUTPUT_ROOT, ALLOW_SDK_INSTALL)  # stops with DEPENDENCY_BLOCKED evidence if unusable
print("SDK:", ev.data["sdk"])

# %% [markdown]
# ## Deterministic fixture
# Counts below are derived by plain Python from the exact rows written to the CSV, so they do not
# depend on the SDK, Polars or DuckDB.

# %%
SEED = 20261212
rng = random.Random(SEED)
syllables = ["ka", "lo", "mi", "ra", "te", "vu", "no", "si", "pe", "da", "fu", "ge"]
vocabulary = sorted({a + b + c for a in syllables for b in syllables for c in syllables[:6]})
rng.shuffle(vocabulary)


def sentence(words=18):
    return " ".join(rng.sample(vocabulary, words))


categories = ["billing"] * 120 + ["technical"] * 50 + ["account"] * 20 + ["other"] * 10
rng.shuffle(categories)
rows = []
for number, category in enumerate(categories, start=1):
    rows.append({"ticket_id": number, "category": category, "customer_message": sentence(),
                 "agent_reply": sentence(10), "priority_score": round(rng.uniform(1, 5), 2)})

plan = list(range(len(rows)))
rng.shuffle(plan)
dup_sources, near_sources, email_rows, phone_rows, null_rows, blank_rows, null_reply_rows, outlier_rows = (
    plan[0:12], plan[12:17], plan[17:27], plan[27:33], plan[33:39], plan[39:47], plan[47:52], plan[52:56])
for i in email_rows:
    rows[i]["customer_message"] += f" contact user{i}@example.org please"
for i in phone_rows:
    rows[i]["customer_message"] += f" call 415-555-{1000 + i:04d} today"
for i in null_rows:
    rows[i]["customer_message"] = None
for i in blank_rows:
    rows[i]["agent_reply"] = "   "
for i in null_reply_rows:
    rows[i]["agent_reply"] = None
for i in outlier_rows:
    rows[i]["priority_score"] = 9999.0
rows[plan[56]]["customer_message"] = "Привет, 你好 – café ünïcode ticket " + sentence(12)
sources_snapshot = [dict(r) for r in rows]

# exact duplicates (same ticket_id too) and lexical near duplicates (one word appended)
for i in dup_sources:
    rows.append(dict(sources_snapshot[i]))
for i in near_sources:
    near = dict(sources_snapshot[i])
    near["ticket_id"] = len(rows) + 1
    near["customer_message"] = (near["customer_message"] or "") + " thanks"
    rows.append(near)
# the fixture is only honest if near-duplicate sources have text to be near
if not all(sources_snapshot[i]["customer_message"] for i in near_sources):
    raise SystemExit("fixture error: a near-duplicate source has no text")

DATA = WORK / "tickets.csv"
with open(DATA, "w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
ev.input("tickets.csv", DATA, rows=len(rows))
print("rows written:", len(rows))

# %% [markdown]
# ## Independent expectations (pure Python)

# %%
import re as _re


def plain_expectations(rows):
    messages = [r["customer_message"] for r in rows]
    unique_rows = {tuple(r.items()) for r in rows}
    def shingle(text):
        words = _re.findall(r"\w+", (text or "").lower())
        if not words:
            return set()
        return {" ".join(words[i:i + 3]) for i in range(max(1, len(words) - 2))}

    sets = [shingle(m) for m in messages]
    near = set()
    for a in range(len(rows)):
        if not sets[a]:
            continue
        for b in range(a + 1, len(rows)):
            if sets[b] and len(sets[a] & sets[b]) / len(sets[a] | sets[b]) >= 0.8:
                near.add((a, b))
    classes = {}
    for r in rows:
        classes[r["category"]] = classes.get(r["category"], 0) + 1
    text_blob = [str(r[c]) for r in rows for c in ("customer_message", "agent_reply") if r[c] is not None]
    return {
        "rows": len(rows),
        "duplicate_rows": len(rows) - len(unique_rows),
        "null_message": sum(r["customer_message"] is None for r in rows),
        "null_reply": sum(r["agent_reply"] is None for r in rows),
        "blank_reply": sum(r["agent_reply"] is not None and r["agent_reply"].strip() == "" for r in rows),
        "emails": sum(len(_re.findall(r"[\w.+-]+@example\.org", t)) for t in text_blob),
        "phones": sum(len(_re.findall(r"\b\d{3}-\d{3}-\d{4}\b", t)) for t in text_blob),
        "outliers": sum(r["priority_score"] > 1000 for r in rows),
        "classes": classes,
        "near_pairs": near,
    }


expected = plain_expectations(rows)
print({k: v for k, v in expected.items() if k != "near_pairs"}, "near pairs:", len(expected["near_pairs"]))

# %% [markdown]
# ## Real SDK assessment (read-only)

# %%
before_hash = sha256_file(DATA)
before_listing = sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in WORK.iterdir())
from atalla.quality.assess import assess

report = ev.guarded("assess", assess, DATA, "category", "customer_message")
after_hash = sha256_file(DATA)
after_listing = sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in WORK.iterdir())

ev.check("assess() returned a report", isinstance(report, dict))
report = report or {"profile": {"column_stats": []}, "pii_candidates": {}, "outliers": {},
                    "imbalance": None, "near_duplicates": []}
profile = report["profile"]
stats = {c["name"]: c for c in profile.get("column_stats", [])}

# %% [markdown]
# ## Checks: SDK vs independent counts

# %%
import duckdb
import polars as pl

frame = pl.read_csv(DATA, infer_schema_length=10_000)
con = duckdb.connect()
duck = con.execute(
    "SELECT count(*), count(customer_message), count(agent_reply) FROM read_csv(?, header=true)",
    [str(DATA)]).fetchone()
duck_distinct = con.execute(
    "SELECT count(*) FROM (SELECT DISTINCT * FROM read_csv(?, header=true))", [str(DATA)]).fetchone()[0]
duck_classes = dict(con.execute(
    "SELECT category, count(*) FROM read_csv(?, header=true) GROUP BY 1", [str(DATA)]).fetchall())
con.close()

ev.check("row count: SDK == plain == polars == duckdb",
         profile.get("rows") == expected["rows"] == frame.height == duck[0], sdk=profile.get("rows"))
ev.check("exact duplicate rows: SDK == plain == polars == duckdb",
         profile.get("duplicate_rows") == expected["duplicate_rows"] == frame.height - frame.unique().height
         == duck[0] - duck_distinct, sdk=profile.get("duplicate_rows"), plain=expected["duplicate_rows"])
ev.check("null customer_message count matches",
         stats.get("customer_message", {}).get("nulls") == expected["null_message"]
         == frame["customer_message"].null_count() == duck[0] - duck[1])
ev.check("null agent_reply count matches",
         stats.get("agent_reply", {}).get("nulls") == expected["null_reply"]
         == frame["agent_reply"].null_count() == duck[0] - duck[2])
ev.check("blank (whitespace-only) reply count matches",
         stats.get("agent_reply", {}).get("blank") == expected["blank_reply"])
sdk_classes = {c["value"]: c["count"] for c in (report["imbalance"] or {}).get("classes", [])}
polars_classes = dict(frame.group_by("category").len().rows())
ev.check("category distribution: SDK == plain == polars == duckdb",
         sdk_classes == expected["classes"] == polars_classes == duck_classes, sdk=sdk_classes)
counts = sorted(expected["classes"].values())
ev.check("imbalance ratio is majority/minority",
         abs(((report["imbalance"] or {}).get("majority_to_minority") or 0) - counts[-1] / counts[0]) < 1e-9)
pii = report["pii_candidates"]
ev.check("EMAIL candidates equal injected+counted emails", pii.get("EMAIL", 0) == expected["emails"],
         sdk=pii.get("EMAIL"), plain=expected["emails"])
ev.check("PHONE candidates equal injected+counted phones", pii.get("PHONE", 0) == expected["phones"],
         sdk=pii.get("PHONE"), plain=expected["phones"])
ev.check("no unexpected PII kinds on clean fixture", set(pii) <= {"EMAIL", "PHONE"}, kinds=sorted(pii))
ev.check("outlier structure: injected extremes are the IQR outliers",
         report["outliers"].get("priority_score", {}).get("count") == expected["outliers"],
         sdk=report["outliers"].get("priority_score", {}).get("count"), plain=expected["outliers"])
sdk_near = {(p["row"], p["other_row"]) for p in report["near_duplicates"] or []}
ev.check("near-duplicate pairs match brute-force Jaccard >= 0.8 reference",
         sdk_near == expected["near_pairs"], sdk=len(sdk_near), reference=len(expected["near_pairs"]))
ev.check("read-only: CSV SHA-256 unchanged", before_hash == after_hash)
ev.check("read-only: no files created or modified next to the CSV", before_listing == after_listing)

# %% [markdown]
# ## Limits and error paths

# %%
from atalla.exceptions import AtallaError

big = WORK / "big.csv"
with open(big, "w", newline="", encoding="utf-8") as handle:
    handle.write("ticket_id,category,customer_message\n")
    for n in range(20_001):
        handle.write(f"{n},c{n % 3},message number {n}\n")
big_report = ev.guarded("assess above near-duplicate limit", assess, big, "category", "customer_message")
ev.check("near-duplicate scan is skipped (and says so) above the row limit",
         bool(big_report) and big_report["near_duplicates"] is None
         and any("skipped" in n for n in big_report["notes"]))


def raises(function, *args):
    try:
        function(*args)
    except AtallaError:
        return True
    except Exception:
        return False
    return False


ev.check("missing file raises an AtallaError", raises(assess, WORK / "missing.csv"))
(WORK / "notes.txt").write_text("not a dataset")
ev.check("unsupported file type raises an AtallaError", raises(assess, WORK / "notes.txt"))
ev.check("unknown label column raises an AtallaError", raises(assess, DATA, "no_such_column"))
ev.skip("optional cuDF profiling experiment", "cuDF is blocked by this environment's protected packages (see notebook 26); the GPU stage below uses CuPy and RMM through the SDK worker instead")

# %% [markdown]
# ## Evidence

# %%
summary_path = WORK / "profile-summary.json"
summary_path.write_text(json.dumps({
    "rows": profile.get("rows"), "duplicate_rows": profile.get("duplicate_rows"),
    "pii_candidates": pii, "classes": sdk_classes, "near_pairs": len(sdk_near),
    "outliers": {k: v["count"] for k, v in report["outliers"].items()},
}, indent=2, sort_keys=True))
ev.artifact(summary_path, "profile-summary", rows=None)
ev.limit("PII detection is pattern based (e-mail, phone and a few more); it is not anonymization.")
ev.limit("Synthetic data only; says nothing about real-data quality or GPU behavior.")
ev.finalize("PASS")
ev.write()
print(ev.summary())
