# %% [markdown]
# # 10 - Deduplication and privacy (CPU checks, marimo notebook on Python 3.13)
#
# * Exact duplicates: the SDK's first-occurrence rule is compared with an independent pure-Python
#   reference that uses full-value equality (never a hash), including NaN, -0.0, null and Unicode.
# * Near duplicates: the SDK's MinHash/LSH finder is **lexical** (word shingles), not semantic.
#   Its pairs are verified against an exact all-pairs Jaccard reference.
# * PII: pattern-based candidates only. Positive, negative and *documented-limitation* cases are
#   checked. Nothing here anonymizes data. Sensitive-looking values are synthetic and never printed.

# %%
NOTEBOOK = "10-deduplication-and-privacy"

# @@PRELUDE@@

# %%
if os.environ.get("ATALLA_ENABLE_GPU") != "1":  # the GPU opt-in must not be cancelled by this default
    os.environ.setdefault("ATALLA_CPU_ONLY", "1")
ALLOW_SDK_INSTALL = False  # visible opt-in: set True to let this notebook add ONLY the verified atalla-ai release wheel (--no-deps) to this environment
OUTPUT_ROOT = resolve_output_root()
OUT, WORK = prepare_output(NOTEBOOK, OUTPUT_ROOT)
ev = Evidence(NOTEBOOK, "cpu: exact/near deduplication and PII candidates vs independent references", OUT)
ev.set_backend("cpu", "cpu", gpu=False)
atalla = require_sdk(ev, OUTPUT_ROOT, ALLOW_SDK_INSTALL)

import math
import random

import polars as pl

from atalla import Dataset, Pipeline
from atalla.ai import similarity
from atalla.security import redaction
from atalla.transforms import tabular
from atalla.transforms.tabular import ROW_ID

# %% [markdown]
# ## A. Exact duplicates vs an independent reference


# %%
def canon(value):
    """Full-value identity: NaN equals NaN, -0.0 equals 0.0, null equals null, text is exact."""
    if value is None:
        return ("null",)
    if isinstance(value, float):
        return ("nan",) if math.isnan(value) else ("num", value + 0.0)
    return (type(value).__name__, value)


def reference_first_occurrence(records, columns):
    seen, kept, dropped = {}, [], []
    for index, record in enumerate(records):
        key = tuple(canon(record[c]) for c in columns)
        if key in seen:
            dropped.append(index)
        else:
            seen[key] = index
            kept.append(index)
    return kept, dropped


edge_records = [
    {"x": 0.0, "s": "é"}, {"x": -0.0, "s": "é"}, {"x": float("nan"), "s": "a"},
    {"x": float("nan"), "s": "a"}, {"x": None, "s": None}, {"x": None, "s": None},
    {"x": 1.0, "s": "b"}, {"x": 1.0, "s": "b"}, {"x": 1.0, "s": "B"},
]
rng = random.Random(1212)
pool_x = [0.0, -0.0, float("nan"), None, 1.5, 2.5]
pool_s = ["a", "A", "é", "é", None, "", " ", "你好"]
big_records = [{"x": rng.choice(pool_x), "s": rng.choice(pool_s)} for _ in range(3000)]

for label, records in (("edge", edge_records), ("random-3000", big_records)):
    frame = pl.DataFrame(records, schema={"x": pl.Float64, "s": pl.String}).with_row_index(ROW_ID)
    for columns in (["x"], ["s"], ["x", "s"]):
        kept, dropped = tabular.dedupe_exact(frame, columns)
        ref_kept, ref_dropped = reference_first_occurrence(records, columns)
        ev.check(f"exact dedupe {label} {columns}: kept ids == reference (stable first occurrence)",
                 kept[ROW_ID].to_list() == ref_kept, kept=kept.height, reference=len(ref_kept))
        ev.check(f"exact dedupe {label} {columns}: rejected ids == reference",
                 dropped[ROW_ID].to_list() == ref_dropped)
        sample_kept = {tuple(canon(records[i][c]) for c in columns) for i in kept[ROW_ID].to_list()}
        ev.check(f"exact dedupe {label} {columns}: every kept key is distinct by full-value equality",
                 len(sample_kept) == kept.height)

normalized = tabular.normalize_text(
    pl.DataFrame({"s": ["é", "é"]}).with_row_index(ROW_ID), ["s"], "NFC")
kept_nfc, _ = tabular.dedupe_exact(normalized, ["s"])
raw_kept, _ = tabular.dedupe_exact(pl.DataFrame({"s": ["é", "é"]}).with_row_index(ROW_ID), ["s"])
ev.check("policy: exact dedupe is code-point exact; NFC normalization first makes them collide",
         raw_kept.height == 2 and kept_nfc.height == 1)

# %% [markdown]
# ## B. The same through a real pipeline (`Pipeline.remove_duplicates`) with rejection audit

# %%
import json as _json

workspace = WORK / "ws"
workspace.mkdir()
people = [{"ticket": i, **r} for i, r in enumerate(edge_records * 4)]
data_path = workspace / "tickets.parquet"
pl.DataFrame(people, schema={"ticket": pl.Int64, "x": pl.Float64, "s": pl.String}).write_parquet(data_path)
ev.input("tickets.parquet", data_path, rows=len(people))

pipeline = (Pipeline(engine="cpu", pipeline_id="nb10-exact")
            .load(Dataset.from_parquet(data_path)).remove_duplicates(["x", "s"])
            .export("deduped.parquet"))
run_result = ev.guarded("pipeline execute", pipeline.execute, workspace)
if run_result:
    kept_tickets = pl.read_parquet(workspace / "deduped.parquet")["ticket"].to_list()
    ref_kept, ref_dropped = reference_first_occurrence(people, ["x", "s"])
    ev.check("pipeline exact dedupe keeps exactly the reference rows, in order", kept_tickets == ref_kept)
    run_dir = workspace / "runs" / run_result["run_id"]
    rejections = [_json.loads(line) for line in (run_dir / "rejections.jsonl").read_text().splitlines()]
    ev.check("rejection records carry row id, node id and reason",
             all({"row_id", "node_id", "reason"} <= set(r) for r in rejections)
             and {r["reason"] for r in rejections} == {"exact_duplicate"})
    ev.check("kept + rejected row ids partition the input exactly",
             sorted(kept_tickets + [r["row_id"] for r in rejections]) == list(range(len(people))))
    ev.check("report says which backend ran", run_result["backends"] == ["polars-cpu"], backends=run_result["backends"])

# %% [markdown]
# ## C. Near duplicates are lexical


# %%
def shingles(text, size=3):
    words = re.findall(r"\w+", (text or "").lower())
    if not words:
        return set()
    return {" ".join(words[i:i + size]) for i in range(max(1, len(words) - size + 1))}


def reference_pairs(texts, threshold):
    sets = [shingles(t) for t in texts]
    found = {}
    for a in range(len(texts)):
        for b in range(a + 1, len(texts)):
            if sets[a] and sets[b]:
                score = len(sets[a] & sets[b]) / len(sets[a] | sets[b])
                if score >= threshold:
                    found[(a, b)] = score
    return found


rng = random.Random(77)
words = [f"w{n}x" for n in range(500)]
texts = []
for _ in range(60):
    base_text = " ".join(rng.sample(words, 20))
    texts.append(base_text)
    if rng.random() < 0.4:
        texts.append(base_text + " extra")  # one appended word: Jaccard ~0.95
    if rng.random() < 0.2:
        swapped = base_text.split()
        swapped[3] = "changed"
        texts.append(" ".join(swapped))  # one replaced word: Jaccard ~0.67
texts += [None, "", "   ", "the quick brown fox jumps over the lazy dog today"]
texts += ["how do i reset my password", "i forgot my login credentials please help"]
sdk_pairs = {(a, b): s for a, b, s in similarity.near_pairs(texts, 0.8)}
ref_pairs = reference_pairs(texts, 0.8)
ev.check("every SDK near pair is a true pair (precision 1.0) with the exact Jaccard score",
         all(k in ref_pairs and abs(ref_pairs[k] - v) < 1e-12 for k, v in sdk_pairs.items()),
         sdk=len(sdk_pairs), reference=len(ref_pairs))
strong = {k for k, v in ref_pairs.items() if v >= 0.9}
ev.check("LSH finds every pair with Jaccard >= 0.9 on this fixture", strong <= set(sdk_pairs),
         strong=len(strong))
ev.data["extra"]["near_recall_at_0.8"] = round(len(set(sdk_pairs) & set(ref_pairs)) / max(1, len(ref_pairs)), 4)
paraphrase = (len(texts) - 2, len(texts) - 1)
ev.check("a paraphrase is NOT matched: the finder is lexical, not semantic", paraphrase not in sdk_pairs)
ev.check("null, empty and whitespace texts never pair",
         not any(texts[i] in (None, "", "   ") for pair in sdk_pairs for i in pair))

# %% [markdown]
# ## D. PII candidates: positives, negatives and documented limits

# %%
CASES = [
    ("email", "write to jane.doe+tag@example.org now", ["EMAIL"], "positive"),
    ("phone intl", "call +1 415-555-0134 today", ["PHONE"], "positive"),
    ("ssn", "ssn 123-45-6789 on file", ["US_SSN"], "positive"),
    ("card luhn ok", "card 4111 1111 1111 1111 ok", ["CREDIT_CARD"], "positive"),
    ("ipv4", "host 192.168.1.20 down", ["IPV4"], "positive"),
    ("api key", "key sk-abcdefghijklmnop1234 leaked", ["API_KEY"], "positive"),
    ("order number", "order 12345 shipped", [], "negative"),
    ("card luhn bad", "card 4111 1111 1111 1112 ok", ["PHONE"], "known-false-positive"),  # not a card, but digit groups look like a phone
    ("clock time", "meeting at 10:30 sharp", [], "negative"),
    ("person + address", "Alice Johnson lives at 12 Main Street, Springfield", [], "limitation"),
    ("non-latin name", "Свяжитесь с Иваном", [], "limitation"),
    ("free-form secret", "the password is hunter2", [], "limitation"),
    ("version looks like ip", "build 10.2.3.4 deployed", ["IPV4"], "known-false-positive"),
]
observed = {case_name: sorted({k for _, _, k in redaction.find(text)}) for case_name, text, _, _ in CASES}
for case_name, text, expected_kinds, category in CASES:
    ev.check(f"pii {category}: {case_name}", observed[case_name] == expected_kinds, observed=observed[case_name])
ev.data["extra"]["pii_case_categories"] = {c: sum(1 for x in CASES if x[3] == c) for c in
                                           ("positive", "negative", "limitation", "known-false-positive")}

mask = redaction.Redactor("mask")
masked = mask.redact("mail jane@example.org or 415-555-0134")
ev.check("mask mode removes the original values", "jane@example.org" not in masked and "0134" not in masked)
pseudo = redaction.Redactor("pseudonymize")
token_text = pseudo.redact("jane@example.org wrote; jane@example.org again")
ev.check("pseudonymize reuses one token per value and restores through the vault",
         token_text.count("<EMAIL_1>") == 2
         and redaction.restore(token_text, pseudo.vault) == "jane@example.org wrote; jane@example.org again")
try:
    redaction.Redactor("hash")
    needs_key = False
except ValueError:
    needs_key = True
ev.check("hash mode refuses to run without a secret key", needs_key)
hashed = redaction.Redactor("hash", b"nb10-test-key").redact("jane@example.org")
ev.check("hash mode is deterministic and non-reversible-looking",
         hashed == redaction.Redactor("hash", b"nb10-test-key").redact("jane@example.org")
         and "jane" not in hashed and hashed != redaction.Redactor("hash", b"other").redact("jane@example.org"))

pii_workspace = WORK / "pii"
pii_workspace.mkdir()
pii_rows = [{"ticket": 1, "text": "contact jane@example.org or 415-555-0134"},
            {"ticket": 2, "text": "no sensitive values here"},
            {"ticket": 3, "text": "Alice Johnson, 12 Main Street (a name and address: NOT detected)"},
            {"ticket": 4, "text": None}]
pii_path = pii_workspace / "messages.parquet"
pl.DataFrame(pii_rows, schema={"ticket": pl.Int64, "text": pl.String}).write_parquet(pii_path)
pii_pipeline = (Pipeline(engine="cpu", pipeline_id="nb10-pii").load(Dataset.from_parquet(pii_path))
                .detect_pii(["text"]).redact_pii(["text"], mode="mask").export("safe.parquet"))
pii_result = ev.guarded("pii pipeline", pii_pipeline.execute, pii_workspace)
if pii_result:
    safe = pl.read_parquet(pii_workspace / "safe.parquet")
    joined = " ".join(v for v in safe["text"].to_list() if v)
    ev.check("exported text contains no e-mail or phone", "jane@example.org" not in joined and "0134" not in joined)
    ev.check("PII candidates counted by the report", pii_result["pii_candidates"] == {"EMAIL": 2, "PHONE": 2},
             found=pii_result["pii_candidates"])
    ev.note("The report counts candidates once per detect_pii/redact_pii node, so using both "
            "doubles the totals (1 e-mail + 1 phone -> 2 + 2). Counts are candidates, not records.")
    ev.check("undetected name and address pass through unchanged (documented limit)",
             "Alice Johnson" in joined)
    ev.check("all retained ids are present and nulls stay null",
             safe["ticket"].to_list() == [1, 2, 3, 4] and safe["text"][3] is None)
    ev.check("the SDK's own report states the output is not anonymized",
             any("not anonymized" in line for line in pii_result["limitations"]))

# %% [markdown]
# ## Evidence

# %%
ev.limit("Exact deduplication is code-point exact; normalize first if canonically equal text should merge.")
ev.limit("Near-duplicate detection is lexical MinHash; paraphrases are not found.")
ev.limit("PII detection is pattern based; names, addresses, non-Latin identifiers and free-form secrets "
         "are not detected, and some strings (version numbers) are false positives. Not anonymization.")
ev.finalize("PASS")
ev.write()
print(ev.summary())
