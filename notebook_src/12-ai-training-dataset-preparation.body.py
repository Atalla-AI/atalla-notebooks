# %% [markdown]
# # 12 - AI-training dataset preparation (CPU checks, marimo notebook on Python 3.13)
#
# Prepares *files* for later fine-tuning or retrieval; it does **not** train or evaluate a model.
# Real SDK pipelines build (a) chat-style SFT JSONL with a leakage-aware train/validation/test split
# and (b) RAG chunks. Every output is re-read and checked independently of the SDK:
# JSONL round trip, schema, counts, deterministic reruns, duplicate-group leakage across splits,
# PII masking, and provenance hashes. Data is synthetic. Pattern-based PII masking is not anonymization.

# %%
NOTEBOOK = "12-ai-training-dataset-preparation"

# @@PRELUDE@@

# %%
if os.environ.get("ATALLA_ENABLE_GPU") != "1":  # the GPU opt-in must not be cancelled by this default
    os.environ.setdefault("ATALLA_CPU_ONLY", "1")
ALLOW_SDK_INSTALL = False  # visible opt-in: set True to let this notebook add ONLY the verified atalla-ai release wheel (--no-deps) to this environment
OUTPUT_ROOT = resolve_output_root()
OUT, WORK = prepare_output(NOTEBOOK, OUTPUT_ROOT)
ev = Evidence(NOTEBOOK, "cpu: SFT/chat JSONL, split and RAG chunk preparation (no training)", OUT)
ev.set_backend("cpu", "cpu", gpu=False)
atalla = require_sdk(ev, OUTPUT_ROOT, ALLOW_SDK_INSTALL)

import csv
import random
import unicodedata

import polars as pl

from atalla import Dataset, Pipeline
from atalla.artifacts.manifest import verify_manifest

DELIVERABLES = OUT / "artifacts"  # persistent, downloadable; later notebooks may read from here
DELIVERABLES.mkdir(exist_ok=True)

# %% [markdown]
# ## Deterministic synthetic fixture

# %%
rng = random.Random(20261212)
syllables = ["ka", "lo", "mi", "ra", "te", "vu", "no", "si", "pe", "da", "fu", "ge"]
vocabulary = sorted({a + b + c for a in syllables for b in syllables for c in syllables[:6]})
rng.shuffle(vocabulary)
words = lambda n: " ".join(rng.sample(vocabulary, n))

rows = []
for customer in range(40):
    for k in range(3):
        rows.append({"ticket_id": len(rows) + 1, "customer_id": f"c{customer:03d}",
                     "instruction": f"How do I {words(8)}?", "response": f"You can {words(14)}."})
clean = list(range(len(rows)))
rng.shuffle(clean)
blank_instruction, null_response, copies, variants, emailed = (
    clean[0:8], clean[8:11], clean[11:21], clean[21:27], clean[27:33])
for i in blank_instruction:
    rows[i]["instruction"] = "   "
for i in null_response:
    rows[i]["response"] = None
for i in emailed:
    rows[i]["instruction"] += f" Reach me at agent{i}@example.org."
base_count = len(rows)
protected = set(blank_instruction + null_response)
for i in [c for c in copies if c not in protected]:
    rows.append({**rows[i], "ticket_id": len(rows) + 1})          # exact duplicate of (instruction, response)
for position, i in enumerate([v for v in variants if v not in protected]):
    rows.append({"ticket_id": len(rows) + 1, "customer_id": f"c{(position * 7 + 1) % 40:03d}",
                 "instruction": "  " + rows[i]["instruction"].upper().replace(" ", "  ") + " ",
                 "response": f"Different answer {words(9)}."})     # same question, other case/spacing

SFT_CSV = WORK / "tickets.csv"
with open(SFT_CSV, "w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
ev.input("tickets.csv", SFT_CSV, rows=len(rows))


def tidy(value):
    if value is None:
        return None
    value = unicodedata.normalize("NFC", value)
    value = re.sub(r"[ \t\r\f\v]+", " ", value)
    return value.strip()


def expected_sft(rows):
    seen, kept, duplicates, blank = set(), [], 0, 0
    for row in rows:
        key = (tidy(row["instruction"]), tidy(row["response"]))
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        if not (key[0] or "").strip() or not (key[1] or "").strip():
            blank += 1
        else:
            kept.append(row["ticket_id"])
    return kept, duplicates, blank


expected_kept, expected_duplicates, expected_blank = expected_sft(rows)
print("rows", len(rows), "expected SFT examples", len(expected_kept), "duplicates", expected_duplicates,
      "blank/null rejected", expected_blank)


# %% [markdown]
# ## SFT / chat pipeline (run twice with the same seed, once with another)


# %%
def run_sft(label: str, seed: int, source: Path):
    workspace = WORK / f"sft-{label}"
    workspace.mkdir()
    shutil.copy(source, workspace / "tickets.csv")
    pipeline = (Pipeline(engine="cpu", pipeline_id=f"nb12-sft-{label}")
                .load(Dataset.from_csv(workspace / "tickets.csv"))
                .normalize_text(["instruction", "response"])
                .remove_duplicates(["instruction", "response"])
                .redact_pii(["instruction", "response"], mode="mask")
                .split(train=0.8, validation=0.1, test=0.1, seed=seed,
                       group_columns=["customer_id"], text_column="instruction")
                .format_sft("instruction", "response", style="chat",
                            system_prompt="You are a careful support assistant.",
                            keep=["split", "ticket_id", "customer_id"])
                .export("sft.jsonl"))
    return workspace, pipeline.execute(workspace)


first = ev.guarded("sft run A", run_sft, "a", 7, SFT_CSV)
second = ev.guarded("sft run B (same seed)", run_sft, "b", 7, SFT_CSV)
third = ev.guarded("sft run C (different seed)", run_sft, "c", 8, SFT_CSV)

# %% [markdown]
# ## Independent verification of the SFT output

# %%
import json as _json

if first:
    workspace, run_result = first
    export = workspace / "sft.jsonl"
    raw_text = export.read_text(encoding="utf-8")
    examples = [_json.loads(line) for line in raw_text.splitlines()]
    ev.check("JSONL round trip: every line parses and re-serializes to a dict", all(isinstance(e, dict) for e in examples))
    ev.check("example count equals the independent expectation",
             len(examples) == len(expected_kept), got=len(examples), expected=len(expected_kept))
    ev.check("same tickets survive as in the independent reference",
             sorted(e["ticket_id"] for e in examples) == sorted(expected_kept))
    roles_ok = all([m["role"] for m in e["messages"]] == ["system", "user", "assistant"] for e in examples)
    ev.check("chat schema: system/user/assistant in order", roles_ok)
    ev.check("no empty message content",
             all(isinstance(m["content"], str) and m["content"].strip() for e in examples for m in e["messages"]))
    ev.check("split labels are only train/validation/test", {e["split"] for e in examples} <= {"train", "validation", "test"})
    ev.check("all three splits are non-empty", {e["split"] for e in examples} == {"train", "validation", "test"},
             counts={s: sum(e["split"] == s for e in examples) for s in ("train", "validation", "test")})
    rejected_reasons = {}
    for line in (workspace / "runs" / run_result["run_id"] / "rejections.jsonl").read_text().splitlines():
        reason = _json.loads(line)["reason"]
        rejected_reasons[reason] = rejected_reasons.get(reason, 0) + 1
    ev.check("rejections match the reference (duplicates and blank/null rows)",
             rejected_reasons.get("exact_duplicate", 0) == expected_duplicates
             and rejected_reasons.get("blank_instruction_or_response", 0) == expected_blank,
             got=rejected_reasons)

    def split_key(text):
        return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).lower()).strip()

    splits_by_text, splits_by_customer = {}, {}
    for e in examples:
        user = next(m["content"] for m in e["messages"] if m["role"] == "user")
        splits_by_text.setdefault(split_key(user), set()).add(e["split"])
        splits_by_customer.setdefault(e["customer_id"], set()).add(e["split"])
    ev.check("no normalized question appears in more than one split (duplicate-group leakage)",
             all(len(s) == 1 for s in splits_by_text.values()))
    ev.check("no customer's rows are spread over several splits", all(len(s) == 1 for s in splits_by_customer.values()))
    ev.check("raw e-mail addresses are absent from the export", not re.search(r"[\w.+-]+@example\.org", raw_text))
    ev.check("masked e-mail tokens are present", "[EMAIL]" in raw_text)
    ev.check("pipeline report records pii candidates and states the limitation",
             run_result["pii_candidates"].get("EMAIL", 0) >= 1
             and any("not anonymized" in x for x in run_result["limitations"]))

    manifest_path = workspace / run_result["manifest"]
    manifest = _json.loads(manifest_path.read_text())
    ev.check("provenance: manifest source hash equals the input CSV hash",
             manifest["sources"][0]["sha256"] == sha256_file(SFT_CSV))
    listed = {a["path"]: a for a in manifest["artifacts"]}
    ev.check("provenance: manifest hash for the export equals an independent hash",
             listed["sft.jsonl"]["sha256"] == sha256_file(export) and listed["sft.jsonl"]["rows"] == len(examples))
    ev.check("SDK verify_manifest reports no problems", verify_manifest(manifest_path, workspace) == [])

    per_split = {}
    for split_name in ("train", "validation", "test"):
        target = DELIVERABLES / f"sft-{split_name}.jsonl"
        lines = [line for line, e in zip(raw_text.splitlines(), examples) if e["split"] == split_name]
        target.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
        per_split[split_name] = len(lines)
        again = [_json.loads(line) for line in target.read_text().splitlines()]
        ev.check(f"sft-{split_name}.jsonl round-trips and holds only its split",
                 len(again) == len(lines) and all(e["split"] == split_name for e in again))
        ev.artifact(target, f"sft-{split_name}", rows=len(lines), ship=False)  # hash only: no dataset values in the evidence ZIP
    ev.check("per-split files add up to the full export", sum(per_split.values()) == len(examples))
    ev.data["extra"]["sft_examples"] = len(examples)
    ev.data["extra"]["split_counts"] = per_split
if first and second:
    ev.check("determinism: same data + seed => byte-identical export", sha256_file(first[0] / "sft.jsonl") == sha256_file(second[0] / "sft.jsonl"))
if first and third:
    ev.check("a different seed changes the assignment", sha256_file(first[0] / "sft.jsonl") != sha256_file(third[0] / "sft.jsonl"))

# %% [markdown]
# ## RAG chunks

# %%
docs = []
for number in range(12):
    count = rng.choice([30, 100, 101, 250, 460, 0])
    docs.append({"doc_id": f"doc{number:02d}", "title": f"Title {number}", "body": "  ".join(words(count)) if count else ""})
rag_workspace = WORK / "rag"
rag_workspace.mkdir()
rag_csv = rag_workspace / "docs.csv"
with open(rag_csv, "w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(docs[0]))
    writer.writeheader()
    writer.writerows(docs)
ev.input("docs.csv", rag_csv, rows=len(docs))
MAX_WORDS, OVERLAP = 100, 20
rag_result = ev.guarded("rag pipeline", lambda: (
    Pipeline(engine="cpu", pipeline_id="nb12-rag").load(Dataset.from_csv(rag_csv))
    .normalize_text(["body"]).rag_chunk("body", id_column="doc_id", max_words=MAX_WORDS, overlap=OVERLAP, metadata=["title"])
    .export("chunks.parquet").export("chunks.jsonl").execute(rag_workspace)))
if rag_result:
    chunks = pl.read_parquet(rag_workspace / "chunks.parquet")
    as_jsonl = [_json.loads(line) for line in (rag_workspace / "chunks.jsonl").read_text().splitlines()]
    ev.check("chunk JSONL equals chunk Parquet", chunks.to_dicts() == as_jsonl)
    ev.check("chunk ids are unique", chunks["chunk_id"].n_unique() == chunks.height)
    ev.check("no chunk exceeds max_words", all(len(t.split()) <= MAX_WORDS for t in chunks["text"]))
    covered_ok, overlap_ok, empty_ok = True, True, True
    for doc in docs:
        parts = chunks.filter(pl.col("source_id") == doc["doc_id"]).sort("position")["text"].to_list()
        original = doc["body"].split()
        if not original:
            empty_ok = empty_ok and not parts
            continue
        stitched = parts[0].split()
        for previous, current in zip(parts, parts[1:]):
            overlap_ok = overlap_ok and previous.split()[-OVERLAP:] == current.split()[:OVERLAP]
            stitched += current.split()[OVERLAP:]
        covered_ok = covered_ok and stitched == original
    ev.check("chunks stitched back (overlap removed) reproduce each document exactly", covered_ok)
    ev.check("consecutive chunks share exactly the configured overlap", overlap_ok)
    ev.check("empty documents produce no chunks", empty_ok)
    ev.check("chunk ids are the documented digest of source, position and text",
             all(cid == hashlib.sha256(f"{s}\0{p}\0{t}".encode()).hexdigest()[:24]
                 for cid, s, p, t in zip(chunks["chunk_id"], chunks["source_id"], chunks["position"], chunks["text"])))
    for chunk_name in ("chunks.parquet", "chunks.jsonl"):
        shutil.copy(rag_workspace / chunk_name, DELIVERABLES / f"rag-{chunk_name}")
        ev.artifact(DELIVERABLES / f"rag-{chunk_name}", f"rag-{chunk_name.split('.')[1]}", rows=chunks.height, ship=False)
    ev.data["extra"]["rag_chunks"] = chunks.height

# %% [markdown]
# ## Evidence

# %%
ev.limit("Files are prepared for fine-tuning or retrieval; no model was trained or evaluated.")
ev.limit("PII masking is pattern based and is not anonymization; names and addresses pass through.")
ev.limit("Leakage protection covers exact/normalized text, shared customer ids and optional near pairs, not paraphrases.")
ev.finalize("PASS")
ev.write()
print(ev.summary())
