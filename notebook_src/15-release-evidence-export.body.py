# %% [markdown]
# # 15 - Release evidence consolidation
#
# Loads evidence for notebooks 00-14 from **explicitly supplied** paths, treats every byte as untrusted
# data (no pickle, no code execution, strict ZIP limits), applies conservative gates and writes a
# machine-readable report, a Markdown checklist and a sanitized ZIP.
#
# * `ATALLA_EVIDENCE_PATHS`: paths (evidence ZIPs or evidence.json) separated by `os.pathsep`.
#   Without it, only this suite's own outputs for 09-14 under `ATALLA_OUTPUT_DIR` are read; the
#   historical 00-08 evidence must be supplied by you (the molab-exported ZIPs).
# * `ATALLA_EXPECTED_SDK_COMMIT` / `ATALLA_EXPECTED_CUDA_COMMIT`: optional identity pins.
# * `ATALLA_NATIVE_PROVENANCE`: optional JSON that records an independent, reproducible build when the
#   binary built in 06 is not byte-identical to the binary tested in 07.
#
# Outcomes are reported as a *list* (`CPU_ALPHA_READY`, `GPU_VALIDATION_INCOMPLETE`,
# `NATIVE_SM120_EXPERIMENTAL`, `GPU_TESTED`, `RELEASE_BLOCKED`). `GPU_TESTED` is only earned when the
# vector-search, native-CUDA and benchmark gates all pass on real evidence. A `MEASURED` benchmark with
# `cudf: null` can never pass the GPU benchmark gate. This notebook's own status says only whether its
# gate logic passed its self-tests and a report was produced.

# %%
NOTEBOOK = "15-release-evidence-export"

# @@PRELUDE@@

# %%
import warnings

OUTPUT_ROOT = resolve_output_root()
OUT, WORK = prepare_output(NOTEBOOK, OUTPUT_ROOT)
ev = Evidence(NOTEBOOK, "release evidence consolidation and gate self-tests", OUT)
ev.set_backend("cpu", "cpu", gpu=False)

MAX_ZIP_ENTRIES, MAX_ENTRY_BYTES, MAX_TOTAL_BYTES, MAX_RATIO = 64, 8 * 1024 * 1024, 32 * 1024 * 1024, 100
NOTEBOOK_NAMES = {
    "00": "00-environment-inventory", "01": "01-python-dependency-preflight",
    "02": "02-rapids-installation-validation", "03": "03-duckdb-huggingface-validation",
    "04": "04-sirius-gpu-validation", "05": "05-native-sm120-compiler-preflight",
    "06": "06-native-sm120-build-and-smoke", "07": "07-native-sm120-correctness",
    "08": "08-duckdb-polars-cudf-benchmark", "09": "09-data-profiling-and-quality",
    "10": "10-deduplication-and-privacy", "11": "11-embedding-similarity-and-cuvs",
    "12": "12-ai-training-dataset-preparation", "13": "13-atalla-sdk-end-to-end",
    "14": "14-firebase-artifact-integration", "15": "15-release-evidence-export",
    "16": "16-rapids-preflight", "17": "17-duckdb-marimo-sql", "18": "18-gpu-benchmark", "19": "19-sm120-same-binary",
}
NEW_FORMAT = {name for number, name in NOTEBOOK_NAMES.items() if int(number) >= 9}
CPU_NOTEBOOKS = ("09-data-profiling-and-quality", "10-deduplication-and-privacy",
                 "12-ai-training-dataset-preparation", "13-atalla-sdk-end-to-end")
CPU_GOOD = {"PASS", "CPU_ONLY", "GPU_VALIDATED"}
SHA = re.compile(r"^[0-9a-f]{64}$")
COMMIT = re.compile(r"^[0-9a-f]{40}$")

# %% [markdown]
# ## Safe loading (untrusted input)


# %%
class EvidenceRejected(Exception):
    pass


def read_json_bytes(data: bytes, label: str):
    if len(data) > MAX_ENTRY_BYTES:
        raise EvidenceRejected(f"{label}: larger than {MAX_ENTRY_BYTES} bytes")
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as error:
        raise EvidenceRejected(f"{label}: not valid UTF-8 JSON ({type(error).__name__})") from None
    if not isinstance(value, dict):
        raise EvidenceRejected(f"{label}: top level must be an object")
    return value


def load_evidence_file(path: Path, member: str = "evidence.json") -> dict:
    """Return the parsed evidence object from an evidence ZIP or JSON file, or raise EvidenceRejected.

    ``member`` is the one JSON entry expected inside a ZIP (the RAPIDS integration ZIP holds rapids-integration.json)."""
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise EvidenceRejected(f"{path.name}: not a regular file")
    if path.suffix.lower() == ".json":
        if path.stat().st_size > MAX_ENTRY_BYTES:
            raise EvidenceRejected(f"{path.name}: larger than {MAX_ENTRY_BYTES} bytes")
        return read_json_bytes(path.read_bytes(), path.name)
    if path.suffix.lower() != ".zip":
        raise EvidenceRejected(f"{path.name}: expected .zip or .json")
    try:
        bundle = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as error:
        raise EvidenceRejected(f"{path.name}: corrupt ZIP ({type(error).__name__})") from None
    with bundle:
        infos = bundle.infolist()
        if len(infos) > MAX_ZIP_ENTRIES:
            raise EvidenceRejected(f"{path.name}: more than {MAX_ZIP_ENTRIES} entries")
        names = [i.filename for i in infos]
        if len(set(names)) != len(names):
            raise EvidenceRejected(f"{path.name}: duplicate entry names")
        total = 0
        for info in infos:
            parts = Path(info.filename).parts
            if (info.filename.startswith("/") or "\\" in info.filename or ".." in parts
                    or re.match(r"^[A-Za-z]:", info.filename)):
                raise EvidenceRejected(f"{path.name}: unsafe entry path")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise EvidenceRejected(f"{path.name}: symlink entry")
            total += info.file_size
            if info.file_size > MAX_ENTRY_BYTES or total > MAX_TOTAL_BYTES:
                raise EvidenceRejected(f"{path.name}: decompressed size over the limit")
            if info.file_size > (1 << 20) and info.file_size > MAX_RATIO * max(info.compress_size, 1):
                raise EvidenceRejected(f"{path.name}: suspicious compression ratio")
        candidates = [i for i in infos if Path(i.filename).name == member]
        if len(candidates) != 1:
            raise EvidenceRejected(f"{path.name}: expected exactly one {member}")
        with bundle.open(candidates[0]) as handle:
            data = handle.read(MAX_ENTRY_BYTES + 1)  # headers can lie: cap the real read as well
        return read_json_bytes(data, f"{path.name}!{member}")


def notebook_of(raw: dict, source_name: str):
    declared = raw.get("notebook")
    if isinstance(declared, str) and declared in NOTEBOOK_NAMES.values():
        return declared
    prefix = re.match(r"^(\d\d)-", source_name)
    return NOTEBOOK_NAMES.get(prefix.group(1)) if prefix else None


def check_new_format(raw: dict, name: str) -> list[str]:
    problems = []
    if raw.get("schema") != EVIDENCE_SCHEMA:
        problems.append("unknown evidence schema")
    if raw.get("notebook") != name:
        problems.append("notebook name does not match")
    integrity = raw.get("integrity") or {}
    body = {k: v for k, v in raw.items() if k != "integrity"}
    if integrity.get("evidence_body_sha256") != sha256_bytes(canonical_json(body)):
        problems.append("integrity hash does not match the content (corrupt or edited)")
    status = raw.get("status")
    checks = raw.get("checks")
    if status not in STATUSES:
        problems.append(f"unknown status {status!r}")
    if not isinstance(checks, list):
        problems.append("checks missing")
    else:
        failed = [c for c in checks if not (isinstance(c, dict) and c.get("passed") is True)]
        if failed and status in CPU_GOOD | {"PAYLOAD_READY", "EMULATOR_VALIDATED"}:
            problems.append(f"contradiction: status {status} but {len(failed)} check(s) did not pass")
        if (raw.get("counts") or {}).get("failed", 0) != len(failed):
            problems.append("contradiction: counts.failed disagrees with the checks")
    for entry in raw.get("artifacts") or []:
        if not (isinstance(entry, dict) and SHA.match(str(entry.get("sha256", "")))):
            problems.append("artifact entry without a valid sha256")
            break
    sdk = raw.get("sdk")
    if isinstance(sdk, dict) and sdk.get("commit") is not None and not COMMIT.match(str(sdk["commit"])):
        problems.append("sdk commit is not a 40-character hex string")
    levels = sdk.get("provenance") if isinstance(sdk, dict) else None
    if isinstance(sdk, dict) and sdk.get("mode") == "release-wheel":
        if sdk.get("commit_verified") and not (isinstance(sdk.get("expected_commit"), str) and COMMIT.match(sdk["expected_commit"]) and sdk.get("verified")):
            problems.append("contradiction: commit_verified without a pinned commit and a verified SDK")
        if bool(sdk.get("release_verified")) != bool(sdk.get("verified") and sdk.get("artifact_verified") and sdk.get("commit_verified")):
            problems.append("contradiction: release_verified disagrees with the artifact/commit levels")
        if not (isinstance(sdk.get("wheel_sha256"), str) and SHA.match(sdk["wheel_sha256"])):
            problems.append("release-wheel SDK record without a valid wheel sha256")
    elif isinstance(levels, dict):
        if levels.get("commit_verified") and not (isinstance(sdk.get("commit"), str) and COMMIT.match(sdk["commit"])
                                                  and sdk["commit"] == sdk.get("expected_commit")):
            problems.append("contradiction: commit_verified without a matching recorded commit")
        if levels.get("artifact_verified"):
            problems.append("contradiction: artifact_verified cannot be claimed (no approved build record exists)")
        if bool(sdk.get("release_verified")) != bool(levels.get("commit_verified") and sdk.get("verified")):
            problems.append("contradiction: release_verified disagrees with the provenance levels")
    return problems


def check_historical(raw: dict, name: str) -> list[str]:
    problems = []
    if not isinstance(raw.get("status"), str):
        problems.append("no status field")
    for key in ("library_sha256", "artifact_sha256", "cpu_reference_sha256"):
        if key in raw and not SHA.match(str(raw[key])):
            problems.append(f"{key} is not a SHA-256")
    if "commit" in raw and not COMMIT.match(str(raw["commit"])):
        problems.append("commit is not a 40-character hex string")
    return problems


# --- RAPIDS integration evidence (atalla.rapids-integration/N) ------------------------------------------------
INTEGRATION_FAMILY = re.compile(r"^atalla\.rapids-integration/(\d+)$")
INTEGRATION_KINDS = {"standalone_rapids", "sdk_worker", "cuvs", "diagnostic", "benchmark", "native_cuda"}
INTEGRATION_STATUSES = {"GPU_NOT_RUN", "GPU_UNAVAILABLE", "GPU_INTEGRATION_PASS", "GPU_INTEGRATION_FAILED"}
GPU_BACKENDS = {"rapids-worker-gpu", "cudf-gpu", "cupy-gpu", "cuvs-gpu", "rapids-diagnostic-gpu"}


def integration_kinds(raw: dict) -> set:
    kind = raw.get("validation_kind")
    return set(kind) if isinstance(kind, list) else ({kind} if isinstance(kind, str) else set())


def check_integration(raw: dict, label: str = "") -> list[str]:
    """Problems with one atalla.rapids-integration document. /1 (the founder's historical standalone format) and
    /2 or later are read; a later format must still carry every field this reader depends on."""
    problems = []
    match = INTEGRATION_FAMILY.match(str(raw.get("schema")))
    if not match:
        return ["unknown integration schema"]
    version = int(match[1])
    status = raw.get("status")
    if status not in INTEGRATION_STATUSES:
        problems.append(f"unknown integration status {status!r}")
    checks = raw.get("checks")
    if not isinstance(checks, list):
        problems.append("checks missing")
        checks = []
    failed = [c for c in checks if not (isinstance(c, dict) and c.get("passed") is True)]
    counts = raw.get("counts")
    if isinstance(counts, dict) and counts.get("failed", len(failed)) != len(failed):
        problems.append("contradiction: counts.failed disagrees with the checks")
    if version == 1:
        kinds = {"standalone_rapids"}
    else:
        kinds = integration_kinds(raw)
        if not kinds or not kinds <= INTEGRATION_KINDS:
            problems.append(f"unknown validation_kind {raw.get('validation_kind')!r}")
    for key in ("cpu_evidence_sha256", "worker_source_sha256", "notebook_source_sha256", "dataset_sha256"):
        if raw.get(key) is not None and not SHA.match(str(raw[key])):
            problems.append(f"{key} is not a SHA-256")
    sdk = raw.get("sdk")
    if isinstance(sdk, dict) and sdk.get("commit") is not None and not COMMIT.match(str(sdk["commit"])):
        problems.append("sdk commit is not a 40-character hex string")
    bootstrap = raw.get("bootstrap")
    if isinstance(bootstrap, dict) and bootstrap.get("sha256") is not None and not SHA.match(str(bootstrap["sha256"])):
        problems.append("bootstrap report hash is not a SHA-256")
    for entry in raw.get("files") or []:
        if not (isinstance(entry, dict) and SHA.match(str(entry.get("sha256", ""))) and isinstance(entry.get("bytes"), int)):
            problems.append("file entry without a valid sha256 and byte count")
            break
    operations = raw.get("operations") or []
    if not isinstance(operations, list):
        problems.append("operations is not a list")
        operations = []
    if status == "GPU_INTEGRATION_PASS":
        if failed:
            problems.append(f"contradiction: GPU_INTEGRATION_PASS but {len(failed)} check(s) did not pass")
        if not checks:
            problems.append("contradiction: GPU_INTEGRATION_PASS without any check")
        if not SHA.match(str(raw.get("cpu_evidence_sha256", ""))):
            problems.append("GPU_INTEGRATION_PASS is not linked to CPU evidence (cpu_evidence_sha256)")
        if version >= 2 and kinds & {"sdk_worker", "cuvs", "diagnostic", "benchmark"}:
            if not SHA.match(str(raw.get("worker_source_sha256", ""))):
                problems.append("an SDK-worker pass must record worker_source_sha256")
            if not operations:
                problems.append("contradiction: an SDK-worker pass lists no operation")
            for op in operations:
                if not isinstance(op, dict) or op.get("actual_backend") not in GPU_BACKENDS or op.get("same_as_cpu") is not True \
                        or op.get("status") != "PASS":
                    problems.append(f"contradiction: operation {op.get('op') if isinstance(op, dict) else op!r} is not a verified GPU result")
        if raw.get("backend", {}).get("actual") in (None, "cpu", "polars-cpu"):
            problems.append("contradiction: GPU_INTEGRATION_PASS without a GPU backend")
    return problems


def cross_check_integration(raw: dict, notebook_record: dict | None, cpu_evidence_sha256: str | None = None) -> list[str]:
    """Identity checks against the CPU evidence of the same notebook: source, SDK, dataset and evidence hash."""
    problems = []
    if notebook_record is None:
        return ["no CPU evidence of this notebook was supplied, so the integration evidence cannot be linked"]
    cpu = notebook_record["raw"]
    if cpu_evidence_sha256 and raw.get("cpu_evidence_sha256") and raw["cpu_evidence_sha256"] != cpu_evidence_sha256:
        problems.append("cpu_evidence_sha256 differs from the supplied CPU evidence file")
    if raw.get("notebook_source_sha256") and cpu.get("notebook_source_sha256") and raw["notebook_source_sha256"] != cpu["notebook_source_sha256"]:
        problems.append("notebook source hash differs from the CPU evidence")
    mine, theirs = raw.get("sdk") or {}, cpu.get("sdk") or {}
    for key in ("version", "commit"):
        if mine.get(key) and theirs.get(key) and mine[key] != theirs[key]:
            problems.append(f"SDK {key} differs from the CPU evidence")
    cpu_inputs = {i.get("name"): i.get("sha256") for i in cpu.get("inputs") or [] if isinstance(i, dict)}
    for item in raw.get("inputs") or []:
        if isinstance(item, dict) and item.get("name") in cpu_inputs and cpu_inputs[item["name"]] != item.get("sha256"):
            problems.append(f"dataset {item['name']} differs from the CPU evidence")
    if raw.get("dataset_sha256") and cpu_inputs and raw["dataset_sha256"] not in cpu_inputs.values():
        problems.append("dataset hash is not one of the CPU evidence inputs")
    return problems


def ingest_integrations(sources: dict, records: dict, hashes: dict | None = None) -> dict:
    """``sources``: label -> parsed JSON (or EvidenceRejected). Returns notebook -> {raw, problems, valid, kinds}."""
    found, rejected = {}, []
    for label, raw in sources.items():
        if isinstance(raw, EvidenceRejected):
            rejected.append({"source": label, "reason": str(raw)})
            continue
        name = notebook_of(raw, label)
        if name is None:
            rejected.append({"source": label, "reason": "cannot tell which notebook this integration evidence is from"})
            continue
        problems = check_integration(raw, label)
        if raw.get("status") == "GPU_INTEGRATION_PASS" or raw.get("status") == "GPU_INTEGRATION_FAILED":
            problems += cross_check_integration(raw, records.get(name), (hashes or {}).get(name))
        if name in found:
            found[name]["problems"].append("duplicate integration evidence (conflicting copies are not trusted)")
            found[name]["valid"] = False
            rejected.append({"source": label, "reason": f"duplicate integration evidence for {name}"})
            continue
        found[name] = {"source": label, "raw": raw, "status": raw.get("status"), "kinds": sorted(integration_kinds(raw) or {"standalone_rapids"}),
                       "problems": problems, "valid": not problems}
    workers = {r["raw"].get("worker_source_sha256") for r in found.values() if r["valid"] and r["raw"].get("worker_source_sha256")}
    if len(workers) > 1:
        for r in found.values():
            r["problems"].append("different SDK worker sources across the supplied integration evidence")
            r["valid"] = False
    return {"records": found, "rejected": rejected}


def ingest(sources: dict[str, dict]) -> dict:
    """``sources``: label -> parsed JSON (or an EvidenceRejected). Returns notebook -> record."""
    records, rejected = {}, []
    for label, raw in sources.items():
        if isinstance(raw, EvidenceRejected):
            rejected.append({"source": label, "reason": str(raw)})
            continue
        name = notebook_of(raw, label)
        if name is None:
            rejected.append({"source": label, "reason": "cannot tell which notebook this evidence is from"})
            continue
        if name in records:
            rejected.append({"source": label, "reason": f"duplicate evidence for {name}"})
            records[name]["problems"].append("duplicate evidence supplied (conflicting copies are not trusted)")
            records[name]["valid"] = False
            continue
        new = raw.get("schema") == EVIDENCE_SCHEMA or name in NEW_FORMAT
        problems = check_new_format(raw, name) if new else check_historical(raw, name)
        records[name] = {"source": label, "format": "new" if new else "historical", "raw": raw,
                         "status": raw.get("status"), "problems": problems, "valid": not problems}
    return {"records": records, "rejected": rejected}


# %% [markdown]
# ## Gates


# %%
def sdk_identity_of(record):
    sdk = (record["raw"].get("sdk") or {}) if record else {}
    return (sdk.get("version"), sdk.get("commit"))


def gate_cpu(records, expected_sdk_commit=None):
    reasons = []
    identities = set()
    for name in CPU_NOTEBOOKS:
        record = records.get(name)
        if record is None:
            reasons.append(f"{name}: no evidence supplied")
            continue
        if not record["valid"]:
            reasons.append(f"{name}: rejected ({'; '.join(record['problems'])})")
            continue
        if record["status"] not in CPU_GOOD:
            reasons.append(f"{name}: status {record['status']}")
            continue
        counts = record["raw"].get("counts") or {}
        if counts.get("failed", 1) != 0 or counts.get("checks", 0) < 1:
            reasons.append(f"{name}: failed or empty checks")
        identities.add(sdk_identity_of(record))
    if len(identities) > 1:
        reasons.append(f"incompatible SDK identities across notebooks: {sorted(map(str, identities))}")
    if expected_sdk_commit and any(commit != expected_sdk_commit for _, commit in identities):
        reasons.append("SDK commit differs from ATALLA_EXPECTED_SDK_COMMIT")
    r13, r12 = records.get(CPU_NOTEBOOKS[3]), records.get(CPU_NOTEBOOKS[2])
    if r13 and r13["valid"] and not any(a.get("kind") == "manifest" and SHA.match(a.get("sha256", "")) for a in r13["raw"].get("artifacts", [])):
        reasons.append("13: no hashed manifest artifact")
    if r12 and r12["valid"] and not any(str(a.get("kind", "")).startswith("sft-") for a in r12["raw"].get("artifacts", [])):
        reasons.append("12: no hashed SFT artifacts")
    return {"passed": not reasons, "reasons": reasons}


def gate_provenance(records):
    """Separate from CPU functionality: was the SDK that ran VERIFIED as the exact reviewed commit?

    A wheel or any API-compatible install runs fine but is never reported as pin-verified. Evidence written
    before provenance existed (historical or older notebooks) is unverified by definition.
    Local metadata and RECORD hashes show consistency, not authenticity.
    """
    reasons, seen = [], 0
    for name in CPU_NOTEBOOKS[:2] + CPU_NOTEBOOKS[2:4]:
        record = records.get(name)
        if record is None or not record["valid"]:
            continue
        sdk = record["raw"].get("sdk")
        levels = sdk.get("provenance") if isinstance(sdk, dict) else None
        if isinstance(sdk, dict) and sdk.get("mode") == "release-wheel":
            if not (sdk.get("verified") and sdk.get("release_verified") and sdk.get("artifact_verified") and sdk.get("commit_verified")):
                reasons.append(f"{name}: the release wheel is not verified against the pinned descriptor")
        elif not isinstance(levels, dict):
            reasons.append(f"{name}: evidence has no SDK provenance record (historical or older format)")
        elif not (sdk.get("release_verified") and levels.get("commit_verified")):
            reasons.append(f"{name}: SDK is not commit-verified (install kind {sdk.get('install_kind')!r})")
        seen += 1
    if not seen:
        reasons.append("no valid SDK-using notebook evidence to assess")
    return {"passed": not reasons, "reasons": reasons}


def driver_mismatch(records):
    """Visible CUDA/RAPIDS blockers recorded anywhere in the supplied evidence."""
    found = []
    for name in ("02-rapids-installation-validation", "08-duckdb-polars-cudf-benchmark", "11-embedding-similarity-and-cuvs"):
        record = records.get(name)
        text = json.dumps(record["raw"], default=str) if record else ""
        if "cudaErrorInsufficientDriver" in text or "GPU_VALIDATION_FAILED" in text or "insufficient for CUDA runtime" in text:
            found.append(f"{name}: CUDA runtime newer than the exposed driver (or GPU validation failed)")
    return found


def gate_sdk_worker(integrations):
    """SDK-integrated GPU ops: only SDK worker operations with a verified GPU backend count. Notebook probes and the
    standalone RAPIDS child are NOT SDK integration and never satisfy this gate."""
    reasons, verified = [], []
    for name in ("09-data-profiling-and-quality", "10-deduplication-and-privacy", "12-ai-training-dataset-preparation"):
        record = (integrations or {}).get("records", {}).get(name)
        if record is None:
            reasons.append(f"{name}: no RAPIDS integration evidence supplied")
        elif not record["valid"]:
            reasons.append(f"{name}: rejected ({'; '.join(record['problems'])})")
        elif record["status"] != "GPU_INTEGRATION_PASS" or "sdk_worker" not in record["kinds"]:
            reasons.append(f"{name}: status {record['status']} kinds {record['kinds']} (no verified SDK worker GPU operation)")
        else:
            verified += [f"{name}:{op['op']}" for op in record["raw"].get("operations") or []]
    return {"passed": not reasons, "reasons": reasons, "verified_operations": verified}


def gate_vector(records, blockers, integrations=None):
    record = records.get("11-embedding-similarity-and-cuvs")
    if record is None:
        return {"passed": False, "reasons": ["11: no evidence supplied"]}
    if not record["valid"]:
        return {"passed": False, "reasons": [f"11: rejected ({'; '.join(record['problems'])})"]}
    reasons = []
    gpu_record = ((integrations or {}).get("records") or {}).get("11-embedding-similarity-and-cuvs")
    if gpu_record is None:
        reasons.append("11: no cuVS integration evidence (rapids-integration/2, validation_kind cuvs) supplied")
    elif not gpu_record["valid"]:
        reasons.append(f"11: cuVS integration evidence rejected ({'; '.join(gpu_record['problems'])})")
    elif gpu_record["status"] != "GPU_INTEGRATION_PASS" or "cuvs" not in gpu_record["kinds"]:
        reasons.append(f"11: cuVS integration status {gpu_record['status']} (cuVS was not validated on a GPU)")
    else:
        stage = gpu_record["raw"]
        operation = next((o for o in stage.get("operations") or [] if o.get("op") == "cuvs_search"), None)
        if operation is None or operation.get("actual_backend") != "cuvs-gpu" or not (operation.get("rapids") or {}).get("synchronized"):
            reasons.append("11: no synchronized cuvs-gpu search operation recorded")
        if float(stage.get("recall_at_k", 0)) < 0.99:
            reasons.append("11: recall@k against the exact reference is below 0.99")
        versions = json.dumps((operation or {}).get("rapids", {}).get("versions") or {}) + json.dumps((stage.get("bootstrap") or {}).get("versions") or {})
        if "cuvs" not in versions:
            reasons.append("11: cuVS version was not recorded")
    reasons += [b for b in blockers if b.startswith("11") or b.startswith("02")]
    return {"passed": not reasons, "reasons": reasons}


def gate_native(records, expected_cuda_commit=None, provenance=None):
    """Returns ``{"level": "PASS"|"EXPERIMENTAL"|"FAIL", ...}``."""
    names = ("05-native-sm120-compiler-preflight", "06-native-sm120-build-and-smoke", "07-native-sm120-correctness")
    reasons, strict = [], []
    r5, r6, r7 = (records.get(n) for n in names)
    for n, r in zip(names, (r5, r6, r7)):
        if r is None:
            reasons.append(f"{n}: no evidence supplied")
        elif not r["valid"]:
            reasons.append(f"{n}: rejected ({'; '.join(r['problems'])})")
    if reasons:
        return {"level": "FAIL", "passed": False, "reasons": reasons}
    if r5["status"] != "PASS":
        reasons.append(f"05: status {r5['status']}")
    if r6["status"] != "SMOKE_PASSED":
        reasons.append(f"06: status {r6['status']}")
    counts, suites = r7["raw"].get("test_counts") or {}, r7["raw"].get("suite_counts") or {}
    gpu_suite = suites.get("gpu") or {}
    if r7["status"] != "PASS" or counts.get("failure", 1) or counts.get("error", 1):
        reasons.append(f"07: status {r7['status']} or failures/errors")
    if counts.get("skipped", 1) != 0:
        reasons.append("07: skipped tests (critical skips are not allowed)")
    if not counts.get("passed") or counts.get("passed") != r7["raw"].get("collected_count"):
        reasons.append("07: passed count differs from collected count")
    if not gpu_suite or not any(isinstance(v, int) and v > 0 for v in gpu_suite.values()):
        reasons.append("07: no GPU test results recorded")
    if r6["raw"].get("commit") != r7["raw"].get("commit"):
        reasons.append("06 and 07 were built from different source commits")
    if expected_cuda_commit and r6["raw"].get("commit") != expected_cuda_commit:
        reasons.append("source commit differs from ATALLA_EXPECTED_CUDA_COMMIT")
    if reasons:
        return {"level": "FAIL", "passed": False, "reasons": reasons}
    # smoke + correctness passed on real GPU evidence: at least experimental. Now the strict requirements.
    built, tested = r6["raw"].get("library_sha256"), r7["raw"].get("library_sha256")
    if not (built and tested and SHA.match(str(built)) and SHA.match(str(tested))):
        strict.append("library SHA-256 missing in 06 or 07")
    elif built != tested:
        ok = bool(provenance and provenance.get("built_library_sha256") == built
                  and provenance.get("tested_library_sha256") == tested
                  and provenance.get("reproducible_build") is True
                  and provenance.get("source_commit") == r6["raw"].get("commit"))
        if not ok:
            strict.append(f"binary built in 06 ({str(built)[:12]}) is not the binary tested in 07 ({str(tested)[:12]}) "
                          "and no independent-build provenance record was supplied")
    steps = r6["raw"].get("steps") or {}
    abi = steps.get("abi_symbols") or {}
    if not (abi.get("ok") and "atalla_abi_version" in str(abi.get("stdout", "")) and (steps.get("ldd") or {}).get("ok")):
        strict.append("runtime ABI evidence (symbols, ldd) missing or failed in 06")
    for n, r in (("06", r6), ("07", r7)):
        if r["raw"].get("release_status") == "UNVALIDATED":
            strict.append(f"{n}: the notebook itself reports release_status UNVALIDATED")
    return {"level": "PASS" if not strict else "EXPERIMENTAL", "passed": not strict, "reasons": strict}


def gate_benchmark(records, blockers):
    record = records.get("08-duckdb-polars-cudf-benchmark")
    if record is None:
        return {"passed": False, "reasons": ["08: no evidence supplied"]}
    if not record["valid"]:
        return {"passed": False, "reasons": [f"08: rejected ({'; '.join(record['problems'])})"]}
    raw, reasons = record["raw"], []
    cudf = raw.get("cudf")
    if not isinstance(cudf, dict) or not cudf.get("runs"):
        reasons.append("08: cudf measurements are absent (status MEASURED with cudf=null is CPU-only evidence)")
    else:
        for run in cudf["runs"]:
            if run.get("correct") is not True:
                reasons.append("08: a GPU run's result was not verified equal to the CPU result")
            if run.get("synchronized") is not True:
                reasons.append("08: GPU timing without explicit synchronization")
            for key in ("rows", "median_s", "p95_s", "rows_per_s", "peak_vram_mib"):
                if not isinstance(run.get(key), (int, float)):
                    reasons.append(f"08: GPU run is missing {key}")
        if not cudf.get("version"):
            reasons.append("08: cuDF version not recorded")
    reasons += [b for b in blockers if b.startswith("08") or b.startswith("02")]
    return {"passed": not reasons, "reasons": sorted(set(reasons))}


def evaluate(loaded, expected_sdk=None, expected_cuda=None, provenance=None, integrations=None):
    records = loaded["records"]
    blockers = driver_mismatch(records)
    gates = {
        "cpu_sdk": gate_cpu(records, expected_sdk),
        "sdk_provenance": gate_provenance(records),
        "gpu_vector_search": gate_vector(records, blockers, integrations),
        "sdk_worker_gpu": gate_sdk_worker(integrations),
        "native_sm120": gate_native(records, expected_cuda, provenance),
        "gpu_benchmark": gate_benchmark(records, blockers),
    }
    notes = []
    sirius = records.get("04-sirius-gpu-validation")
    if sirius and sirius["status"] == "BLOCKED_IO_URING":
        notes.append("04: Sirius is BLOCKED_IO_URING on molab (platform limitation); experimental and non-blocking.")
    statuses = []
    contradictions = [r for r in records.values() if any("contradiction" in p or "integrity" in p for p in r["problems"])]
    if gates["cpu_sdk"]["passed"]:
        statuses.append("CPU_ALPHA_READY")
        statuses.append("SDK_PROVENANCE_VERIFIED" if gates["sdk_provenance"]["passed"] else "SDK_PROVENANCE_UNVERIFIED")
    if gates["native_sm120"]["level"] in ("EXPERIMENTAL", "PASS"):
        statuses.append("NATIVE_SM120_EXPERIMENTAL" if gates["native_sm120"]["level"] == "EXPERIMENTAL" else "NATIVE_SM120_GATE_PASSED")
    gpu_ok = (gates["gpu_vector_search"]["passed"] and gates["sdk_worker_gpu"]["passed"] and gates["native_sm120"]["level"] == "PASS"
              and gates["gpu_benchmark"]["passed"])
    if gates["sdk_worker_gpu"]["passed"]:
        statuses.append("SDK_WORKER_GPU_VALIDATED")
    if gpu_ok:
        statuses.append("GPU_TESTED")
    else:
        statuses.append("GPU_VALIDATION_INCOMPLETE")
    if not gates["cpu_sdk"]["passed"] or contradictions or loaded["rejected"] and not records:
        statuses.append("RELEASE_BLOCKED")
    missing = [f"{n}: {reason}" for n, g in gates.items() for reason in g["reasons"]]
    return {"statuses": statuses, "gates": gates, "blockers": blockers, "notes": notes, "missing_validations": missing,
            "rejected_inputs": loaded["rejected"] + ((integrations or {}).get("rejected") or []),
            "evidence_classes": {
                "standalone_rapids": sorted(n for n, r in ((integrations or {}).get("records") or {}).items() if "standalone_rapids" in r["kinds"] and r["valid"]),
                "sdk_worker": sorted(n for n, r in ((integrations or {}).get("records") or {}).items() if "sdk_worker" in r["kinds"] and r["valid"]),
                "cuvs": sorted(n for n, r in ((integrations or {}).get("records") or {}).items() if "cuvs" in r["kinds"] and r["valid"]),
                "benchmark": sorted(n for n in ("08-duckdb-polars-cudf-benchmark",) if n in records),
                "native_cuda": sorted(n for n in records if n[:2] in ("05", "06", "07"))},
            "integration_seen": {n: {"status": r["status"], "valid": r["valid"], "kinds": r["kinds"], "problems": r["problems"]}
                                 for n, r in sorted(((integrations or {}).get("records") or {}).items())},
            "evidence_seen": {n: {"status": r["status"], "valid": r["valid"], "format": r["format"]} for n, r in sorted(records.items())}}


# %% [markdown]
# ## Self-tests of the gate logic (synthetic evidence)


# %%
def new_evidence(nb, status="PASS", failed=0, sdk=("0.1.0a1", "d" * 40), artifacts=None, extra=None, gpu=False,
                 provenance="verified"):
    """provenance: verified (VCS commit == expected) | wheel (compatible, no commit) | none (older format)."""
    raw = {"schema": EVIDENCE_SCHEMA, "notebook": nb, "status": status, "gpu": gpu,
           "checks": [{"name": "c", "passed": i >= failed, "detail": ""} for i in range(max(failed, 1) + 2)],
           "counts": {"checks": max(failed, 1) + 2, "passed": 3 if failed == 0 else 2, "failed": failed, "skipped": 0},
           "sdk": {"version": sdk[0], "commit": sdk[1]}, "artifacts": artifacts or [], "extra": extra or {}}
    if provenance != "none":
        good = provenance == "verified"
        raw["sdk"] |= {"verified": True, "release_verified": good, "expected_commit": sdk[1] if good else None,
                       "install_kind": "pinned-vcs-install" if good else "wheel-or-other",
                       "provenance": {"api_compatible": True, "version_verified": True, "origin_verified": True,
                                      "record_verified": True, "commit_verified": good, "artifact_verified": False}}
        if not good:
            raw["sdk"]["commit"] = None
    raw["counts"]["failed"] = failed
    raw["integrity"] = {"evidence_body_sha256": sha256_bytes(canonical_json({k: v for k, v in raw.items() if k != "integrity"}))}
    return raw


H = "a" * 64
GOOD_CPU_SET = {
    "09-data-profiling-and-quality.zip": new_evidence("09-data-profiling-and-quality"),
    "10-deduplication-and-privacy.zip": new_evidence("10-deduplication-and-privacy"),
    "12-ai-training-dataset-preparation.zip": new_evidence("12-ai-training-dataset-preparation", artifacts=[{"kind": "sft-train", "sha256": H}]),
    "13-atalla-sdk-end-to-end.zip": new_evidence("13-atalla-sdk-end-to-end", "CPU_ONLY", artifacts=[{"kind": "manifest", "sha256": H}]),
}
LIB6, LIB7, COMMIT_C = "f" * 64, "7" * 64, "9" * 40


def historical_native(same_hash=False, skipped=0, unvalidated=True):
    r5 = {"notebook": "05-native-sm120-compiler-preflight", "status": "PASS"}
    steps = {"abi_symbols": {"ok": True, "stdout": "T atalla_abi_version"}, "ldd": {"ok": True}}
    r6 = {"notebook": "06-native-sm120-build-and-smoke", "status": "SMOKE_PASSED", "commit": COMMIT_C, "library_sha256": LIB6,
          "steps": steps, **({"release_status": "UNVALIDATED"} if unvalidated else {})}
    r7 = {"notebook": "07-native-sm120-correctness", "status": "PASS", "commit": COMMIT_C, "library_sha256": LIB6 if same_hash else LIB7,
          "collected_count": 12, "test_counts": {"passed": 12 - skipped, "failure": 0, "error": 0, "skipped": skipped},
          "suite_counts": {"cpu": {"passed": 5}, "gpu": {"passed": 7}}, **({"release_status": "UNVALIDATED"} if unvalidated else {})}
    return {"05.json": r5, "06.json": r6, "07.json": r7}


def gpu_benchmark(good=True):
    run = {"rows": 1000000, "median_s": 0.01, "p95_s": 0.012, "rows_per_s": 1e8, "peak_vram_mib": 900, "correct": True, "synchronized": True}
    return {"notebook": "08-duckdb-polars-cudf-benchmark", "status": "MEASURED", "cudf": ({"version": "26.8.1", "runs": [run]} if good else None)}


WORKER_H = "c" * 64


def integration_doc(nb, kinds, status="GPU_INTEGRATION_PASS", operations=None, schema="atalla.rapids-integration/2", sdk=("0.1.0a1", "d" * 40), **more):
    ops = operations if operations is not None else [{"op": "dedupe_exact", "requested_backend": "rapids-worker-gpu", "actual_backend": "cudf-gpu",
                                                      "status": "PASS", "same_as_cpu": True, "rapids": {"synchronized": True, "versions": {"cuvs-cu13": "26.8.1"}}}]
    doc = {"schema": schema, "notebook": nb, "validation_kind": kinds, "status": status, "worker_source_sha256": WORKER_H, "cpu_evidence_sha256": H,
           "sdk": {"version": sdk[0], "commit": sdk[1]}, "checks": [{"name": "c", "passed": True}], "counts": {"checks": 1, "passed": 1, "failed": 0},
           "operations": ops, "backend": {"requested": "gpu", "actual": "rapids-worker"}, "files": []}
    doc.update(more)
    return doc


def cuvs_doc(**more):
    op = {"op": "cuvs_search", "requested_backend": "cuvs-gpu", "actual_backend": "cuvs-gpu", "status": "PASS", "same_as_cpu": True,
          "rapids": {"synchronized": True, "versions": {"cuvs-cu13": "26.8.1"}}}
    return integration_doc("11-embedding-similarity-and-cuvs", "cuvs", operations=[op], recall_at_k=1.0, **more)


def worker_docs():
    return {"09": integration_doc("09-data-profiling-and-quality", ["standalone_rapids", "sdk_worker"]),
            "10": integration_doc("10-deduplication-and-privacy", "sdk_worker"),
            "12": integration_doc("12-ai-training-dataset-preparation", "sdk_worker"), "11": cuvs_doc()}


def run_gates(sources, integration_sources=None, **kwargs):
    loaded = ingest(sources)
    integrations = ingest_integrations(integration_sources, loaded["records"]) if integration_sources is not None else None
    return evaluate(loaded, integrations=integrations, **kwargs)


# 1) the archive as recorded on 2026-12-12: native smoke ran, 07 passed, 08 had cudf=null, 09 errored
archive = {**historical_native(), "08.json": gpu_benchmark(good=False), "09.json": {"notebook": "09-data-profiling-and-quality", "status": "ERROR"},
           "02.json": {"notebook": "02-rapids-installation-validation", "status": "ATTENTION", "log": "cudaErrorInsufficientDriver"},
           "04.json": {"notebook": "04-sirius-gpu-validation", "status": "BLOCKED_IO_URING"}}
r = run_gates(archive)
ev.check("archive facts: CPU gate fails (09 ERROR, others missing) => RELEASE_BLOCKED", "RELEASE_BLOCKED" in r["statuses"] and not r["gates"]["cpu_sdk"]["passed"])
ev.check("archive facts: 06/07 pass but different binary hashes => EXPERIMENTAL, not a pass",
         r["gates"]["native_sm120"]["level"] == "EXPERIMENTAL" and "NATIVE_SM120_EXPERIMENTAL" in r["statuses"])
ev.check("archive facts: MEASURED with cudf=null never passes the GPU benchmark gate", not r["gates"]["gpu_benchmark"]["passed"])
ev.check("archive facts: the CUDA/RAPIDS driver mismatch stays visible", any("driver" in b for b in r["blockers"]))
ev.check("archive facts: Sirius BLOCKED_IO_URING is a note and appears in no gate's reasons",
         any("BLOCKED_IO_URING" in n for n in r["notes"])
         and not any("04" in reason or "Sirius" in reason for g in r["gates"].values() for reason in g["reasons"]))
ev.check("archive facts: GPU_TESTED is never granted", "GPU_TESTED" not in r["statuses"] and "GPU_VALIDATION_INCOMPLETE" in r["statuses"])

# 2) a CPU-only success
r = run_gates(GOOD_CPU_SET)
ev.check("valid CPU evidence => CPU_ALPHA_READY and still GPU_VALIDATION_INCOMPLETE",
         r["statuses"][:1] == ["CPU_ALPHA_READY"] and "GPU_VALIDATION_INCOMPLETE" in r["statuses"] and "RELEASE_BLOCKED" not in r["statuses"])
ev.check("commit-verified SDK evidence => SDK_PROVENANCE_VERIFIED", "SDK_PROVENANCE_VERIFIED" in r["statuses"] and r["gates"]["sdk_provenance"]["passed"])


def with_provenance(kind):
    return {name: (new_evidence(name[:-4], "CPU_ONLY" if name.startswith("13") else "PASS", provenance=kind,
                                artifacts=[{"kind": "manifest" if name.startswith("13") else "sft-train", "sha256": H}])
                   if name[:2] in {"12", "13"} else new_evidence(name[:-4], provenance=kind))
            for name in GOOD_CPU_SET}


r = run_gates(with_provenance("wheel"))
ev.check("an API-compatible wheel runs (CPU_ALPHA_READY) but is never reported as pin-verified",
         "CPU_ALPHA_READY" in r["statuses"] and "SDK_PROVENANCE_UNVERIFIED" in r["statuses"]
         and "SDK_PROVENANCE_VERIFIED" not in r["statuses"] and not r["gates"]["sdk_provenance"]["passed"])
r = run_gates(with_provenance("none"))
ev.check("evidence from before provenance existed is unverified, not a new verified pass",
         "SDK_PROVENANCE_UNVERIFIED" in r["statuses"] and any("no SDK provenance" in x for x in r["gates"]["sdk_provenance"]["reasons"]))
forged = new_evidence("09-data-profiling-and-quality")
forged["sdk"]["commit"] = None  # claims commit_verified but records no commit
forged["integrity"] = {"evidence_body_sha256": sha256_bytes(canonical_json({k: v for k, v in forged.items() if k != "integrity"}))}
r = run_gates({**GOOD_CPU_SET, "09-data-profiling-and-quality.zip": forged})
ev.check("commit_verified without a recorded matching commit is a contradiction and is rejected",
         r["evidence_seen"]["09-data-profiling-and-quality"]["valid"] is False and not r["gates"]["cpu_sdk"]["passed"])

# 3) everything earned
full = {**GOOD_CPU_SET, **historical_native(same_hash=True, unvalidated=False), "08.json": gpu_benchmark(True),
        "11.zip": new_evidence("11-embedding-similarity-and-cuvs", "CPU_ONLY")}
WD = worker_docs()
r = run_gates(full, {f"{k}.json": v for k, v in WD.items()})
ev.check("all gates satisfied on real-looking evidence => GPU_TESTED", "GPU_TESTED" in r["statuses"] and "GPU_VALIDATION_INCOMPLETE" not in r["statuses"], statuses=r["statuses"])
r = run_gates({**full, "08.json": gpu_benchmark(False)}, {f"{k}.json": v for k, v in WD.items()})
ev.check("same evidence but 08 with cudf=null => no GPU_TESTED", "GPU_TESTED" not in r["statuses"])
r = run_gates(full)
ev.check("no integration evidence at all (CPU evidence only) => no GPU_TESTED and no SDK_WORKER_GPU_VALIDATED",
         "GPU_TESTED" not in r["statuses"] and "SDK_WORKER_GPU_VALIDATED" not in r["statuses"])
r = run_gates(full, {**{f"{k}.json": v for k, v in WD.items()}, "11.json": cuvs_doc(status="GPU_UNAVAILABLE")})
ev.check("cuVS GPU_UNAVAILABLE => no GPU_TESTED", "GPU_TESTED" not in r["statuses"])
r = run_gates(full, {f"{k}.json": v for k, v in WD.items()})
ev.check("verified SDK worker GPU operations earn SDK_WORKER_GPU_VALIDATED", "SDK_WORKER_GPU_VALIDATED" in r["statuses"], statuses=r["statuses"])
ev.check("evidence classes keep standalone RAPIDS, SDK worker, cuVS, benchmark and native CUDA apart",
         r["evidence_classes"]["standalone_rapids"] == ["09-data-profiling-and-quality"] and r["evidence_classes"]["cuvs"] == ["11-embedding-similarity-and-cuvs"]
         and "10-deduplication-and-privacy" in r["evidence_classes"]["sdk_worker"] and r["evidence_classes"]["benchmark"] == ["08-duckdb-polars-cudf-benchmark"]
         and len(r["evidence_classes"]["native_cuda"]) == 3)
only_probe = {**WD, "10": integration_doc("10-deduplication-and-privacy", "standalone_rapids"), "12": integration_doc("12-ai-training-dataset-preparation", "standalone_rapids")}
r = run_gates(full, {f"{k}.json": v for k, v in only_probe.items()})
ev.check("standalone RAPIDS probes never satisfy the SDK worker gate", "SDK_WORKER_GPU_VALIDATED" not in r["statuses"] and "GPU_TESTED" not in r["statuses"])
cpu_op = [{"op": "dedupe_exact", "actual_backend": "polars-cpu", "status": "PASS", "same_as_cpu": True}]
r = run_gates(full, {f"{k}.json": v for k, v in {**WD, "10": integration_doc("10-deduplication-and-privacy", "sdk_worker", operations=cpu_op)}.items()})
ev.check("a CPU-fallback operation recorded as a GPU pass is rejected as a contradiction",
         r["integration_seen"]["10-deduplication-and-privacy"]["valid"] is False and "SDK_WORKER_GPU_VALIDATED" not in r["statuses"])
r = run_gates(full, {**{f"{k}.json": v for k, v in WD.items()}, "10.json": integration_doc("10-deduplication-and-privacy", "sdk_worker", schema="atalla.something/2")})
ev.check("an unknown integration schema is not trusted", not r["integration_seen"]["10-deduplication-and-privacy"]["valid"] and "SDK_WORKER_GPU_VALIDATED" not in r["statuses"])
r = run_gates(full, {f"{k}.json": v for k, v in {**WD, "10": integration_doc("10-deduplication-and-privacy", "sdk_worker", schema="atalla.rapids-integration/3")}.items()})
ev.check("a later integration format with the required fields is still read", "SDK_WORKER_GPU_VALIDATED" in r["statuses"])
r = run_gates(full, {f"{k}.json": v for k, v in {**WD, "10": integration_doc("10-deduplication-and-privacy", "sdk_worker", sdk=("0.1.0a1", "e" * 40))}.items()})
ev.check("integration evidence from a different SDK commit than its CPU evidence is rejected", not r["integration_seen"]["10-deduplication-and-privacy"]["valid"])
r = run_gates(full, {f"{k}.json": v for k, v in {**WD, "10": integration_doc("10-deduplication-and-privacy", "sdk_worker", worker_source_sha256="e" * 64)}.items()})
ev.check("different worker sources across integration evidence are not trusted", "SDK_WORKER_GPU_VALIDATED" not in r["statuses"])
r = run_gates(full, {f"{k}.json": v for k, v in {**WD, "10": integration_doc("10-deduplication-and-privacy", "sdk_worker", cpu_evidence_sha256="zz")}.items()})
ev.check("a malformed linked hash is rejected", not r["integration_seen"]["10-deduplication-and-privacy"]["valid"])
historic = {"schema": "atalla.rapids-integration/1", "notebook": "09-data-profiling-and-quality", "status": "GPU_INTEGRATION_PASS", "cpu_evidence_sha256": H,
            "checks": [{"name": "c", "passed": True}], "backend": {"actual": "standalone-rapids-child"}}
r = run_gates(full, {"09.json": historic})
ev.check("the founder's /1 evidence is read as standalone RAPIDS and never as an SDK worker pass",
         r["integration_seen"]["09-data-profiling-and-quality"]["kinds"] == ["standalone_rapids"] and "SDK_WORKER_GPU_VALIDATED" not in r["statuses"])
r = run_gates(GOOD_CPU_SET, {"11.json": cuvs_doc()})
ev.check("integration evidence without CPU evidence of its notebook cannot be linked and is rejected", not r["integration_seen"]["11-embedding-similarity-and-cuvs"]["valid"])

r = run_gates({**full, **historical_native(same_hash=False, unvalidated=False)})
ev.check("different 06/07 binaries without provenance => native stays EXPERIMENTAL", r["gates"]["native_sm120"]["level"] == "EXPERIMENTAL")
provenance = {"built_library_sha256": LIB6, "tested_library_sha256": LIB7, "reproducible_build": True, "source_commit": COMMIT_C}
r = run_gates({**full, **historical_native(same_hash=False, unvalidated=False)}, provenance=provenance)
ev.check("different binaries with a matching reproducible-build record => native gate passes", r["gates"]["native_sm120"]["level"] == "PASS")
r = run_gates({**full, **historical_native(same_hash=True, skipped=2, unvalidated=False)})
ev.check("a skipped native test blocks the native gate", r["gates"]["native_sm120"]["level"] == "FAIL")
r = run_gates({**full, "09-data-profiling-and-quality.zip": new_evidence("09-data-profiling-and-quality", sdk=("0.1.0a1", "e" * 40))})
ev.check("mismatched SDK commits across notebooks are incompatible", not r["gates"]["cpu_sdk"]["passed"] and "RELEASE_BLOCKED" in r["statuses"])
r = run_gates(GOOD_CPU_SET, expected_sdk="b" * 40)
ev.check("ATALLA_EXPECTED_SDK_COMMIT is enforced", not r["gates"]["cpu_sdk"]["passed"])
r = run_gates({**full, "02.json": {"notebook": "02-rapids-installation-validation", "status": "ATTENTION", "detail": "cudaErrorInsufficientDriver"}})
ev.check("an unresolved insufficient-driver record blocks the GPU gates", "GPU_TESTED" not in r["statuses"] and r["blockers"])

# 4) contradictory, forged and malformed input
bad = dict(GOOD_CPU_SET["09-data-profiling-and-quality.zip"])
bad["checks"] = [{"name": "c", "passed": False, "detail": ""}] + bad["checks"][1:]
r = run_gates({**GOOD_CPU_SET, "09-data-profiling-and-quality.zip": bad})
ev.check("PASS status with failed checks and a broken integrity hash is rejected", not r["evidence_seen"]["09-data-profiling-and-quality"]["valid"] and "RELEASE_BLOCKED" in r["statuses"])
forged = new_evidence("10-deduplication-and-privacy")
forged["status"] = "PASS"
forged["checks"][0]["name"] = "edited after hashing"
r = run_gates({**GOOD_CPU_SET, "10-deduplication-and-privacy.zip": forged})
ev.check("an edited evidence file fails its integrity hash", not r["gates"]["cpu_sdk"]["passed"])
r = run_gates({**GOOD_CPU_SET, "again.zip": new_evidence("09-data-profiling-and-quality")})
ev.check("duplicate evidence for one notebook is rejected", any("duplicate" in x["reason"] for x in r["rejected_inputs"]) and not r["gates"]["cpu_sdk"]["passed"])
r = run_gates({**GOOD_CPU_SET, "mystery.json": {"hello": "world"}})
ev.check("evidence of unknown origin is rejected, not guessed", any("cannot tell" in x["reason"] for x in r["rejected_inputs"]))

fixtures = WORK / "zips"
fixtures.mkdir()


def make_zip(name, entries):
    target = fixtures / name
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as bundle:
        for entry_name, data in entries:
            bundle.writestr(entry_name, data)
    return target


def rejected(path, member="evidence.json"):
    try:
        load_evidence_file(path, member)
        return False
    except EvidenceRejected:
        return True


ok_zip = make_zip("ok.zip", [("evidence.json", json.dumps(new_evidence("09-data-profiling-and-quality")))])
ev.check("a well-formed evidence ZIP loads", load_evidence_file(ok_zip)["notebook"] == "09-data-profiling-and-quality")
integration_zip = make_zip("integration.zip", [("rapids-integration.json", json.dumps(WD["10"]))])
ev.check("the integration ZIP loads through the same safe loader", load_evidence_file(integration_zip, "rapids-integration.json")["status"] == "GPU_INTEGRATION_PASS")
ev.check("an evidence ZIP is not accepted where an integration ZIP is expected", rejected(ok_zip, "rapids-integration.json"))
ev.check("zip-slip entry name is rejected", rejected(make_zip("slip.zip", [("../evidence.json", "{}")])))
ev.check("absolute entry name is rejected", rejected(make_zip("abs.zip", [("/evidence.json", "{}")])))
ev.check("backslash entry name is rejected", rejected(make_zip("bs.zip", [("a\\evidence.json", "{}")])))
ev.check("a ZIP without evidence.json is rejected", rejected(make_zip("none.zip", [("other.json", "{}")])))
dup = fixtures / "dup.zip"
with zipfile.ZipFile(dup, "w") as bundle:
    bundle.writestr("evidence.json", "{}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the library warns about the very thing this fixture builds
        bundle.writestr("evidence.json", "{}")
ev.check("duplicate entry names are rejected", rejected(dup))
ev.check("a decompression bomb (entry over the size cap) is rejected",
         rejected(make_zip("bomb.zip", [("evidence.json", "{" + " " * (MAX_ENTRY_BYTES + 10) + "}")])))
ev.check("too many entries are rejected", rejected(make_zip("many.zip", [(f"f{i}.txt", "x") for i in range(MAX_ZIP_ENTRIES + 1)] + [("evidence.json", "{}")])))
(fixtures / "corrupt.zip").write_bytes(b"PK\x03\x04 this is not a zip")
ev.check("a corrupt ZIP is rejected", rejected(fixtures / "corrupt.zip"))
ev.check("non-JSON content is rejected", rejected(make_zip("text.zip", [("evidence.json", "<html>")])))
ev.check("a JSON array (not an object) is rejected", rejected(make_zip("arr.zip", [("evidence.json", "[1,2]")])))
(fixtures / "x.txt").write_text("{}")
ev.check("an unsupported file type is rejected", rejected(fixtures / "x.txt"))
link = fixtures / "link.json"
link.symlink_to(fixtures / "ok.zip")
ev.check("a symlink is rejected", rejected(link))
ev.check("pickle-looking content is just data and is rejected as JSON", rejected(make_zip("pickle.zip", [("evidence.json", b"\x80\x04\x95")])))

# %% [markdown]
# ## Consolidate the evidence you supplied


# %%
supplied = [Path(p) for p in os.environ.get("ATALLA_EVIDENCE_PATHS", "").split(os.pathsep) if p]
if not supplied:
    for evidence_name in sorted(NEW_FORMAT - {NOTEBOOK_NAMES["15"]}):
        candidate = OUTPUT_ROOT / evidence_name / f"{evidence_name}-evidence.zip"
        if candidate.is_file():
            supplied.append(candidate)
sources = {}
for path in supplied:
    try:
        sources[path.name] = load_evidence_file(path)
    except EvidenceRejected as error:
        sources[path.name] = error
integration_supplied = [Path(p) for p in os.environ.get("ATALLA_INTEGRATION_PATHS", "").split(os.pathsep) if p]
if not integration_supplied:
    for evidence_name in sorted(NEW_FORMAT - {NOTEBOOK_NAMES["15"], NOTEBOOK_NAMES["14"]}):
        candidate = OUTPUT_ROOT / evidence_name / "rapids-integration" / "rapids-integration-evidence.zip"
        if candidate.is_file():
            integration_supplied.append(candidate)
integration_sources, evidence_hashes = {}, {}
for path in integration_supplied:
    label = f"{path.parent.parent.name}/{path.name}" if path.parent.name == "rapids-integration" else path.name
    try:
        integration_sources[label] = load_evidence_file(path, "rapids-integration.json")
    except EvidenceRejected as error:
        integration_sources[label] = error
for path in [q for q in supplied if isinstance(sources.get(q.name), dict)]:  # the hash the integration evidence recorded is that of the CPU evidence.json inside the supplied ZIP
    try:
        with zipfile.ZipFile(path) as bundle:
            member = [i for i in bundle.infolist() if Path(i.filename).name == "evidence.json"]
            if len(member) == 1 and member[0].file_size <= MAX_ENTRY_BYTES:
                evidence_hashes[notebook_of(sources[path.name], path.name)] = sha256_bytes(bundle.read(member[0]))  # untrusted ZIP: size already capped
    except (zipfile.BadZipFile, OSError, KeyError, TypeError):
        pass
provenance_path = os.environ.get("ATALLA_NATIVE_PROVENANCE")
provenance = None
if provenance_path:
    try:
        provenance = json.loads(Path(provenance_path).read_text())
    except (OSError, ValueError):
        ev.note("ATALLA_NATIVE_PROVENANCE could not be read; treated as absent")
loaded_cpu = ingest(sources)
report = evaluate(loaded_cpu, os.environ.get("ATALLA_EXPECTED_SDK_COMMIT"), os.environ.get("ATALLA_EXPECTED_CUDA_COMMIT"), provenance,
                  ingest_integrations(integration_sources, loaded_cpu["records"], evidence_hashes))
report["generated_utc"] = utc_now()
report["inputs_supplied"] = len(supplied)
report["integration_inputs_supplied"] = len(integration_supplied)
report["claims_not_made"] = ["No GPU claim is made unless its gate passed on supplied evidence.",
                             "Evidence integrity hashes detect corruption; they are not signatures."]
print("release statuses:", report["statuses"])
for gate, value in report["gates"].items():
    print(f"  {gate}: {'PASS' if value['passed'] else value.get('level', 'NOT PASSED')}")

# %% [markdown]
# ## Outputs

# %%
report_path = WORK / "release-evidence.json"
report_path.write_text(json.dumps(sanitize(report), indent=2, sort_keys=True) + "\n")
lines = ["# Atalla release evidence checklist", "", f"Generated {report['generated_utc']}. Statuses: **{', '.join(report['statuses'])}**", ""]
for gate, value in report["gates"].items():
    mark = "x" if value["passed"] else " "
    lines.append(f"- [{mark}] **{gate}**" + ("" if value["passed"] else f" ({value.get('level', 'not passed')})"))
    lines += [f"    - {sanitize(reason)}" for reason in value["reasons"]]
lines += ["", "## Visible blockers", *([f"- {sanitize(b)}" for b in report["blockers"]] or ["- none recorded"]),
          "", "## Notes", *([f"- {sanitize(n)}" for n in report["notes"]] or ["- none"]),
          "", "## Missing validations", *([f"- {sanitize(m)}" for m in report["missing_validations"]] or ["- none"]),
          "", "## Rejected inputs", *([f"- {sanitize(x['source'])}: {sanitize(x['reason'])}" for x in report["rejected_inputs"]] or ["- none"])]
checklist_path = WORK / "RELEASE_CHECKLIST.md"
checklist_path.write_text("\n".join(lines) + "\n")
ev.artifact(report_path, "release-report")
ev.artifact(checklist_path, "release-checklist")
ev.data["extra"]["release_statuses"] = report["statuses"]
ev.data["extra"]["gates"] = {k: v["passed"] for k, v in report["gates"].items()}
ev.check("report and checklist were written", report_path.is_file() and checklist_path.is_file())
ev.check("GPU_TESTED is not claimed without passing every GPU gate",
         ("GPU_TESTED" in report["statuses"]) == all([report["gates"]["gpu_vector_search"]["passed"], report["gates"]["sdk_worker_gpu"]["passed"], report["gates"]["native_sm120"]["level"] == "PASS", report["gates"]["gpu_benchmark"]["passed"]]))
ev.limit("The release verdict is in extra.release_statuses; this notebook's own status only reflects its self-tests.")
ev.finalize("PASS")
ev.write()
print(ev.summary())
