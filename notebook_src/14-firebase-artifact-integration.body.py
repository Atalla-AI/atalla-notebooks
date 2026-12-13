# %% [markdown]
# # 14 - Firebase artifact integration (offline payload; optional local emulator)
#
# Turns the manifest produced by notebook 13 into **metadata-only** registration requests shaped like
# the Atalla Firebase API (`POST /v1/artifacts/register`). File contents are never uploaded.
#
# Statuses, kept deliberately separate:
# * `PAYLOAD_READY` - the payload was built and validated offline from an authentic notebook-13
#   hand-off whose files re-hash correctly. It is **not** an authenticated Firebase integration.
# * `PAYLOAD_FIXTURE_ONLY` - notebook 13 output was not found, so a fixture run was used to test the
#   builder. Never release evidence.
# * `EMULATOR_VALIDATED` - registration was actually performed against a **local** Firebase emulator
#   and API (loopback only) with throw-away emulator users, including tenant isolation.
#   It is not a deployed-service test. No production writes, no real credentials.
#
# Inputs: `ATALLA_HANDOFF_PATH` (default `<output>/13-atalla-sdk-end-to-end/export/handoff.json`),
# `ATALLA_WORKSPACE_ID` (default `demo-workspace`). Emulator mode needs `ATALLA_FIREBASE_EMULATOR=1`,
# `ATALLA_FIREBASE_AUTH_EMULATOR_HOST` (host:port) and `ATALLA_FIREBASE_API_URL` (http://127.0.0.1:port).

# %%
NOTEBOOK = "14-firebase-artifact-integration"

# @@PRELUDE@@

# %%
import urllib.error
import urllib.parse
import urllib.request
import uuid

ALLOW_SDK_INSTALL = False  # visible opt-in: set True to let this notebook add ONLY the verified atalla-ai release wheel (--no-deps) to this environment
OUTPUT_ROOT = resolve_output_root()
OUT, WORK = prepare_output(NOTEBOOK, OUTPUT_ROOT)
ev = Evidence(NOTEBOOK, "offline Firebase registration payload; emulator registration only when requested", OUT)
ev.set_backend("cpu", "cpu", gpu=False)

# Mirrors atalla-firebase/api/routes/artifacts.py. A drift test lives in that repository.
ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
SHA_PATTERN = re.compile(r"^[0-9a-f]{64}$")
API_KINDS = ("data", "report", "manifest", "notebook")
KIND_MAP = {"dataset": "data", "report": "report", "rejection_manifest": "manifest",
            "review_queue": "report", "manifest": "manifest", "notebook": "notebook"}
WORKSPACE_ID = os.environ.get("ATALLA_WORKSPACE_ID", "demo-workspace")


class PayloadError(ValueError):
    pass


def validate_artifact_request(body: dict) -> dict:
    """Validate one request body exactly as the API model would; raise PayloadError otherwise."""
    expected = {"workspace_id", "name", "kind", "bytes", "rows", "sha256"}
    if set(body) - expected or {"workspace_id", "name", "kind", "bytes", "sha256"} - set(body):
        raise PayloadError(f"unexpected or missing fields: {sorted(set(body) ^ expected)}")
    if not isinstance(body["workspace_id"], str) or not ID_PATTERN.match(body["workspace_id"]):
        raise PayloadError("workspace_id must match the identifier pattern (no slashes or dots)")
    name = body["name"]
    if (not isinstance(name, str) or not 1 <= len(name) <= 200 or name.startswith("/") or "\\" in name
            or ".." in Path(name).parts or any(ord(c) < 32 for c in name)):
        raise PayloadError("name must be a short relative path without traversal or control characters")
    if body["kind"] not in API_KINDS:
        raise PayloadError(f"kind must be one of {API_KINDS}")
    if not isinstance(body["bytes"], int) or isinstance(body["bytes"], bool) or body["bytes"] < 0:
        raise PayloadError("bytes must be a non-negative integer")
    if body.get("rows") is not None and (not isinstance(body["rows"], int) or body["rows"] < 0):
        raise PayloadError("rows must be a non-negative integer or null")
    if not isinstance(body["sha256"], str) or not SHA_PATTERN.match(body["sha256"]):
        raise PayloadError("sha256 must be 64 lowercase hex characters")
    return body


def build_registration(handoff_file: Path, workspace_id: str) -> dict:
    """Verify the hand-off against the files on disk, then build the deterministic payload."""
    handoff = json.loads(Path(handoff_file).read_text())
    if handoff.get("schema") != "atalla.handoff/1" or handoff.get("notebook") != "13-atalla-sdk-end-to-end":
        raise PayloadError("not a notebook 13 hand-off")
    root = handoff_file.parent / "workspace"
    manifest_file = safe_join(root, handoff["manifest"])
    if sha256_file(manifest_file) != handoff["manifest_sha256"]:
        raise PayloadError("manifest does not match the hand-off hash")
    recorded = {a["path"]: a["sha256"] for a in handoff["artifacts"]}
    problems = independent_verify(manifest_file, root, recorded)
    if problems:
        raise PayloadError("artifact verification failed: " + "; ".join(problems[:3]))
    requests = []
    for item in sorted(handoff["artifacts"], key=lambda a: a["path"]):
        requests.append(validate_artifact_request({
            "workspace_id": workspace_id, "name": item["path"], "kind": KIND_MAP[item["kind"]],
            "bytes": item["bytes"], "rows": item["rows"], "sha256": item["sha256"]}))
    requests.append(validate_artifact_request({
        "workspace_id": workspace_id, "name": handoff["manifest"], "kind": "manifest",
        "bytes": manifest_file.stat().st_size, "rows": None, "sha256": handoff["manifest_sha256"]}))
    payload = {"schema": "atalla.registration-payload/1", "workspace_id": workspace_id,
               "pipeline_spec_sha256": handoff.get("pipeline_spec_sha256"),
               "manifest_sha256": handoff["manifest_sha256"], "requests": requests}
    payload["payload_sha256"] = sha256_bytes(canonical_json({k: v for k, v in payload.items()}))
    return payload


# %% [markdown]
# ## Locate the notebook-13 hand-off (or fall back to a fixture)

# %%
default_handoff = OUTPUT_ROOT / "13-atalla-sdk-end-to-end" / "export" / "handoff.json"
HANDOFF = Path(os.environ.get("ATALLA_HANDOFF_PATH", default_handoff)).expanduser()
FIXTURE = False
if not HANDOFF.is_file():
    FIXTURE = True
    ev.note("No notebook-13 hand-off found; building a fixture run so the builder can still be tested. "
            "Run notebook 13 first (same ATALLA_OUTPUT_DIR) for a real PAYLOAD_READY.")
    os.environ.setdefault("ATALLA_CPU_ONLY", "1")
    atalla = require_sdk(ev, OUTPUT_ROOT, ALLOW_SDK_INSTALL)
    import csv

    from atalla import Dataset, Pipeline

    fixture_ws = WORK / "fixture"
    fixture_ws.mkdir()
    with open(fixture_ws / "tickets.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "text"])
        writer.writerows([[i, f"ticket text number {i}"] for i in range(30)] + [[1, "ticket text number 1"]])
    run = (Pipeline(pipeline_id="nb14-fixture").load(Dataset.from_csv(fixture_ws / "tickets.csv"))
           .remove_duplicates().export("clean.parquet").execute(fixture_ws))
    export = WORK / "fixture-export"
    shutil.copytree(fixture_ws, export / "workspace")
    manifest_sha = sha256_file(export / "workspace" / run["manifest"])
    HANDOFF = export / "handoff.json"
    HANDOFF.write_text(json.dumps({
        "schema": "atalla.handoff/1", "notebook": "13-atalla-sdk-end-to-end", "manifest": run["manifest"],
        "manifest_sha256": manifest_sha, "pipeline_spec_sha256": None,
        "artifacts": [{"path": a["path"], "kind": a["kind"], "rows": a["rows"], "bytes": a["bytes"],
                       "sha256": sha256_file(export / "workspace" / a["path"])} for a in run["artifacts"]]}))
ev.input("handoff.json", HANDOFF)
ev.data["extra"]["fixture"] = FIXTURE

# %% [markdown]
# ## Offline payload

# %%
payload = ev.guarded("build payload", build_registration, HANDOFF, WORKSPACE_ID)
if payload:
    again = build_registration(HANDOFF, WORKSPACE_ID)
    ev.check("payload is deterministic (rebuilt hash equals)", payload["payload_sha256"] == again["payload_sha256"])
    ev.check("every request passes the API-shape validation", all(validate_artifact_request(dict(r)) for r in payload["requests"]))
    ev.check("kinds are limited to the API's four kinds and no file contents are included",
             {r["kind"] for r in payload["requests"]} <= set(API_KINDS)
             and all(set(r) == {"workspace_id", "name", "kind", "bytes", "rows", "sha256"} for r in payload["requests"]))
    ev.check("the pipeline manifest is registered as kind 'manifest'",
             any(r["kind"] == "manifest" and r["name"].endswith("manifest.json") for r in payload["requests"]))
    payload_file = WORK / "registration-payload.json"
    payload_file.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    ev.artifact(payload_file, "registration-payload", rows=len(payload["requests"]))
    ev.data["extra"]["requests"] = len(payload["requests"])
    ev.data["extra"]["payload_sha256"] = payload["payload_sha256"]

# %% [markdown]
# ## Negative tests: the builder must refuse bad input

# %%
good = {"workspace_id": WORKSPACE_ID, "name": "clean.parquet", "kind": "data", "bytes": 1, "rows": 1, "sha256": "a" * 64}
bad_cases = {
    "path traversal in name": {**good, "name": "../secrets.txt"},
    "absolute name": {**good, "name": "/etc/passwd"},
    "backslash name": {**good, "name": "a\\b"},
    "name too long": {**good, "name": "x" * 201},
    "workspace id with slash": {**good, "workspace_id": "a/b"},
    "workspace id with dots": {**good, "workspace_id": ".."},
    "uppercase sha": {**good, "sha256": "A" * 64},
    "short sha": {**good, "sha256": "a" * 63},
    "unknown kind": {**good, "kind": "model"},
    "negative bytes": {**good, "bytes": -1},
    "extra field": {**good, "download_url": "x"},
    "missing field": {k: v for k, v in good.items() if k != "sha256"},
}
for label, body in bad_cases.items():
    try:
        validate_artifact_request(body)
        refused = False
    except PayloadError:
        refused = True
    ev.check(f"refused: {label}", refused)
validate_artifact_request(dict(good))  # the control must pass

if payload:
    broken = WORK / "broken"
    shutil.copytree(HANDOFF.parent, broken)
    target = next(broken.glob("workspace/*.parquet"), None) or next(broken.glob("workspace/**/*.jsonl"))
    target.write_bytes(target.read_bytes() + b"\n")
    try:
        build_registration(broken / "handoff.json", WORKSPACE_ID)
        refused = False
    except PayloadError:
        refused = True
    ev.check("a modified output file stops payload construction", refused)

# %% [markdown]
# ## Optional: registration against a LOCAL emulator (never production)


# %%
def http(method, url, body=None, token=None):
    request = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              **({"Authorization": f"Bearer {token}"} if token else {})})
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as error:
        return error.code, {}


def loopback(url: str) -> bool:
    host = urllib.parse.urlparse(url if "//" in url else f"http://{url}").hostname
    return host in {"127.0.0.1", "localhost", "::1"}


def emulator_user(auth_host: str):
    status, data = http("POST", f"http://{auth_host}/identitytoolkit.googleapis.com/v1/accounts:signUp?key=demo-key",
                        {"email": f"{uuid.uuid4().hex}@example.com", "password": "emulator-only-123", "returnSecureToken": True})
    if status != 200:
        raise RuntimeError(f"emulator sign-up failed with HTTP {status}")
    return data["localId"], data["idToken"]


STATUS = "PAYLOAD_FIXTURE_ONLY" if FIXTURE else "PAYLOAD_READY"
if os.environ.get("ATALLA_FIREBASE_EMULATOR") != "1":
    ev.skip("emulator registration", "ATALLA_FIREBASE_EMULATOR is not 1; offline payload validation only")
elif not payload:
    ev.skip("emulator registration", "no valid payload to register")
else:
    auth_host = os.environ.get("ATALLA_FIREBASE_AUTH_EMULATOR_HOST", "")
    api_url = os.environ.get("ATALLA_FIREBASE_API_URL", "").rstrip("/")
    if not (auth_host and api_url and loopback(auth_host) and loopback(api_url)):
        ev.check("emulator endpoints are configured and loopback-only", False)
    else:
        def emulator_round_trip():
            owner, owner_token = emulator_user(auth_host)
            stranger, stranger_token = emulator_user(auth_host)
            own_requests = [{**r, "workspace_id": owner} for r in payload["requests"]]
            created = [http("POST", f"{api_url}/v1/artifacts/register", r, owner_token) for r in own_requests]
            ev.check("owner registers every artifact (HTTP 201 with an id)",
                     all(code == 201 and body.get("artifact_id") for code, body in created), n=len(created))
            ev.check("no token is rejected (401)", http("POST", f"{api_url}/v1/artifacts/register", own_requests[0])[0] == 401)
            ev.check("a forged token is rejected (401)", http("POST", f"{api_url}/v1/artifacts/register", own_requests[0], "forged")[0] == 401)
            ev.check("another user cannot write into the owner's workspace (404, no existence leak)",
                     http("POST", f"{api_url}/v1/artifacts/register", own_requests[0], stranger_token)[0] == 404)
            ev.check("the owner cannot write into someone else's workspace (404)",
                     http("POST", f"{api_url}/v1/artifacts/register", {**own_requests[0], "workspace_id": stranger}, owner_token)[0] == 404)
            ev.check("the API rejects an invalid hash (422)",
                     http("POST", f"{api_url}/v1/artifacts/register", {**own_requests[0], "sha256": "xyz"}, owner_token)[0] == 422)
        try:
            emulator_round_trip()
            if not ev.failed_checks():
                STATUS = "EMULATOR_VALIDATED"
        except (OSError, RuntimeError) as exc:
            ev.error("emulator round trip", exc)
            ev.check("emulator and API are reachable on loopback", False)
            STATUS = "DEPENDENCY_BLOCKED"

# %% [markdown]
# ## Evidence

# %%
ev.limit("Metadata only: names, sizes, row counts and SHA-256 values. File contents are never sent.")
ev.limit("PAYLOAD_READY is an offline check. Only EMULATOR_VALIDATED involved a (local, emulated) service, "
         "and neither is a deployed-service or production test.")
if STATUS == "DEPENDENCY_BLOCKED":
    ev.finalize(status="DEPENDENCY_BLOCKED")
else:
    ev.finalize(STATUS if not ev.failed_checks() else "FAILED")
ev.write()
print(ev.summary())
