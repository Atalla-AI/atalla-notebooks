# %% [markdown]
# # 19 - Same-binary check for the native SM120 notebooks (optional)
#
# Notebooks 06 (build and smoke) and 07 (correctness) of the 2026-12-12 archive recorded **different** library hashes, so
# the native CUDA result is only "experimental". This notebook does not build or run anything. It reads the evidence of a
# 06 and a 07 run **from the same molab session** and states whether they tested the same binary.
#
# How to use it (all in one molab session, opt-in, owner-run):
# 1. run `06-native-sm120-build-and-smoke`, then `07-native-sm120-correctness` without restarting the session;
# 2. download both evidence ZIPs/JSON files and point `ATALLA_NATIVE_06` and `ATALLA_NATIVE_07` at them
#    (or leave them in the default output folders);
# 3. run this notebook. `SAME_BINARY` requires equal library SHA-256 **and** equal source commit in both records.
#
# With nothing supplied the status is `NOT_RUN`. Hashes show the files are identical; they are not signatures and do not
# prove how the binary was built. Native CUDA and Sirius are optional for the Atalla alpha.

# %%
NOTEBOOK = "19-sm120-same-binary"

# @@PRELUDE@@

# %%
os.environ.setdefault("ATALLA_CPU_ONLY", "1")
OUTPUT_ROOT = resolve_output_root()
OUT, WORK = prepare_output(NOTEBOOK, OUTPUT_ROOT)
ev = Evidence(NOTEBOOK, "same-binary verdict from supplied 06/07 evidence (no build, no GPU)", OUT)
ev.set_backend("cpu", "cpu", gpu=False)

MAX_BYTES = 4 * 1024 * 1024
HEX64, HEX40 = re.compile(r"^[0-9a-f]{64}$"), re.compile(r"^[0-9a-f]{40}$")

# %% [markdown]
# ## Safe loading

# %%
def read_record(path):
    """Parse one JSON evidence file or the single JSON member of a small ZIP; any problem returns (None, reason)."""
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        return None, f"{path.name}: not a regular file"
    try:
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as bundle:
                members = [i for i in bundle.infolist() if i.filename.lower().endswith(".json") and not i.filename.startswith(("/", "..")) and ".." not in Path(i.filename).parts and "\\" not in i.filename]
                if len(members) != 1 or members[0].file_size > MAX_BYTES:
                    return None, f"{path.name}: expected exactly one small JSON member"
                data = bundle.read(members[0])[: MAX_BYTES + 1]
        else:
            if path.stat().st_size > MAX_BYTES:
                return None, f"{path.name}: larger than {MAX_BYTES} bytes"
            data = path.read_bytes()
        value = json.loads(data.decode("utf-8"))
    except (OSError, ValueError, zipfile.BadZipFile, UnicodeDecodeError, RecursionError) as error:
        return None, f"{path.name}: unreadable ({type(error).__name__})"
    return (value, None) if isinstance(value, dict) else (None, f"{path.name}: top level is not an object")


def find_record(variable, folder):
    given = os.environ.get(variable)
    if given:
        return Path(given)
    root = OUTPUT_ROOT / folder
    for candidate in ("evidence.json", f"{folder}-evidence.zip"):
        if (root / candidate).is_file():
            return root / candidate
    return None


# %% [markdown]
# ## Verdict

# %%
sources = {"06": find_record("ATALLA_NATIVE_06", "06-native-sm120-build-and-smoke"), "07": find_record("ATALLA_NATIVE_07", "07-native-sm120-correctness")}
records, problems = {}, []
for label, source in sources.items():
    if source is None:
        problems.append(f"{label}: no evidence supplied")
        continue
    record, problem = read_record(source)
    if problem:
        problems.append(problem)
    else:
        records[label] = record
verdict = {"verdict": "NOT_RUN", "problems": problems}
if len(records) == 2:
    one, two = records["06"], records["07"]
    hashes = (one.get("library_sha256"), two.get("library_sha256"))
    commits = (one.get("commit"), two.get("commit"))
    well_formed = all(isinstance(h, str) and HEX64.match(h) for h in hashes) and all(isinstance(c, str) and HEX40.match(c) for c in commits)
    ev.check("both records carry a 64-hex library hash and a 40-hex source commit", well_formed)
    if well_formed:
        same_library, same_commit = hashes[0] == hashes[1], commits[0] == commits[1]
        ev.check("06 and 07 tested the same library file (equal SHA-256)", same_library, built=hashes[0], tested=hashes[1])
        ev.check("06 and 07 are from the same source commit", same_commit, built=commits[0], tested=commits[1])
        verdict.update(verdict="SAME_BINARY" if same_library and same_commit else "DIFFERENT_BINARIES", built_sha256=hashes[0], tested_sha256=hashes[1],
                       commit=commits[0] if same_commit else None)
    else:
        verdict["verdict"] = "INVALID_EVIDENCE"
    verdict["statuses"] = {"06": one.get("status"), "07": two.get("status")}
    verdict["release_status"] = {"06": one.get("release_status"), "07": two.get("release_status")}
else:
    ev.skip("same-binary comparison", "; ".join(problems) or "no evidence supplied")
ev.data["extra"]["same_binary"] = verdict
print("verdict:", verdict["verdict"])

# %% [markdown]
# ## Evidence

# %%
ev.limit("This notebook builds and runs nothing. A matching hash proves the two runs used identical bytes, not that the build is reproducible or signed.")
ev.limit("SAME_BINARY does not by itself pass notebook 15's native gate: that gate also requires a clean 07 result and no skipped tests.")
ev.finalize("PASS")
ev.write()
print(ev.summary())
