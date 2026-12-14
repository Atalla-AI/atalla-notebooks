"""Compose the marimo notebooks 09-15 from notebook_src/.

    python3.13 scripts/build_marimo_notebooks.py          # write the files
    python3.13 scripts/build_marimo_notebooks.py --check  # exit 1 if a checked-in file is stale

Cell layout of every generated notebook (the layout of the executed molab notebook 09):

    0  title (mo.md)           intro text of the notebook
    1  imports                 first half of notebook_src/rapids_first_cell.py, verbatim
    2  RAPIDS 26.08            second half of notebook_src/rapids_first_cell.py, verbatim
    3  Atalla checks           shared prelude + the notebook body (imports already provided by cell 1)
    4  evidence                evidence summary + a download button for the evidence ZIP
    5  gate                    raises when the notebook's own status is FAILED

Notebooks 00-08 are immutable historical snapshots and are never touched here.
"""

import ast
import builtins
import json
import re
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebook_src"
MARIMO_VERSION = "0.26.1"
NAMES = [
    "09-data-profiling-and-quality", "10-deduplication-and-privacy",
    "11-embedding-similarity-and-cuvs", "12-ai-training-dataset-preparation",
    "13-atalla-sdk-end-to-end", "14-firebase-artifact-integration",
    "15-release-evidence-export", "16-rapids-preflight", "17-duckdb-marimo-sql", "18-gpu-benchmark", "19-sm120-same-binary",
    "20-molab-environment-inventory", "21-molab-dependency-plan", "22-molab-compatibility-drift",
    "23-molab-native-cupy-gpu-validation", "24-molab-native-cuvs-gpu-validation",
]
PASTE_NAMES = ["20-molab-environment-inventory", "21-molab-dependency-plan", "22-molab-compatibility-drift",
               "23-molab-native-cupy-gpu-validation", "24-molab-native-cuvs-gpu-validation"]  # ordinary cell scripts
PASTE_DIR = ROOT / "paste"
RAPIDS_NOTE = """\

> **GPU first cell (opt-in).** Nothing GPU-related runs unless you set `ATALLA_ENABLE_GPU=1` (or
> `ATALLA_ENGINE=gpu`) once before opening the notebook, and never when `ATALLA_CPU_ONLY=1`. With the opt-in,
> the first cell checks `nvidia-smi`, builds an isolated venv in the system temp folder, installs the CUDA 13
> RAPIDS 26.08 wheels from a **hash-pinned** resolution, runs the seven probes (cuPy, cuDF, RMM, cuDF-Polars,
> Dask-cuDF, cuML, cuGraph) and exposes the interpreter as `rapids_python`. The Atalla CPU checks run in this
> notebook's interpreter; GPU work runs in that separate interpreter. The reference script it is based on is
> `notebook_src/rapids_first_cell_reference.py`. Everything is lost when the session ends: download the
> evidence ZIPs from the last cell before closing it.
"""
NATIVE_NOTE = """\

> **GPU (opt-in, molab's own environment).** Nothing GPU-related runs unless you set `ATALLA_ENABLE_GPU=1` (or
> `ATALLA_ENGINE=gpu`) once before opening the notebook, and never when `ATALLA_CPU_ONLY=1`. With the opt-in, the
> dependency cell uses the interpreter this notebook already runs in and its own `pip`: no virtual environment, no
> `--target` folder, no launcher. It reuses every compatible preinstalled package, asks pip's resolver what the extra
> GPU packages need, **verifies that plan against everything that stays installed** (including pins that arrive through
> extras, such as torch's `cuda-toolkit==13.0.2`) and installs only the verified additions - or reports
> `DEPENDENCY_BLOCKED` and installs nothing. GPU work then runs in a fresh worker process of the SDK that imports the GPU
> libraries, so this kernel never loads them. cuDF, cuML, cuGraph, Dask-cuDF and cuDF-Polars cannot be added to molab's
> environment without breaking its declared pins; they are not used here. Everything is lost when the session ends:
> download the evidence ZIPs from the last cell before closing it.
"""
CPU_NOTE = """\

> **CPU only.** This notebook installs nothing and starts no GPU process. Everything is lost when the session
> ends: download the evidence ZIP from the last cell before closing it.
"""
EXIT_CLASS = '''class NotebookExit(RuntimeError):
    """marimo-safe replacement for SystemExit; an int first argument is the intended exit code."""
'''


# --- helpers ---------------------------------------------------------------------------------------
def first_cell_parts() -> tuple[str, str]:
    text = (SRC / "rapids_first_cell.py").read_text()
    marker = "RAPIDS_PACKAGES = ["
    if text.count(marker) != 1:
        raise SystemExit("rapids_first_cell.py: expected exactly one RAPIDS_PACKAGES list")
    head, tail = text.split(marker)
    return head.strip("\n") + "\n", marker + tail.rstrip("\n") + "\n"


class Scope(ast.NodeVisitor):
    """Collect names bound at module level of one cell (function, class and comprehension scopes excluded)."""

    def __init__(self):
        self.bound: set[str] = set()
        self.loaded: set[str] = set()

    def visit_FunctionDef(self, node):
        self.bound.add(node.name)
        self._deferred(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        self.bound.add(node.name)
        for expr in node.bases + [k.value for k in node.keywords] + node.decorator_list:
            self.visit(expr)
        self._deferred(node)

    def visit_Lambda(self, node):
        self._deferred(node)

    def visit_ListComp(self, node):
        self._deferred(node)

    visit_SetComp = visit_DictComp = visit_GeneratorExp = visit_ListComp

    def _deferred(self, node):
        inner = Scope()
        for child in ast.iter_child_nodes(node):
            inner.visit(child)
        local = {a.arg for a in ast.walk(node) if isinstance(a, ast.arg)} | inner.bound
        local |= {t.id for g in ast.walk(node) if isinstance(g, ast.comprehension)
                  for t in ast.walk(g.target) if isinstance(t, ast.Name)}
        self.loaded |= inner.loaded - local  # free names of nested scopes may come from the cell params or globals

    def visit_Name(self, node):
        (self.bound if isinstance(node.ctx, (ast.Store, ast.Del)) else self.loaded).add(node.id)

    def visit_Import(self, node):
        self.bound.update((a.asname or a.name.split(".")[0]) for a in node.names)

    def visit_ImportFrom(self, node):
        self.bound.update((a.asname or a.name) for a in node.names)

    def visit_ExceptHandler(self, node):
        if node.name:
            self.bound.add(node.name)
        self.generic_visit(node)


def scope_of(code: str) -> Scope:
    scope = Scope()
    for statement in ast.parse(code).body:
        scope.visit(statement)
    return scope


def public(names) -> set[str]:
    return {n for n in names if not n.startswith("_")}


def rewrite_cell_imports(code: str, provided: set[str]) -> str:
    """Drop imports of names the imports cell already defines (marimo forbids two cells defining a name)."""
    lines = code.splitlines(keepends=True)
    edits = []
    for node in ast.walk(ast.parse(code)):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        keep, changed = [], False
        for alias in node.names:
            bound = alias.asname or (alias.name if isinstance(node, ast.ImportFrom) else alias.name.split(".")[0])
            if bound not in provided:
                keep.append(alias)
                continue
            changed = True
            if isinstance(node, ast.Import) and "." in alias.name and not alias.asname:
                # `import importlib.util` still has to run so the submodule attribute exists.
                keep.append(ast.alias(name=alias.name, asname="_" + alias.name.replace(".", "_")))
        if not changed:
            continue
        indent = " " * node.col_offset
        if not keep:
            new = f"{indent}pass  # provided by the imports cell\n"
        else:
            rendered = ", ".join(a.name + (f" as {a.asname}" if a.asname else "") for a in keep)
            new = (f"{indent}import {rendered}\n" if isinstance(node, ast.Import)
                   else f"{indent}from {node.module} import {rendered}\n")
        edits.append((node.lineno, node.end_lineno, new))
    for start, end, new in sorted(edits, reverse=True):
        lines[start - 1:end] = [new]
    return "".join(lines)


def rewrite_system_exit(code: str) -> str:
    """raise SystemExit(...) -> raise NotebookExit(...): SystemExit is not safe inside a marimo cell."""
    lines = code.splitlines(keepends=True)
    for node in sorted((n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Raise)),
                       key=lambda n: -n.lineno):
        call = node.exc
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "SystemExit":
            line = lines[call.func.lineno - 1]
            start = call.func.col_offset
            lines[call.func.lineno - 1] = line[:start] + "NotebookExit" + line[start + len("SystemExit"):]
    return "".join(lines)


def indent(code: str) -> str:
    return textwrap.indent(code, "    ", lambda line: bool(line.strip()))


def cell(params, code: str, returns=()) -> str:
    body = indent(code.rstrip("\n") + "\n")
    if returns:
        body += "    return (" + ", ".join(sorted(returns)) + ("," if len(returns) == 1 else "") + ")\n"
    return f"@app.cell\ndef _({', '.join(params)}):\n{body}\n\n"


# --- release bootstrap ----------------------------------------------------------------------------
NO_RELEASE_BOOTSTRAP = {"20-molab-environment-inventory"}  # notebook 20 is standard library only and needs no SDK


def release_verifier_parts() -> tuple[str, str]:
    """(imports, code) of the SDK's own release verifier with every module-level name prefixed `rel_`/`Rel`/`REL_`.

    The copy in notebook_src/release_verifier.py is byte-compared with the SDK's atalla/compatibility/release.py by the tests. Only the
    command-line `main` and the `__main__` guard are dropped; nothing else is rewritten except the prefixes."""
    tree = ast.parse((SRC / "release_verifier.py").read_text())
    imports, body, names = [], [], {}
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant) and isinstance(node.value.value, str):
            continue  # module docstring
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.append(ast.unparse(node))
            continue
        if isinstance(node, ast.FunctionDef) and node.name == "main":
            continue
        if isinstance(node, ast.If) and ast.unparse(node.test).startswith("__name__"):
            continue
        body.append(node)
    for node in body:
        if isinstance(node, ast.FunctionDef):
            names[node.name] = "rel_" + node.name.lstrip("_")
        elif isinstance(node, ast.ClassDef):
            names[node.name] = "Rel" + node.name.lstrip("_")
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                if isinstance(target, ast.Name):
                    names[target.id] = "REL_" + target.id.lstrip("_")
    if len(set(names.values())) != len(names):
        raise SystemExit("release_verifier.py: renamed names collide")

    class Rename(ast.NodeTransformer):
        def visit_Name(self, node):
            node.id = names.get(node.id, node.id)
            return node

        def visit_FunctionDef(self, node):
            node.name = names.get(node.name, node.name)
            self.generic_visit(node)
            return node

        def visit_ClassDef(self, node):
            node.name = names.get(node.name, node.name)
            self.generic_visit(node)
            return node

    module = ast.Module(body=[Rename().visit(n) for n in body], type_ignores=[])
    plain = [i for i in dict.fromkeys(imports) if "packaging" not in i]
    needed = [i for i in dict.fromkeys(imports) if "packaging" in i]
    # `packaging` ships with molab, but a bare interpreter must still be able to report DEPENDENCY_BLOCKED instead of crashing on import
    guarded = "try:\n" + "\n".join("    " + i for i in needed) + "\n    REL_PACKAGING_OK = True\nexcept ImportError:\n    REL_PACKAGING_OK = False"
    return "\n".join(plain) + "\n" + guarded, ast.unparse(ast.fix_missing_locations(module))


def release_prelude() -> str:
    pin = json.loads((SRC / "release_descriptor.json").read_text())
    triple = "'" * 3
    if triple in json.dumps(pin):
        raise SystemExit("release_descriptor.json contains a triple quote")
    imports, code = release_verifier_parts()
    text = (SRC / "prelude_release.py").read_text()
    text = text.replace("@@RELEASE_IMPORTS@@", imports).replace("@@RELEASE_VERIFIER@@", code)
    text = text.replace("@@RELEASE_PIN@@", json.dumps(pin, indent=1, sort_keys=True))
    text = "\n".join(l for l in text.splitlines() if not l.startswith("# %%"))
    return text.strip("\n") + "\n"


GPU_VALIDATION = {"23-molab-native-cupy-gpu-validation", "24-molab-native-cuvs-gpu-validation"}  # share notebook_src/gpu_validation.py


def full_prelude(name: str) -> str:
    pins = json.loads((SRC / "pins.json").read_text())
    base = (SRC / "prelude.py").read_text().replace("@@SDK_PIN@@", pins["SDK_PIN"])
    if name in NO_RELEASE_BOOTSTRAP:
        return base
    full = base.rstrip("\n") + "\n\n\n" + release_prelude()
    if name in GPU_VALIDATION:
        full += "\n\n\n" + (SRC / "gpu_validation.py").read_text().rstrip("\n")
    return full


def split_body(name: str) -> tuple[str, str]:
    """Return (intro markdown, code) for one notebook: prelude composed into the body, markers removed."""
    prelude = full_prelude(name)
    body = (SRC / f"{name}.body.py").read_text()
    marker = "\n# @@PRELUDE@@\n"
    if body.count(marker) != 1:
        raise SystemExit(f"{name}.body.py needs exactly one '# @@PRELUDE@@' line")
    head, tail = body.split(marker)
    lines = head.splitlines()
    if not lines or lines[0] != "# %% [markdown]":
        raise SystemExit(f"{name}.body.py must start with a '# %% [markdown]' intro block")
    intro = []
    for line in lines[1:]:
        if line.startswith("# %%"):
            break
        intro.append(re.sub(r"^# ?", "", line))
    rest = [l for l in lines[1 + len(intro):]]
    code = "\n".join(rest) + "\n\n" + prelude + "\n" + tail
    code = "\n".join(l for l in code.splitlines() if not l.startswith("# %%")) + "\n"
    code = re.sub(r"\n{4,}", "\n\n\n", code).strip("\n") + "\n"
    return "\n".join(intro).strip() + "\n", code


def md_literal(text: str) -> str:
    return 'mo.md(\n        r"""\n' + textwrap.indent(text.rstrip("\n"), "        ") + '\n        """\n    )'


# --- rendering ---------------------------------------------------------------------------------------
GPU_NOTEBOOKS = {"09-data-profiling-and-quality", "10-deduplication-and-privacy", "11-embedding-similarity-and-cuvs",
                 "12-ai-training-dataset-preparation", "13-atalla-sdk-end-to-end", "16-rapids-preflight", "18-gpu-benchmark"}  # these carry the RAPIDS first cell
NATIVE_TIERS = {"10-deduplication-and-privacy": ("cupy",), "11-embedding-similarity-and-cuvs": ("cupy", "cuvs"),
                "12-ai-training-dataset-preparation": ("cupy",), "13-atalla-sdk-end-to-end": ("cupy",),
                "16-rapids-preflight": ("cupy", "cuvs"), "18-gpu-benchmark": ("cupy",)}  # molab-native dependency cell (no venv)
GPU_STAGE = {"09-data-profiling-and-quality": "gpu_stage_09.py", "10-deduplication-and-privacy": "gpu_stage_10.py",
             "11-embedding-similarity-and-cuvs": "gpu_stage_11.py", "12-ai-training-dataset-preparation": "gpu_stage_12.py",
             "16-rapids-preflight": "gpu_stage_16.py", "18-gpu-benchmark": "gpu_stage_18.py"}  # extra GPU cell after the Atalla cell


def imports_cell_code() -> str:
    """The import block of the founder's reference cell, verbatim (everything before RAPIDS_PACKAGES)."""
    text = (SRC / "rapids_first_cell_reference.py").read_text()
    marker = "RAPIDS_PACKAGES = ["
    if text.count(marker) != 1:
        raise SystemExit("rapids_first_cell_reference.py: expected exactly one RAPIDS_PACKAGES list")
    return text.split(marker)[0].strip("\n") + "\n"


# Depends ONLY on the setup cell, so it still runs when the SDK step stops the notebook: the evidence ZIP stays downloadable.
# The file is read when the button is clicked (marimo accepts a callable), so it is always the latest bytes on disk.
EARLY_DOWNLOAD = '''def _read_evidence_zip():
    path = OUT / f"{NOTEBOOK}-evidence.zip"
    if not path.is_file():
        raise FileNotFoundError("the evidence ZIP has not been written yet; run the cells above first")
    return path.read_bytes()


mo.vstack([
    mo.md("**Evidence ZIP** - stays available even when a later cell stops (for example `DEPENDENCY_BLOCKED`). It is read when you click, so it is the latest file."),
    mo.download(data=_read_evidence_zip, filename=f"{NOTEBOOK}-evidence.zip", mimetype="application/zip", label="Download evidence ZIP (latest, lost when the session ends)"),
])'''

SQL_PREVIEW = {"17-duckdb-marimo-sql": '''sql_preview = mo.sql(
    f"""
    SELECT grp, count(*) AS n, sum(amount) AS total
    FROM read_parquet('{SQL_PARQUET.as_posix()}')
    GROUP BY grp
    ORDER BY grp NULLS LAST
    """,
    output=False,
)'''}


def view_code(has_gpu_stage: bool, sql_preview: bool = False) -> str:
    gpu = ""
    if has_gpu_stage:
        gpu = """
_gpu_zip = OUT / "rapids-integration" / "rapids-integration-evidence.zip"
_parts = [mo.md(f"**RAPIDS first cell:** {rapids_state['status']} (profile {RAPIDS_PROFILE}); "
                f"**GPU stage:** {gpu_stage['status']}" + (f" - {gpu_stage['reason']}" if gpu_stage.get("reason") else ""))]
if _gpu_zip.is_file():
    _parts.append(mo.download(data=_gpu_zip.read_bytes(), filename=_gpu_zip.name, mimetype="application/zip",
                              label="Download GPU integration evidence ZIP"))
"""
    else:
        gpu = "\n_parts = []\n"
    code = f'''_zip = OUT / f"{{NOTEBOOK}}-evidence.zip"
_data = ev.data
_headline = (
    f"**{{NOTEBOOK}}: {{_data['status']}}** | checks {{_data['counts']['passed']}}/{{_data['counts']['checks']}}"
    f" | skipped {{_data['counts']['skipped']}} | GPU used: {{_data['gpu']}}"
)
_limits = "\\n".join(f"- {{_text}}" for _text in _data["limits"]) or "- none recorded"
_failed = ", ".join(ev.failed_checks()) or "none"{gpu}
mo.vstack([
@@SQLLINE@@    mo.callout(mo.md(_headline + f"\\n\\nScope: {{_data['scope']}}\\n\\nFailed checks: {{_failed}}\\n\\nLimits:\\n{{_limits}}"),
               kind="success" if _data["status"] != "FAILED" else "danger"),
    *_parts,
    mo.download(data=_zip.read_bytes(), filename=_zip.name, mimetype="application/zip",
                label="Download evidence ZIP (lost when the session ends)"),
])'''
    line = '    mo.md("**Interactive marimo SQL preview** (not part of the evidence)"),\n    sql_preview,\n' if sql_preview else ""
    return code.replace("@@SQLLINE@@", line)


def render(name: str) -> str:
    imports_code = imports_cell_code()
    intro, body = split_body(name)
    if '"""' in intro:
        raise SystemExit(f"{name}: intro contains a triple quote")
    gpu = name in GPU_NOTEBOOKS
    stage_file = GPU_STAGE.get(name)
    provided = public(scope_of(imports_code).bound)
    body = rewrite_system_exit(rewrite_cell_imports(body, provided))
    body = EXIT_CLASS + "\n\n" + body
    cells = {"imports": imports_code, "body": body}  # ordered below
    # The evidence object, output folder and every shared definition live in a SETUP cell of their own. The SDK bootstrap (which may stop the
    # notebook) is the first statement of the next cell, so the evidence/download cell, which depends only on setup, still runs and offers the
    # evidence ZIP when the SDK is missing, blocked or refused.
    marker = "\natalla = require_sdk("
    if ("\n" + body).count(marker) == 1:
        cut = ("\n" + body).index(marker)
        cells["setup"], cells["body"] = body[:max(cut - 1, 0)].rstrip("\n") + "\n", body[max(cut, 0):].lstrip("\n") if cut else body
    if name in NATIVE_TIERS:
        # The canonical dependency step needs the SDK, so it runs inside the body cell directly after the release-verified SDK step.
        canonical = (SRC / "native_deps_canonical.py").read_text().replace("@@DEPS_TIERS@@", repr(NATIVE_TIERS[name]))
        head, sep, tail = cells["body"].partition("\n")
        if not head.startswith("atalla = require_sdk("):
            raise SystemExit(f"{name}: the body must start with the SDK step")
        cells["body"] = head + "\n\n" + canonical.rstrip("\n") + "\n\n" + tail
    elif gpu:
        cells["bootstrap"] = (SRC / "rapids_bootstrap.py").read_text()
    if stage_file:
        stage = (SRC / stage_file).read_text()
        if "@@GPU_CHILD@@" in stage:
            child = (SRC / "gpu_stage_09_child.py").read_text()
            if "'''" in child:
                raise SystemExit("gpu child contains a triple quote")
            stage = stage.replace('"@@GPU_CHILD@@"', "r'''" + child + "'''")
        stage = (SRC / "gpu_stage_common.py").read_text() + "\n\n" + stage
        cells["stage"] = stage
    if name in SQL_PREVIEW:
        cells["sql"] = SQL_PREVIEW[name]
    if "setup" in cells:
        cells["early"] = EARLY_DOWNLOAD
    cells["view"] = view_code(bool(stage_file), name in SQL_PREVIEW)
    cells["gate"] = ('if ev.data["status"] == "FAILED":\n'
                     '    raise RuntimeError("notebook status FAILED; see the evidence cell above: " + ", ".join(ev.failed_checks()))')
    order = [k for k in ("imports", "bootstrap", "setup", "early", "body", "stage", "sql", "view", "gate") if k in cells]
    scopes = {k: scope_of(cells[k]) for k in order}
    defined = {k: public(scopes[k].bound) for k in order}
    defined["title"] = {"mo"}
    seen: dict[str, str] = {}
    for key in ["title"] + order:
        for n in defined[key]:
            if n in seen:
                raise SystemExit(f"{name}: {n!r} is defined by both the {seen[n]} and {key} cells")
            seen[n] = key
    out = ['import marimo\n\n__generated_with = "%s"\napp = marimo.App(width="medium", auto_download=["html"])\n\n\n' % MARIMO_VERSION]
    out.append("@app.cell(hide_code=True)\ndef _():\n    import marimo as mo\n\n    " + md_literal(intro + (NATIVE_NOTE if name in NATIVE_TIERS else RAPIDS_NOTE if gpu else CPU_NOTE))
               + "\n    return (mo,)\n\n\n")
    for key in order:
        scope = scopes[key]
        params = sorted(n for n in scope.loaded if n in seen and seen[n] != key)
        later = set()
        for other in order:
            if other != key:
                later |= {n for n in scopes[other].loaded if n in defined[key]}
        unresolved = {n for n in scope.loaded if n not in scope.bound and n not in seen
                      and not hasattr(builtins, n) and n != "__file__"}
        if unresolved:
            raise SystemExit(f"{name}: undefined names in the {key} cell: {sorted(unresolved)}")
        out.append(cell(params, cells[key], returns=later))
    if name not in PASTE_NAMES:  # 09-19 keep the guard (existing headless tooling); the new 20-22 apps are import-only, with no guard or app.run
        out.append('if __name__ == "__main__":\n    app.run()\n')
    else:
        out[-1] = out[-1].rstrip("\n") + "\n"
    return "".join(out)


def render_paste(name: str) -> str:
    """Ordinary sequential `# %%` script: the body with the shared prelude substituted in place and every cell marker kept.
    No marimo, no main function, guard or app.run."""
    prelude = full_prelude(name).strip("\n")
    body = (SRC / f"{name}.body.py").read_text()
    marker = "\n# @@PRELUDE@@\n"
    if body.count(marker) != 1:
        raise SystemExit(f"{name}.body.py needs exactly one '# @@PRELUDE@@' line")
    head = ("# Paste each '# %%' block into its own molab cell, in order (or run this file top to bottom). Generated from\n"
            f"# notebook_src/{name}.body.py; the native marimo app of the same notebook is in the repository root.\n"
            "# No environment is created and nothing is installed unless you opt in (ATALLA_ALLOW_INSTALL=1).\n\n")
    return head + body.replace(marker, "\n" + prelude + "\n").rstrip("\n") + "\n"


def main(argv: list[str]) -> int:
    stale = []
    for name in [a for a in argv if not a.startswith("--")] or NAMES:
        text = render(name)
        target = ROOT / f"{name}.py"
        pairs = [(target, text)]
        if name in PASTE_NAMES:
            PASTE_DIR.mkdir(exist_ok=True)
            pairs.append((PASTE_DIR / f"{name}.py", render_paste(name)))
        for path, content in pairs:
            if "--check" in argv:
                if not path.exists() or path.read_text() != content:
                    stale.append(str(path.relative_to(ROOT)))
            else:
                path.write_text(content)
    if stale:
        print("stale notebooks (run scripts/build_marimo_notebooks.py):", *stale, sep="\n  ")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
