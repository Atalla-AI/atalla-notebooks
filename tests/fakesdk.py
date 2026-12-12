"""Builds small, synthetic ``atalla-ai`` distributions (files + dist-info + RECORD) for provenance tests.

Nothing here is the real SDK. Used only to prove how the notebook bootstrap treats different layouts.
"""

import base64
import hashlib
import json
from pathlib import Path

ORIGIN = "git+https://github.com/Atalla-AI/atalla"


def _record_line(root: Path, relative: str) -> str:
    data = (root / relative).read_bytes()
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    return f"{relative},sha256={digest},{len(data)}"


def make_dist(root: Path, *, version="0.1.0a1", commit=None, url=ORIGIN, editable=False, tamper=None,
              api="ok", module_version=None, sentinel=None, name="atalla-ai") -> Path:
    """api: ok | no-quality | bad-signature.  tamper: text appended to atalla/__init__.py after RECORD."""
    root.mkdir(parents=True, exist_ok=True)
    package = root / "atalla"
    (package / "quality").mkdir(parents=True, exist_ok=True)
    body = f"__version__ = {(module_version or version)!r}\n"
    if sentinel:  # proves whether the module body ran
        body += f"open({str(sentinel)!r}, 'w').write('executed')\n"
    (package / "__init__.py").write_text(body)
    if api != "no-quality":
        (package / "quality" / "__init__.py").write_text("")
        signature = "path, label_column=None, text_column=None" if api == "ok" else "path, other=None"
        (package / "quality" / "assess.py").write_text(f"def assess({signature}):\n    return {{}}\n")
    files = [str(p.relative_to(root)) for p in sorted(package.rglob("*.py"))]
    info = root / f"{name.replace('-', '_')}-{version}.dist-info"
    info.mkdir(exist_ok=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    direct = None
    if editable:
        direct = {"url": "file:///somewhere", "dir_info": {"editable": True}}
    elif commit:
        direct = {"url": url, "vcs_info": {"vcs": "git", "commit_id": commit}}
    if direct is not None:
        (info / "direct_url.json").write_text(json.dumps(direct))
    lines = [_record_line(root, f) for f in files]
    lines += [f"{info.name}/METADATA,,", f"{info.name}/RECORD,,"]
    if direct is not None:
        lines.append(f"{info.name}/direct_url.json,,")
    (info / "RECORD").write_text("\n".join(lines) + "\n")
    if tamper:
        with open(package / "__init__.py", "a") as handle:
            handle.write(tamper)
    return root
