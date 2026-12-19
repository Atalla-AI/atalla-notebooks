"""Turn notebook_src/persistent_workspace_cells.py (plain ``# %%`` cells) into the native marimo notebook 27.

    python3.13 scripts/build_persistent_notebook.py          # write
    python3.13 scripts/build_persistent_notebook.py --check  # fail when the committed notebook is stale
"""

import ast
import re
import sys
from pathlib import Path

from marimo._ast import codegen
from marimo._ast.cell import CellConfig

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebook_src" / "persistent_workspace_cells.py"
TARGET = ROOT / "27-persistent-gpu-data-engineering-assistant.py"


def cells() -> list[str]:
    parts = re.split(r"(?m)^(?=# %% )", SOURCE.read_text())
    found = [part.rstrip() for part in parts if part.startswith("# %% ")]
    for part in found:
        ast.parse(part)
    return found


def render() -> str:
    codes = cells()
    text = codegen.generate_filecontents(codes, ["_"] * len(codes), [CellConfig() for _ in codes])
    return re.sub(r'__generated_with = "[^"]*"', '__generated_with = "0.26.1"', text)


if __name__ == "__main__":
    text = render()
    if "--check" in sys.argv:
        sys.exit(0 if TARGET.read_text() == text else "27 is stale: run scripts/build_persistent_notebook.py")
    TARGET.write_text(text)
    print(TARGET.name, len(cells()), "cells")
