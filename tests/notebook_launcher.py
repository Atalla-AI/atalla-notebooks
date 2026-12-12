"""Run a notebook under ``python -S`` with exactly the given import paths (argv[1], ':'-separated)."""

import runpy
import sys

paths, script = sys.argv[1].split(":"), sys.argv[2]
sys.path[:0] = [p for p in paths if p]
sys.argv = [script]
runpy.run_path(script, run_name="plain_notebook")
