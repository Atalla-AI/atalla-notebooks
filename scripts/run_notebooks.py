"""Run the Atalla cells of the marimo notebooks 09-15 in order, each in a fresh interpreter.

    python3.13 scripts/run_notebooks.py [--output-dir DIR] [--only 09 10 ...] [--keep-going]

* Each notebook goes through tests/notebook_launcher.py, which runs every cell except the RAPIDS install cell
  and the marimo UI cells. Nothing is installed and no GPU is touched; marimo itself is not needed.
* All notebooks share one ATALLA_OUTPUT_DIR (default ./atalla-output) so 14 can read 13's hand-off and
  15 can read 09-14's evidence.
* Exit status: 0 only if every selected notebook exited 0. 2 means DEPENDENCY_BLOCKED, 1 means FAILED.
* GPU/molab behaviour is opt-in through the notebooks' own environment variables (ATALLA_ENGINE=gpu,
  ATALLA_ENABLE_GPU=1, ATALLA_ALLOW_INSTALL=1, ...). This script never sets them.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default=os.environ.get("ATALLA_OUTPUT_DIR", "atalla-output"))
    parser.add_argument("--only", nargs="*", help="two-digit prefixes, e.g. 09 10")
    parser.add_argument("--keep-going", action="store_true", help="continue after a failure")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 13):
        print(f"Python 3.13 is required; this is {sys.version.split()[0]}", file=sys.stderr)
        return 2
    notebooks = sorted(ROOT.glob("1[0-9]-*.py")) + sorted(ROOT.glob("09-*.py"))
    notebooks = sorted(set(notebooks))
    if args.only:
        notebooks = [n for n in notebooks if n.name[:2] in args.only]
    env = {**os.environ, "ATALLA_OUTPUT_DIR": str(Path(args.output_dir).resolve())}
    summary, worst = [], 0
    for path in notebooks:
        started = time.monotonic()
        done = subprocess.run([sys.executable, str(ROOT / "tests" / "notebook_launcher.py"), os.pathsep.join(sys.path[1:]), str(path)],
                              env=env, cwd=ROOT, check=False)
        summary.append({"notebook": path.stem, "exit_code": done.returncode,
                        "seconds": round(time.monotonic() - started, 1)})
        worst = max(worst, done.returncode)
        if done.returncode and not args.keep_going:
            break
    print("\nnotebook".ljust(46), "exit", "seconds")
    for item in summary:
        print(item["notebook"].ljust(45), str(item["exit_code"]).ljust(5), item["seconds"])
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return worst


if __name__ == "__main__":
    sys.exit(main())
