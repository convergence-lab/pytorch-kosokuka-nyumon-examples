"""Launch this chapter’s benchmark with its default scenario."""

import runpy
import sys
from pathlib import Path


if __name__ == "__main__":
    sys.argv.insert(1, "transformer")
    runpy.run_path(str(Path(__file__).resolve().parents[2] / "benchmarks/run.py"),
                   run_name="__main__")
