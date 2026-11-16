"""Rebuild gallery/database wrapper: backs up existing artifacts first."""
import runpy
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for p in (ROOT, SRC, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
# dataset_indexer already backs up by default; --no-backup can override if desired.
runpy.run_path(str(SRC / "dataset_indexer.py"), run_name="__main__")
