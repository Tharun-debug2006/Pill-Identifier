"""Dataset inspection wrapper around dataset_indexer --inspect-only."""
import runpy
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for p in (ROOT, SRC, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
# Ensure --inspect-only is present unless user passed it.
if "--inspect-only" not in sys.argv:
    sys.argv.append("--inspect-only")
runpy.run_path(str(SRC / "dataset_indexer.py"), run_name="__main__")
