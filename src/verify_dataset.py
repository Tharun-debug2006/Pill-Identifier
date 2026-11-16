"""Root entrypoint wrapper for scripts/verify_dataset.py."""
import runpy
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
runpy.run_path(str(_ROOT / "scripts" / "verify_dataset.py"), run_name="__main__")
