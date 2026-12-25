import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("SILENTINPUT_REPO", str(HERE.parent)))
DATA = Path(os.environ.get("SILENTINPUT_DATA", str(REPO.parent / "silentinput-data")))
if not (REPO / "ml-engine").is_dir():
    raise SystemExit(f"SilentInput repo not found at {REPO}. Set SILENTINPUT_REPO.")
for _p in (str(REPO / "ml-engine"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
