import os
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
REPO = SRC.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# the full Tier A recompute runs only on request; every test that would start it skips with this reason
RUN_TIER_A = os.environ.get("TIER_A") == "1"
TIER_A_REASON = "full Tier A recompute (about 70 minutes of CPU); set TIER_A=1 to run it"


def run_script(rel_path: str, *args: str) -> str:
    """Run a repository script with the current interpreter from the repository root and return its stdout."""
    env = dict(os.environ, MPLBACKEND="Agg", SOURCE_DATE_EPOCH="0")
    done = subprocess.run(
        [sys.executable, rel_path, *args], cwd=REPO, env=env, check=False, capture_output=True, text=True
    )
    assert done.returncode == 0, f"{rel_path} exited {done.returncode}\n{done.stderr}"
    return done.stdout
