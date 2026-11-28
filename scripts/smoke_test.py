"""Run recovered CPU fixtures for the public core on Windows or Linux."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / "src/formal"

if __name__ == "__main__":
    environment = dict(os.environ, PYTHONPATH=str(FORMAL))
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[variable] = "1"
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
               str(FORMAL / "tests/test_scientific_contract.py"),
               "-k", "not real_pipeline and not vectorized_author_gradient"]
    raise SystemExit(subprocess.run(command, cwd=ROOT, env=environment).returncode)
