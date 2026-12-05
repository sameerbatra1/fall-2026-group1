"""Test H1 to H5a on finished runs and mark the table cells (D-234, D-244); nothing is generated.

    python3 src/run_hypothesis_tests.py --config src/configs/analysis/hypotheses.yaml \
        --set run.owner=sameer

CPU only; it reads the cost analyses' configs and ``results/``. All logic lives in
factagent_bench.analysis.hypotheses; this file only supplies the repository location.
"""

import sys
from pathlib import Path

from factagent_bench.analysis.hypotheses import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], repo_root=Path(__file__).resolve().parents[1]))
