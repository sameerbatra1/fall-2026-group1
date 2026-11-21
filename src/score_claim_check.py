"""Compare the systems of a finished claim-by-claim labelling run (D-211); nothing is labelled.

    python3 src/score_claim_check.py --config src/configs/analysis/claim_check_t6_xsum.yaml \
        --set run.owner=sameer

Run from the project venv; CPU only. All logic lives in factagent_bench.benchmarks.claim_check;
this file only supplies the repository location.
"""

import sys
from pathlib import Path

from factagent_bench.benchmarks.claim_check import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], repo_root=Path(__file__).resolve().parent.parent))
