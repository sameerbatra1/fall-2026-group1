"""Compare finished runs with each article's first sentence, Lead-1 (D-208); nothing is generated.

    python3 src/score_lead_control.py --config src/configs/analysis/lead1_t6_xsum.yaml \
        --set run.owner=sameer

Run from the project venv; a CUDA machine when a comparison names ``lead1``, since the metrics then
score the Lead-1 summaries. All logic lives in factagent_bench.benchmarks.lead_control; this file
only supplies the repository location.
"""

import sys
from pathlib import Path

from factagent_bench.benchmarks.lead_control import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], repo_root=Path(__file__).resolve().parent.parent))
