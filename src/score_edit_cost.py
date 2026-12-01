"""Price each T6 edit and each T5 fine-tune, with the credential wait left out (D-205).

    python3 src/score_edit_cost.py --config src/configs/analysis/edit_cost_t6_xsum.yaml \
        --set run.owner=sameer

CPU only; it reads ``summary.json`` from the runs the config names and generates nothing. All
logic lives in factagent_bench.benchmarks.edit_cost; this file only supplies the repository
location.
"""

import sys
from pathlib import Path

from factagent_bench.benchmarks.edit_cost import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], repo_root=Path(__file__).resolve().parent.parent))
