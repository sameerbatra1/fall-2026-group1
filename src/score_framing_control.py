"""Re-score T0 and T6 summaries with the T6 edit's frame swapped (D-206); nothing is generated.

    python3 src/score_framing_control.py --config src/configs/analysis/framing_t6_xsum.yaml \
        --set run.owner=sameer

Run from the project venv on a CUDA machine. All logic lives in
factagent_bench.benchmarks.framing_control; this file only supplies the repository location.
"""

import sys
from pathlib import Path

from factagent_bench.benchmarks.framing_control import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], repo_root=Path(__file__).resolve().parent.parent))
