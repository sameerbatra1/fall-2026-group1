"""Re-score outputs with their "Here is a ... summary:" line removed (D-248); nothing is generated.

    python3 src/score_preamble_control.py --config src/configs/analysis/preamble_llama_cnndm.yaml \
        --set run.owner=sameer

Run from the project venv on a CUDA machine. All logic lives in
factagent_bench.benchmarks.preamble_control; this file only supplies the repository location.
"""

import sys
from pathlib import Path

from factagent_bench.benchmarks.preamble_control import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], repo_root=Path(__file__).resolve().parent.parent))
