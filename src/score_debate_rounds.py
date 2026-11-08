"""Score every round of finished T3 debates with the given metrics; nothing is generated.

    python3 src/score_debate_rounds.py --run results/<t3 run> --run results/<t3 run> \
        --metric minicheck --metric alignscore

Run from the project venv on a CUDA machine. All logic lives in
factagent_bench.benchmarks.debate_rounds; this file only supplies the repository location.
"""

import sys
from pathlib import Path

from factagent_bench.benchmarks.debate_rounds import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], repo_root=Path(__file__).resolve().parent.parent))
