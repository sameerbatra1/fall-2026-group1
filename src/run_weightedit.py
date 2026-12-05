"""The T6 weight-editing entrypoint: one run of the editor, written to results/<run_id>/.

    python3 src/run_weightedit.py --config src/configs/weightedit/xsum_llama1b.yaml \
        --backbone llama-3.2-1b-instruct --set run.owner=sameer --set run.seed=0

Run from the project venv on a GPU instance. All logic lives in factagent_bench.weightedit.harness;
this file only supplies the repository location.
"""

import sys
from pathlib import Path

from factagent_bench.weightedit.harness import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], repo_root=Path(__file__).resolve().parents[1]))
