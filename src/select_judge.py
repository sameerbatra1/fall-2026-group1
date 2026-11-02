"""Choose T3's judge: every backbone answers the judge question on AggreFact-XSum (D-174).

    python3 src/select_judge.py --backbone qwen2.5-7b-instruct \
        --backbone mistral-7b-instruct-v0.3 --backbone llama-3.1-8b-instruct --set run.owner=sameer

Run from the project venv on a CUDA machine. All logic lives in
factagent_bench.benchmarks.judge_selection; this file only supplies the repository location.
"""

import sys
from pathlib import Path

from factagent_bench.benchmarks.judge_selection import main

if __name__ == "__main__":
    src = Path(__file__).resolve().parent
    sys.exit(main(sys.argv[1:], repo_root=src.parent, configs_dir=src / "configs"))
