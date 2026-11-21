"""Choose heterogeneous T4's backbone for each role (D-224): the Verifier, then the pair.

    python3 src/select_t4_roles.py verifier --backbone qwen2.5-7b-instruct \
        --backbone mistral-7b-instruct-v0.3 --backbone llama-3.1-8b-instruct --set run.owner=sameer
    python3 src/select_t4_roles.py pair --planner <a> --executor <b> --verifier <c> \
        --set run.owner=sameer --set run.seed=0
    python3 src/select_t4_roles.py rank --run results/<pair run> ... --set run.owner=sameer

Run from the project venv on a CUDA machine. All logic lives in
factagent_bench.benchmarks.t4_role_selection; this file only supplies the repository location.
"""

import sys
from pathlib import Path

from factagent_bench.benchmarks.t4_role_selection import main

if __name__ == "__main__":
    src = Path(__file__).resolve().parent
    sys.exit(main(sys.argv[1:], repo_root=src.parent, configs_dir=src / "configs"))
