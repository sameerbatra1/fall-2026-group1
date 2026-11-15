"""Build checkpoints from parts of a finished T6 edit (D-209); nothing is generated or scored.

    python3 src/build_weight_parts.py --config src/configs/weightedit/parts_p10_xsum.yaml \
        --set run.owner=sameer

Run from the project venv; CPU only. All logic lives in factagent_bench.weightedit.parts; this file
only supplies the repository location.
"""

import sys
from pathlib import Path

from factagent_bench.weightedit.parts import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], repo_root=Path(__file__).resolve().parents[1]))
