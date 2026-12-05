"""Type the ground-truth set's unsupported claims with FRANK categories (D-245).

    python3 src/run_error_types.py --config src/configs/analysis/error_types_xsum_pilot.yaml \
        --set run.owner=sameer

The pilot and full stages bill Amazon Bedrock; the agreement stage calls no model. All logic
lives in factagent_bench.analysis.error_types; this file only supplies the repository location.
"""

import sys
from pathlib import Path

from factagent_bench.analysis.error_types import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], repo_root=Path(__file__).resolve().parents[1]))
