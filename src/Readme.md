# Source code

Install the package once with `pip install -e .` from the repository root (see the main
`README.md`). Every script below is a thin entrypoint: the logic lives in the package and every
setting in `configs/`. Each script's docstring has its full usage, and any config key can be
overridden with `--set key=value`.

| Folder or file | Contents |
| --- | --- |
| `component/factagent_bench/` | The package: serving, datasets, agents, topologies, metrics, rewards, RL training, weight editing and analysis |
| `configs/` | Every setting, by area: `data/`, `topology/`, `metrics/`, `rl/`, `weightedit/`, `analysis/`, plus `base.yaml` |
| `docs/` | `decisions.md` (every design decision, D-001 onward), `code_dictionary.md` (what each module does), the proposal, the run-flow diagram, human labels |
| `shellscripts/` | Seed sweeps and the evaluation-sample freezer |
| `tests/` | Unit tests, CPU only, no network: `python -m pytest src/tests -q` |
| `model_registry.csv` | Every backbone with its pinned Hugging Face revision and sampling defaults |
| `run_matrix.csv` | Every run: purpose, config, status and `run_id` |

## Entrypoints

**Generate and train (GPU)**

| Script | Does |
| --- | --- |
| `check_backbone.py` | Checks that one backbone serves on this machine |
| `run_benchmark.py` | Runs benchmark cells (topology × backbone × dataset × seed), one `results/<run_id>/` each |
| `run_training.py` | Trains T5: one GRPO run |
| `run_weightedit.py` | Runs the T6 weight editor once |
| `build_weight_parts.py` | Builds checkpoints from parts of a finished T6 edit |
| `select_judge.py` | Chooses T3's judge backbone on AggreFact-XSum |
| `select_t4_roles.py` | Chooses heterogeneous T4's backbone for each role |
| `validate_metrics.py` | Reproduces each metric's published validation number |

**Analyse finished runs (no generation)**

| Script | Does |
| --- | --- |
| `run_analysis.py` | Paired gains over T0 with bootstrap intervals, cost, latency and break-even |
| `run_hypothesis_tests.py` | Tests H1–H5a and marks significant table cells |
| `run_error_types.py` | Types unsupported claims with the FRANK categories |
| `score_debate_rounds.py` | Scores every round of finished T3 debates |
| `score_edit_cost.py` | Prices each T6 edit and each T5 fine-tune |
| `score_claim_check.py` | Compares systems in a claim-by-claim labelling run |
| `score_framing_control.py`, `score_lead_control.py`, `score_preamble_control.py` | The T6 framing and Lead-1 controls, and the Llama preamble re-scoring |
