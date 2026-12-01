# Cookbooks

Step-by-step recipes for reproducing the main results. Each runs the repository's own
entrypoints; no logic lives here.

1. **Install** the environment: see "Install and run" in the top-level `README.md`.
2. **One baseline cell:** T0 on XSum, one backbone, one seed:
   `python3 src/run_benchmark.py --topology t0_single_agent --backbone qwen2.5-7b-instruct --task tier1_xsum --set run.owner=<name> --set run.seed=0`
3. **An orchestrated topology:** the same call with `--topology t1_self_refine` (or
   `t2_critique_revise`, `t3_debate_homo`, `t4_pev`).
4. **Train T5:** `python3 src/run_training.py --config src/configs/rl/grpo_xsum.yaml --backbone qwen2.5-7b-instruct --set run.owner=<name> --set run.seed=0`
5. **Compare against T0 with intervals and cost:** `python3 src/run_analysis.py --config src/configs/analysis/cost_xsum.yaml --set run.owner=<name>`
   (edit the config's run list to point at your runs).
6. **Pooled hypothesis tests:** `python3 src/run_hypothesis_tests.py --config src/configs/analysis/hypotheses.yaml --set run.owner=<name>`

Run IDs behind every number in the paper are in `src/run_matrix.csv` and the paper's appendix.
