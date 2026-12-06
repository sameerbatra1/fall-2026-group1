# Cookbooks

Hands-on material for exploring the data and reproducing the results. Everything here uses the
repository's own package and entrypoints; no project logic lives in this folder.

| What | Needs | Start here |
| --- | --- | --- |
| **Reproduce a paper table** from the saved runs | CPU only, about a minute | [`reproduce_a_table.ipynb`](reproduce_a_table.ipynb) |
| **Exploratory data analysis** of XSum and CNN/DailyMail | CPU, downloads the datasets | [`eda/`](eda/Readme.md) |
| **Rerun the experiments** step by step | GPU (24 GB) | The recipes below |

First follow *Setup* in the top-level [`README.md`](../README.md): create the venv, install the
requirements and `pip install -e .`. Open the notebook with that environment's Python.

## The notebook

`reproduce_a_table.ipynb` rebuilds the paper's XSum MiniCheck table: each topology's gain over the
single agent (T0) with a 95% paired bootstrap interval. It reads the 60 benchmark runs behind the
table from `results/`, computes the gains with the package's own bootstrap, checks them against
the numbers the analysis run recorded (they match exactly), and plots them. The saved copy
already shows its output.

## Recipes: rerunning the experiments

Each command writes one `results/<run_id>/` folder. Replace `<you>` with your name.

1. **One baseline cell:** T0 on XSum, one backbone, one seed:
   `python src/run_benchmark.py --topology t0_single_agent --backbone qwen2.5-7b-instruct --task tier1_xsum --set run.owner=<you> --set run.seed=0`
2. **An orchestrated topology:** the same command with `--topology t1_self_refine` (or
   `t2_critique_revise`, `t3_debate_homo`, `t4_pev`).
3. **Train T5:** `python src/run_training.py --config src/configs/rl/grpo_xsum.yaml --backbone qwen2.5-7b-instruct --set run.owner=<you> --set run.seed=0`.
   To skip training, download the paper's adapters from
   [Hugging Face](https://huggingface.co/factagent-bench/t5-adapters) (see the top-level README).
4. **Compare against T0, with intervals and cost:**
   `python src/run_analysis.py --config src/configs/analysis/cost_xsum.yaml --set run.owner=<you>`
   (edit the config's `runs` list to point at your own runs).
5. **Pooled hypothesis tests:**
   `python src/run_hypothesis_tests.py --config src/configs/analysis/hypotheses.yaml --set run.owner=<you>`

The run IDs behind every number in the paper are in `src/run_matrix.csv` and in the paper's
Appendix A.
