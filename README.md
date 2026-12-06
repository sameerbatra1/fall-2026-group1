# FactAgent-Bench: Orchestrate or Train?

**Factual consistency of small open-weight language models under multi-agent topologies and
reinforcement learning.** We ask whether self-correction and multi-agent debate, reported to reduce
hallucination on GPT-3.5/GPT-4-class models, still help 7–8B open-weight models, and whether
training one model once for factual consistency is a better route.

![FactAgent-Bench showcase](demo/fig/demo.gif)

**Team:** Sameer Batra, Kartik Pruthi, Siddhanth Saxena, Data Science Program, The George
Washington University. **Advisor:** Professor Amir Jafari.

## Findings

- **Training once is the most consistent choice.** The GRPO-trained single agent (T5) gains over
  the untrained agent in 21 of its 24 dataset–backbone cells, at the untrained agent's cost per
  request.
- **But not the strongest everywhere.** In 11 of 18 cells, mostly on Llama and RAGTruth, a prompted
  topology's point estimate is higher.
- **Orchestration depends on the backbone and is expensive.** No orchestrated topology gains in more
  than 8 of 18 cells, at 1.4 to 88 times the tokens, and extra tokens do not buy extra gain.
- **Debate, as we ran it, never helps.**
- **Small models gain most from training.** Training helps a 1.5B model five times more than the 7B.

## What was compared

| | |
| --- | --- |
| **Topologies** | T0 single agent · T1 Self-Refine · T2 Critique-Revise with an entailment tool · T3 multi-agent debate · T4 planner–executor–verifier · T5 single agent fine-tuned with GRPO on an entailment reward · T6 exploratory weight editing (Llama-3.2-1B) |
| **Backbones** | Qwen2.5-7B-Instruct, Mistral-7B-Instruct-v0.3, Llama-3.1-8B-Instruct; Qwen2.5-1.5B and Llama-3.2-1B for the small-model study |
| **Datasets** | XSum, CNN/DailyMail, SAMSum (summarization); ASQA (grounded QA); RAGTruth QA and Summary (held out, never trained on). Frozen 500-item test samples (150 on RAGTruth), three seeds |
| **Judge** | MiniCheck, held out from every topology and from T5's reward; paired bootstrap CIs (10,000 resamples), Holm and Benjamini–Hochberg corrections |

## Paper

- Capstone report: [`research_paper/Latex/FactAgent_Bench_Paper.pdf`](research_paper/Latex/FactAgent_Bench_Paper.pdf)
- Journal version, under review at *Computational Linguistics*:
  [`research_paper/Latex_CL/main.pdf`](research_paper/Latex_CL/main.pdf)

## Setup

Tested on Linux x86_64, Python 3.14, one NVIDIA A10G (24 GB). Generation and training need a GPU;
every analysis runs on the CPU.

```bash
git clone https://github.com/sameerbatra1/fall-2026-group1.git
cd fall-2026-group1
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # exact pins
pip install -e .                  # the factagent_bench package (src/component/)
python -m pytest src/tests -q     # CPU only, no network
```

**Credentials.** Never commit them. Set them in your shell or in a local `.env` file (already in
`.gitignore`):

- `HF_TOKEN`: a Hugging Face token with access to the gated Llama models.
- The standard AWS variables (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`), only
  for the Claude labelling steps on Amazon Bedrock.

Models and datasets download from Hugging Face at the pinned revisions in
`src/model_registry.csv` and `src/configs/data/`. Scorer checkpoints are cached under
`~/.cache/factagent_bench/`. All settings live in `src/configs/`; any key can be overridden on
the command line with `--set key=value`.

## Reproducing the results

Every number in the paper comes from one run folder, `results/<run_id>/`, holding the resolved
config, a manifest (git SHA, seeds, package versions), per-item `metrics.csv`, and `summary.json`.
Appendix A of the paper lists the run IDs behind every table, and `src/run_matrix.csv` lists every
run with its purpose and status. Each entrypoint's docstring has its full usage.

**1. Rebuild the tables from the saved runs (CPU, no model calls).**

| Paper result | Command |
| --- | --- |
| Per-dataset gains over T0, cost, latency, break-even | `python src/run_analysis.py --config src/configs/analysis/cost_<dataset>.yaml --set run.owner=<you>` |
| Hypothesis tests H1–H5a, significance marks in every table | `python src/run_hypothesis_tests.py --config src/configs/analysis/hypotheses.yaml --set run.owner=<you>` |
| ASQA diagnostics | `python src/run_analysis.py --config src/configs/analysis/asqa_diagnostics.yaml --set run.owner=<you>` |
| RAGTruth (T5 adapters on held-out data) | `python src/run_analysis.py --config src/configs/analysis/tier3_<qa\|summary>_t5_<xsum\|asqa>.yaml --set run.owner=<you>` |
| Small models (Qwen2.5-1.5B, Llama-3.2-1B) | `python src/run_analysis.py --config src/configs/analysis/small_xsum_<model>_train<0\|1\|2>.yaml --set run.owner=<you>` |
| T6 controls and edit cost | `score_edit_cost.py`, `score_framing_control.py`, `score_lead_control.py`, `score_claim_check.py` with the matching `src/configs/analysis/*_t6_xsum.yaml` |

**2. Rerun the experiments (GPU).**

| Step | Command |
| --- | --- |
| Check a backbone serves on your machine | `python src/check_backbone.py --backbone qwen2.5-7b-instruct` |
| One benchmark cell (topology × backbone × dataset × seed) | `python src/run_benchmark.py --topology t0_single_agent --backbone qwen2.5-7b-instruct --task tier1_xsum --set run.owner=<you> --set run.seed=0` |
| Train T5 (GRPO) | `python src/run_training.py --config src/configs/rl/grpo_xsum.yaml --backbone qwen2.5-7b-instruct --set run.owner=<you> --set run.seed=0` (ASQA: `grpo_asqa.yaml`) |
| T6 weight edit | `python src/run_weightedit.py --config src/configs/weightedit/xsum_llama1b.yaml --backbone llama-3.2-1b-instruct --set run.owner=<you> --set run.seed=0` |
| Reproduce each metric's published validation number | `python src/validate_metrics.py` |

Seed sweeps are in `src/shellscripts/`.

**Trained T5 adapters.** The 12 LoRA adapters used in the paper (XSum and ASQA for each 7–8B backbone, three training seeds for each small model) are on Hugging Face at
[`factagent-bench/t5-adapters`](https://huggingface.co/factagent-bench/t5-adapters),
so T5 can be evaluated without retraining:

```bash
hf download factagent-bench/t5-adapters --local-dir ~/factagent-bench/t5-adapters
```

Then set each backbone's entry under `serving.lora_adapters` in
`src/configs/topology/t5_rl_agent.yaml` to its downloaded folder, for example
`qwen2.5-7b-instruct=~/factagent-bench/t5-adapters/xsum/qwen2.5-7b-instruct`.

**T6 edited models.** The five weight edits of Llama-3.2-1B in the paper are on Hugging Face at
[`factagent-bench/t6-weight-edits`](https://huggingface.co/factagent-bench/t6-weight-edits), so T6
can be evaluated without rerunning the editor:

```bash
hf download factagent-bench/t6-weight-edits --local-dir ~/factagent-bench/t6-weight-edits
python src/run_benchmark.py --topology t6_weight_edit --backbone llama-3.2-1b-instruct --task tier1_xsum \
    --set serving.weight_edits=llama-3.2-1b-instruct=$HOME/factagent-bench/t6-weight-edits/p10 \
    --set run.owner=<you> --set run.seed=0
```

**Claude labels.** The ground-truth and error-analysis labels made with Claude on Amazon Bedrock are
saved in `results/` and `src/docs/human_labels/`. Reuse them rather than relabelling; the
ground-truth labels are read with `src/configs/metrics/xsum_ground_truth_labels.yaml`.

## Continuing the project

The code is organised around six registries in `src/component/factagent_bench/`: serving,
datasets, agents, topologies, metrics and rewards. To add a topology, backbone, dataset or metric,
register it behind the matching interface and add its config under `src/configs/`; nothing else
changes. Every topology returns the same `TopologyResult`, with token cost and latency, so new
topologies drop straight into the cost analysis.

Read first:
- [`AGENTS.md`](AGENTS.md): the engineering rules (configs not literals, one `results/<run_id>/`
  per run, RAGTruth never trained on).
- [`src/docs/code_dictionary.md`](src/docs/code_dictionary.md): what each module does.
- [`src/docs/decisions.md`](src/docs/decisions.md): every design decision (D-001 onward) with
  its reason.

## Repository layout

| Folder | Contents |
| --- | --- |
| `src/component/` | The `factagent_bench` package |
| `src/configs/` | Every setting: data, topologies, metrics, RL, weight editing, analyses |
| `src/docs/` | Decision log, code dictionary, proposal, run-flow diagram, human labels |
| `src/shellscripts/` | Seed sweeps and the eval-sample freezer |
| `src/tests/` | Unit tests (CPU, no network) |
| `src/*.py` | Thin entrypoints |
| `results/` | One folder per run, cited by `run_id` |
| `cookbooks/` | Notebook rebuilding a paper table from `results/`, and exploratory data analysis (`cookbooks/eda/`) |
| `demo/` | Interactive demo (`demo/index.html`) and the showcase video |
| `presentation/` | Slides, PPTX and PDF |
| `reports/` | Weekly progress reports |
| `research_paper/` | Capstone report (`Latex/`, `Word/`) and journal version (`Latex_CL/`) |

## Licence

The code is released under the [MIT licence](LICENSE). Datasets, model outputs in `results/`, and
the base models keep their own licences: SAMSum is CC BY-NC-ND 4.0, and the Llama adapters are
under the Llama 3.1 and 3.2 Community Licences.

## Acknowledgements

We thank the Data Science Program at The George Washington University for the computing resources
used in this work: AWS EC2 GPU instances and access to Claude models through Amazon Bedrock.
