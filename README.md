# FactAgent-Bench

A single-GPU benchmark studying whether multi-agent critique/debate pipelines improve factual consistency in small (7–8B) open-weight LLMs, and whether reinforcement learning (GRPO) is a better place to spend compute than orchestration.

**Team:** Sameer Batra, Kartik Pruthi, Siddhanth Saxena · **Advisor:** Dr. Amir Jafari · GWU Data Science Program
**Contact:** [ajafari@gwu.edu](mailto:ajafari@gwu.edu) · **Repo:** [sameerbatra1/fall-2026-group1](https://github.com/sameerbatra1/fall-2026-group1)

*This README tracks progress against the proposed scope. See [`docs/proposal.md`](./docs/proposal.md) for the full objectives, datasets, methodology, timeline, team roles, and risk mitigation.*

## What this project does

Most evidence that multi-agent LLM pipelines (self-refine, critique-revise, debate, planner-executor-verifier) reduce hallucination comes from GPT-3.5/4-scale agents. This project tests whether those gains hold for small open-weight models on a **single AWS g5.2xlarge (1× A10G, 24GB VRAM)** — realistic hardware for an individual or small team — and compares that inference-time approach against a training-time alternative (RL-tuned factuality).

## Scope

- **5 agent topologies** (T0–T4): single-agent → self-refine → critique-revise → multi-agent debate → planner-executor-verifier
- **1 RL-trained condition** (T5): GRPO fine-tuning for factuality, run standalone *and* re-inserted into T1–T4 to test whether training and orchestration compose
- **3 backbones**: Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, Qwen2.5-7B-Instruct (4-bit, homogeneous + heterogeneous agent configs)
- **2 tasks**: abstractive summarization (XSum, CNN/DailyMail, SAMSum) and grounded long-form QA (ASQA, ELI5)
- **1 held-out stress test**: HaluEval, RAGTruth (generalization check only, never trained on)
- **Metrics**: factual-consistency scores, NLG quality, citation attribution, token cost, latency, human evaluation
- **6 hypotheses (H1–H5c)** covering topology scaling, backbone dependence, homogeneous vs. heterogeneous agents, cost/quality trade-offs, and train-vs-orchestrate comparisons
- **Timeline**: 16 weeks, 3 students
- **Deliverable**: open-source, config-driven benchmark repository + trained adapter weights + 8–10 page paper

## Install and run

Tested on Linux x86_64 with Python 3.14 (AWS g5.2xlarge, one A10G 24 GB; NVIDIA driver 595, CUDA 13.2).
Generation and training need the GPU; analyses run on the CPU.

```bash
git clone https://github.com/sameerbatra1/fall-2026-group1.git
cd fall-2026-group1
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # exact pins
pip install -e .                  # the factagent_bench package (src/component/)
python -m pytest src/tests -q     # CPU only, no network
```

Gated models (Llama) need a Hugging Face token in `HF_TOKEN`; the Claude labellers need AWS
credentials for Amazon Bedrock in the standard AWS environment variables. Nothing secret is read
from the repository.

Every entrypoint writes one `results/<run_id>/` (config, manifest with git SHA and seeds,
per-item `metrics.csv`, `summary.json`). Each is a thin wrapper; its docstring has the full usage.

| What | Command |
| --- | --- |
| One benchmark cell (topology × backbone × task × seed) | `python3 src/run_benchmark.py --topology t0_single_agent --backbone qwen2.5-7b-instruct --task tier1_xsum --set run.owner=<name> --set run.seed=0` |
| T5 GRPO training | `python3 src/run_training.py --config src/configs/rl/grpo_xsum.yaml --backbone qwen2.5-7b-instruct --set run.owner=<name> --set run.seed=0` |
| Cost, break-even and gains for one dataset | `python3 src/run_analysis.py --config src/configs/analysis/cost_xsum.yaml --set run.owner=<name>` |
| Hypothesis tests H1–H5a | `python3 src/run_hypothesis_tests.py --config src/configs/analysis/hypotheses.yaml --set run.owner=<name>` |
| Error types of unsupported claims | `python3 src/run_error_types.py --config src/configs/analysis/error_types_xsum.yaml --set run.owner=<name>` |
| Reproduce each metric's published number | `python3 src/validate_metrics.py` |

Sweeps over seeds are in `src/shellscripts/`. Every run used in the paper is listed in
`src/run_matrix.csv` with its `run_id`; every design decision is in `src/docs/decisions.md`.

## Progress

Checkpoints below are grouped by proposal phase (see [`docs/proposal.md`](./docs/proposal.md), Section 4). A checkpoint is marked done once its deliverable is implemented, merged to `main`, and runnable end-to-end — not per-commit and not merely open as a PR.

### Phase 1 — Foundations & Infrastructure (Weeks 1–2)

- [x] Repo scaffolding & `factagent_bench` package (config, registry, seeding, logging, pinned `requirements.txt`)
- [x] Tier 1 dataset pipeline: `DatasetAdapter` base + XSum adapter, frozen 500-doc evaluation sample, stratification/trainability gate
- [x] EDA for XSum and CNN/DailyMail (merged)
- [ ] Tier 1 CNN/DailyMail dataset adapter, config, and tests (`datasets-tier1-cnndm` branch — implemented, not yet merged to `main`)
- [x] Three backbones (Llama-3.1-8B, Mistral-7B-v0.3, Qwen2.5-7B) served locally via vLLM (4-bit/bitsandbytes) with `model_registry.csv`
- [ ] `run_matrix.csv` experiment tracker
- [ ] GRPO/RL feasibility gate — blocked on the T5/RL scope decision below before infra work starts

### Phase 2 — Single-Agent Baseline & Metric Validation (Weeks 3–4)

- [x] Factuality/NLG metric pipeline implemented (FactCC, SummaC, BERTScore, ROUGE-L, AlignScore, MiniCheck) with reproduction checks against each metric's published numbers
- [ ] Metric pipeline validated against AggreFact human labels
- [x] T0 single-agent topology + `run_benchmark.py`, run across all 3 backbones on the frozen XSum 500 (3 seeds each)
- [ ] T1 Self-Refine topology
- [ ] GRPO reward function built from the metric pipeline

### Phase 3+ — Not yet started

- [ ] T2 Critique-Revise with tool-augmented NLI fact-checking
- [ ] Tier 2 grounded QA integration (ASQA, ELI5) with ALCE citation-attribution metrics
- [ ] T5 RL track: GRPO fine-tuning (deep track + shallow track), standalone evaluation
- [ ] T3 Multi-Agent Debate (homogeneous + heterogeneous)
- [ ] T4 Planner-Executor-Verifier
- [ ] Train+orchestrate re-integration (RL-tuned backbones run back through T1–T4)
- [ ] Tier 3 held-out hallucination stress test (HaluEval, RAGTruth)
- [ ] Master benchmarking DataFrame and hypothesis testing (H1–H5c)
- [ ] Statistical analysis (bootstrapped CIs, regression, multiple-comparisons correction)
- [ ] Human evaluation and inter-annotator agreement
- [ ] Research paper draft
- [ ] Public code release, adapter weights, and reproduction notebooks

## Process checklist (Instructor Review #1, 2026-09-20)

Course/process requirements are tracked separately from research progress above, since they're graded independently and on their own deadlines. Grouped by theme, not by individual review bullet.

- [ ] **T5/RL scope decision** — decide this week whether T5 stays in scope as originally proposed or gets cut down (topology/backbone grid) to pay for it; write the decision into `docs/proposal.md`
- [ ] **Governance** — branch protection ruleset on `main` (require PR + 1 approval, block force-push, restrict deletions); every PR reviewed by a teammate before merge (0/7 so far); PRs reference `Closes #N` so merges auto-close tickets
- [ ] **Project management** — milestones created for 2026-10-20 and 2026-12-08 with open tickets attached; reviewer given board access so future reviews land as tickets, not issues
- [ ] **Commit attribution** — `git config --global user.name/user.email` set on every machine (EC2 box included) so no more commits land under an unlinked `Ubuntu <ubuntu@ip-...>` identity
- [ ] **CI** — GitHub Action running `pytest` on every PR; longer-term, `mypy`/`pyright` in strict mode over `src/component/`
- [ ] **Figures & diagrams** — centralized `figure_format: svg` config + shared plotting helper (no more raster results figures); a `.drawio` + `.drawio.svg` pipeline diagram for the T0–T5 topology design
- [ ] **Literature review & bibliography** — `references.bib` populated with the works already cited in the proposal (10+); formal report doc drafted in `reports/Latex_report/` or `reports/Word_Report/` with a written literature review (draft due 2026-10-06, complete by 2026-10-20)
- [ ] **Progress reports** — one entry per working session going forward in `reports/Progress_Report/`

See [`docs/proposal.md`](./docs/proposal.md) for the full proposal.