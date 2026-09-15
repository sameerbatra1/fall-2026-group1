# FactAgent-Bench
### Do Multi-Agent Critique and Debate Pipelines Improve Factual Consistency in Natural Language Generation?
*A Single-GPU Benchmark Across Agent Topologies, Small Open-Weight LLMs, and an RL-Trained Baseline*

**Proposed by:** Dr. Amir Jafari, Sameer Batra, Kartik Pruthi, Siddhanth Saxena
**Advisor:** Amir Jafari
**Institution:** The George Washington University, Washington DC — Data Science Program
**Email:** [ajafari@gwu.edu](mailto:ajafari@gwu.edu)

> **Note on scope:** This is a proposal. The high-level design (topologies, tasks, backbones, two-track RL comparison, hypotheses, and timeline) reflects the project's intended direction, but many of the more granular methodological choices below — exact reward-function terms, specific hyperparameters, tool choices, and configuration details — are starting points that still need to be researched, tested, and iterated on once the project is underway, and may change as a result.

---

## 1. Objective

Multi-agent LLM pipelines — self-refinement, critique-revise, debate, and planner-executor-verifier architectures — have been shown to reduce hallucination and improve factual consistency in text generation, but nearly all of that evidence comes from GPT-3.5/GPT-4-scale agents.

This project builds a rigorous, reproducible benchmark testing whether those gains transfer to **small (7–8B parameter) open-weight LLMs** running entirely on a single **AWS g5.2xlarge instance** (1× NVIDIA A10G, 24 GB VRAM, 8 vCPUs, 32 GiB RAM) — the compute budget an individual practitioner or small team actually has, as opposed to a frontier-model API budget. The benchmark additionally contrasts these inference-time interventions against a **training-time alternative**: an agent whose factual consistency is improved by reinforcement learning rather than by orchestration.

### Key Objectives

1. **Implement five agent topologies** of increasing sophistication:
   - **T0** — single-agent zero/few-shot generation
   - **T1** — Self-Refine: one agent iteratively critiques and revises its own output (Madaan et al., 2023)
   - **T2** — Critique-Revise with a dedicated Critic agent role, optionally tool-augmented with an NLI-based fact-checking tool (CRITIC-style, Gou et al., 2023)
   - **T3** — Multi-Agent Debate: independent generator agents exchange critiques over multiple rounds and converge via a judge/aggregator (Du et al., 2023; Chan et al., 2023)
   - **T4** — Planner-Executor-Verifier pipeline with claim-level fact verification and a bounded revision loop (MetaGPT/CAMEL-style role specialization, Hong et al., 2023; Li et al., 2023)

2. **Apply every topology to two NLG tasks** where hallucination is a well-documented failure mode: abstractive summarization and grounded long-form question answering.

3. **Run every topology across three small open-weight instruction-tuned backbones** (Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, Qwen2.5-7B-Instruct), 4-bit quantized and served locally, in both **homogeneous** (all agent roles share one backbone) and **heterogeneous** (each role uses a different backbone) configurations, to test whether backbone diversity itself improves factuality at matched agent count.

4. **Implement a sixth condition (T5)** — agents improved via reinforcement learning rather than inference-time orchestration — using a two-track design:
   - **Deep track** (one backbone, selected from Week 2 sanity checks): fine-tuned with **GRPO** (Shao et al., 2024) on *both* Tier 1 (XSum) and Tier 2 (ASQA), using the project's validated factuality metrics as the reward signal (entailment-reward approach of Roit et al., 2023). The resulting RL-tuned variant is then run back through T1–T4, homogeneous and heterogeneous, so "trained" and "orchestrated" gains can be measured separately *and* in combination.
   - **Shallow track** (the other two backbones): fine-tuned on XSum only, passed through a reduced subset of topologies (T1 and T2, homogeneous) as a confirmatory check on whether the deep track's findings generalize or are backbone-specific.
   - T5-standalone (no orchestration) is evaluated under the identical protocol as T0–T4 for every track, enabling a direct comparison between paying for factuality once at training time, on every call at inference time, or both.

5. **Measure**, for every (topology, backbone, task) combination — including the RL-tuned backbone run back through T1–T4 — automatic factual-consistency scores, standard NLG quality metrics, citation-attribution accuracy for grounded QA, and the token cost / wall-clock latency each topology adds relative to the single-agent baseline. For T5, additionally amortize the one-time training cost across request volume to locate the break-even point against the recurring cost of prompted topologies, and measure whether orchestration on top of an already-trained agent yields further gains, no change, or interference.

6. **Validate** the automatic factuality metrics against a held-out human evaluation, and package the full pipeline — agents, topologies, RL training configuration, metrics, and the resulting benchmarking DataFrame — as an open-source, config-driven repository (**FactAgent-Bench**).

*Figure 1: Example figure (2026_Fall_5.png)*

---

## 2. Dataset

All datasets are publicly available for research use with no restricted access, organized into three tiers.

### Tier 1 — Abstractive Summarization (high hallucination risk)

| # | Dataset | Description | Link |
|---|---------|-------------|------|
| 1 | **XSum** (Narayan et al., 2018) | Single-sentence, highly abstractive BBC news summaries; the standard testbed for hallucination in summarization | [HF: EdinburghNLP/xsum](https://huggingface.co/datasets/EdinburghNLP/xsum) |
| 2 | **CNN/DailyMail** (Hermann et al., 2015; See et al., 2017) | Longer, more extractive news summaries; lower-hallucination-risk contrast condition | [HF: abisee/cnn_dailymail](https://huggingface.co/datasets/abisee/cnn_dailymail) |
| 3 | **SAMSum** (Gliwa et al., 2019) | Dialogue summarization — a distinct genre/register from news | [HF: Samsung/samsum](https://huggingface.co/datasets/Samsung/samsum) |
| 4 | **FactCC / SummaC / AggreFact** (Kryscinski et al., 2020; Laban et al., 2022; Tang et al., 2023) | Human factual-consistency labels; used in Week 3 to sanity-check the metric pipeline and in Week 4 as the basis of the T5 reward function | — |

### Tier 2 — Grounded Long-Form Question Answering

| # | Dataset | Description | Link |
|---|---------|-------------|------|
| 5 | **ASQA** (Stelmakh et al., 2022) | Ambiguous factoid questions requiring long-form, multi-aspect answers grounded in Wikipedia passages; evaluated with the ALCE framework (Gao et al., 2023) for citation-attribution precision/recall | [ALCE](https://github.com/princeton-nlp/ALCE) |
| 6 | **ELI5** (Fan et al., 2019) | Open-ended long-form QA with weaker grounding; contrast condition to ASQA's strong Wikipedia grounding | [HF: eli5_category](https://huggingface.co/datasets/eli5_category) |

### Tier 3 — Held-Out Hallucination Stress Test (evaluation only — never tuned or trained on)

| # | Dataset | Description | Link |
|---|---------|-------------|------|
| 7 | **HaluEval** (Li et al., 2023) | QA and summarization hallucination benchmark with sampled and human-annotated hallucinated/non-hallucinated pairs | [GitHub](https://github.com/RUCAIBox/HaluEval) |
| 8 | **RAGTruth** (Niu et al., 2024) | Span-level hallucination annotations for retrieval/context-grounded generation | [GitHub](https://github.com/ParticleMedia/RAGTruth) |

### Dataset / Pipeline Preparation

- A common loader pairs each source document/question with its grounding evidence (source article, dialogue, or retrieved Wikipedia passages), giving every factuality metric, Verifier-agent tool call, and RL reward computation a fixed evidence set to check against.
- No live web search or external retrieval API is required — every dataset ships with its own grounding evidence, keeping the pipeline reproducible and free of flaky dependencies.
- A stratified evaluation sample per (task, tier) is fixed for both automatic metrics and the Week 14 human evaluation, with a documented random seed.

### RL Training Split Discipline

- **Deep track** (one backbone): trained on the training splits of *both* XSum and ASQA, yielding two RL-tuned variants. CNN/DailyMail, SAMSum, and ELI5 are evaluation-only, giving a cross-genre transfer measurement at no additional training cost.
- **Shallow track** (other two backbones): trained on the XSum training split only; all other Tier 1/2 datasets are evaluation-only. Bounded to 2 fine-tunes total (backbone-generality check, not an independent full sweep).
- **Tier 3 is never trained on**, under any condition — it is the primary instrument for detecting reward overfitting.

---

## 3. Rationale

Multi-agent LLM pipelines are one of the most active current threads in NLP: Self-Refine (Madaan et al., 2023) and Reflexion (Shinn et al., 2023) show a single agent can improve its own output through iterative self-critique; Du et al. (2023) show multi-agent debate improves factuality and reasoning; ChatEval (Chan et al., 2023) shows multi-agent debate improves evaluation quality; CRITIC (Gou et al., 2023) shows tool-augmented critiquing corrects factual errors; and MetaGPT (Hong et al., 2023) / CAMEL (Li et al., 2023) show role-specialized agent pipelines can tackle complex tasks end to end. Frameworks like AutoGen (Wu et al., 2023) have made these architectures easy to build.

But almost all of this evidence was generated with GPT-3.5/4-scale agents. Whether the same gains hold when every agent is a small (7–8B) open-weight model — the regime an individual practitioner or student team can actually afford to run continuously — is an open question with real practical stakes: if small agents cannot reliably critique or debate, multi-agent pipelines are simply a compute-cost multiplier with no factuality benefit at this scale.

**A second gap concerns where compute should be spent.** Topologies T1–T4 are all inference-time interventions — every additional critique round, debate exchange, or verification pass is paid again on every request, permanently. RL offers the opposite trade: a single fixed training cost, after which inference returns to single-agent cost. RL with entailment-based rewards has been shown to improve summarization factuality directly (Roit et al., 2023), and GRPO (Shao et al., 2024) makes policy optimization tractable at 7–8B scale without a separate value network. Because recent work has found prompt-level optimization can outperform GRPO-style training on some reasoning benchmarks, the direction of this trade is genuinely uncertain and untested in the factual generation setting this project targets.

**A further question is whether training and orchestration compose.** Prior multi-agent work critiques and revises a fixed, untrained generator; no existing study asks whether an already RL-tuned generator still benefits from Self-Refine / Critique-Revise / Debate / Planner-Executor-Verifier, or whether training closes the gap orchestration exists to close. This project runs the RL-tuned agent back through T1–T4 to measure that interaction directly.

No existing study directly benchmarks the full topology spectrum against multiple small open-weight backbone families, in both homogeneous and heterogeneous configurations, alongside a training-time RL baseline, while also reporting added inference cost. This project fills that gap.

### Why This Project Is Timely and Publishable

- Small-model agentic pipelines are an active, fast-moving research area with dedicated venues (ACL/EMNLP/NAACL trustworthy-NLG and LLM-agents workshops; growing multi-agent-systems presence at NeurIPS/ICLR workshops).
- The factuality-gain-per-token-cost framing connects directly to the test-time-compute-scaling literature (Snell et al., 2024), giving a clean, citable analytical contribution beyond a simple leaderboard.
- The training-vs-inference-time comparison (H5) extends that framing to its training-time counterpart, with a novel request-volume break-even analysis not present in either literature. Running the RL-tuned agent back through T1–T4 further tests whether the two spends compose, substitute, or interfere — a question neither literature has posed, since both treat the generator being improved as fixed.
- The homogeneous-vs-heterogeneous backbone comparison (H3) is underexplored in prior multi-agent debate work, which mostly uses identical or API-only agents.
- A negative or plateauing result (small agents cannot self-correct reliably, or RL does not beat orchestration) is just as publishable and useful to practitioners as a positive one — every outcome is a reportable finding.
- The entire pipeline, including RL training, is designed to run on one AWS g5.2xlarge using 4-bit quantization, vLLM serving, and QLoRA adapters. A small-scale preliminary test prior to submission suggests this is feasible, though full-scale training runs still need to be validated as the project proceeds (see Possible Issues, item 9).

---

## 4. Approach

The project runs in 8 phases over 16 weeks. Phase 3.5 (the RL track) runs concurrently with Phases 3–5 on team members' own instances.

| Phase | Weeks | Focus |
|-------|-------|-------|
| 1 | 1–2 | Foundations & infrastructure |
| 2 | 3–4 | Single-agent (T0) & Self-Refine (T1) baselines |
| 3 | 5–6 | Critique-Revise (T2) & tool-augmented verification |
| 3.5 | 5–10 (parallel) | RL-trained topology (T5): training, then re-entry into T1–T4 |
| 4 | 7–8 | Multi-Agent Debate (T3) |
| 5 | 9–10 | Planner-Executor-Verifier (T4) |
| 6 | 11–12 | Hallucination stress-test & cross-condition analysis |
| 7 | 13–14 | Statistical analysis & human evaluation |
| 8 | 15–16 | Paper, guidelines, and code release |

### Phase 1 — Foundations & Infrastructure (Weeks 1–2)

**Week 1 — Setup & Data Pipeline**
- Install vLLM, HuggingFace transformers/accelerate, bitsandbytes/AutoAWQ, AutoGen, the RL stack (TRL, PEFT), and factuality-metric libraries (SummaC, SelfCheckGPT, ALCE eval scripts, rouge-score, bert-score).
- Build the three-tier data pipeline with fixed evaluation samples and seeds. Project structure: `agents/`, `topologies/`, `rl/`, `datasets/`, `metrics/`, `benchmarks/`, `notebooks/`.
- Create `model_registry.csv` (backbone, quantization, context length, measured throughput) and `run_matrix.csv` enumerating every planned experiment up front (with owner and GPU-hours columns) to keep total run count bounded.

**Week 2 — Backbone Serving, Sanity Checks & RL Feasibility Gate**
- Deploy Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, and Qwen2.5-7B-Instruct (4-bit) behind a common local OpenAI-compatible vLLM endpoint.
- Validate throughput/latency and instruction-following per backbone before layering on agent pipelines.
- Stand up the GRPO training environment and confirm the memory/wall-clock envelope on target hardware. **Hard feasibility gate**: if a training step doesn't fit budget, the deep-track backbone is rescoped before dependent work begins.
- Flag a tentative deep-track backbone (confirmed Week 4); the other two become the shallow track.

### Phase 2 — Single-Agent & Self-Refine Baselines (Weeks 3–4)

**Week 3 — T0 Baseline & Metric Validation**
- Implement T0 on Tier 1 (summarization).
- Implement the automatic factuality-metric pipeline (FactCC, SummaC, BERTScore, ROUGE-L) and validate against AggreFact's human labels.

**Week 4 — T1 Self-Refine & Reward Function Construction**
- Implement Self-Refine (up to 3 rounds, early-stopping on convergence); run T0 and T1 across all backbones on Tier 1.
- Wrap the Week 3 metric pipeline as a GRPO reward function (entailment + length-floor + ROUGE-L term, intended to reduce the risk of degenerate short-output solutions — the exact weighting will need tuning once training begins).
- Confirm the deep-track backbone against Week 3's T0 performance.

### Phase 3 — Critique-Revise & Tool-Augmented Verification (Weeks 5–6)

**Week 5 — T2 Critique-Revise**
- Implement T2 with a dedicated Critic agent role, optionally tool-augmented with an NLI entailment model (e.g., DeBERTa-based) as a fact-checking tool.

**Week 6 — Extend to Long-Form QA**
- Run T2 across all backbones × Tier 1; extend T0/T1/T2 to Tier 2 (ASQA/ELI5), adding ALCE-style citation-attribution metrics.

### Phase 3.5 — RL-Trained Topology: Training, Then Re-Entry Into T1–T4 (Weeks 5–10, parallel track)

Runs concurrently with Phases 3–5 on team members' own instances, interleaved (not appended) so a failed training run can be diagnosed without consuming paper-writing weeks.

| Week | Deep Track | Shallow Track |
|------|-----------|---------------|
| 5 | GRPO training begins on XSum (QLoRA on 4-bit base) | GRPO training begins in parallel on XSum, one backbone per instance |
| 6 | XSum run completes; ALCE-style reward built; ASQA training begins | Both XSum runs complete |
| 7 | ASQA run completes (2 RL variants total) | — |
| 7 (all tracks) | Standalone T5 evaluation for every trained variant, including cross-genre/cross-dataset transfer | |
| 8 | XSum- and ASQA-trained variants plugged into T1 & T2 (homogeneous) | Both variants plugged into T1 only (homogeneous) |
| 9 | RL-tuned XSum variant plugged into T3 (homogeneous) | — |
| 10 | Variants plugged into T3 (heterogeneous) and T4 (homo + hetero) — deep-track matrix complete | Variants plugged into T2 (homogeneous) — shallow-track confirmatory pass complete |

KL divergence from the frozen reference policy and the reward trajectory are logged at every training step for every run; a rising reward alongside diverging KL is grounds for halting and re-tuning.

### Phase 4 — Multi-Agent Debate (Weeks 7–8)

**Week 7 — Homogeneous Debate**: Implement T3 (Du et al., 2023) — 3 independent generator agents produce initial answers, exchange critiques over up to 3 rounds, and converge via a judge/aggregator (optionally ChatEval-style); homogeneous configuration first.

**Week 8 — Heterogeneous Debate**: Add the heterogeneous configuration to test H3; run T3 across Tiers 1–2. Heterogeneous debate is a bounded set of principled contrasts (debater pool fixed as all-three-diverse, judge backbone rotated — 3 configurations) rather than a full cross product.

### Phase 5 — Planner-Executor-Verifier Pipeline (Weeks 9–10)

**Week 9 — T4 Implementation**: Planner agent decomposes the source/question into claims or an outline; Executor/Writer drafts per the plan; Verifier checks each claim against the source (reusing the Phase 3 NLI tool) and triggers a bounded revision loop.

**Week 10 — Full T4 Sweep**: Run T4 across all backbones × Tiers 1–2; log per-topology token cost and latency for every run so far. Heterogeneous T4 is a targeted Executor/Verifier contrast (Planner held fixed).

### Phase 6 — Hallucination Stress-Test & Cross-Condition Analysis (Weeks 11–12)

**Week 11 — Held-Out Generalization Check**: Evaluate the best-performing configuration per topology (T0–T5-standalone, plus deep-track train+orchestrate combinations) on Tier 3 (HaluEval, RAGTruth). This check carries extra weight for T5 and train+orchestrate combinations, which inherit the risk of overfitting to the reward metric.

**Week 12 — Master Benchmark Assembly**: Assemble the full benchmarking DataFrame — (topology × backbone × task × homogeneous/heterogeneous × trained/untrained) → factual-consistency score, ROUGE/BERTScore/citation-attribution, token cost, latency, and training cost in GPU-hours. Test the central hypotheses:

| Hypothesis | Question |
|------------|----------|
| **H1** | Does factual consistency improve monotonically as topology sophistication increases (T0 → T4), or does it plateau/reverse? |
| **H2** | Is the multi-agent benefit backbone-dependent? |
| **H3** | Does a heterogeneous ensemble outperform a homogeneous one at matched agent count/compute? |
| **H4** | What is the factuality-gain-per-token-cost Pareto frontier — which topology is worth its added cost under a fixed latency budget? |
| **H5a** (train vs. orchestrate) | Does training-time investment outperform inference-time investment? Where does T5-standalone fall on the H4 frontier, and at what request volume does it become cheaper than the best prompted topology? |
| **H5b** (train *and* orchestrate) | Does orchestration still improve an already-trained agent, or does training close the gap it exists to close? |
| **H5c** (generality of H5b) | Does the H5b effect hold on the shallow-track backbones, or is it deep-track-specific? |

### Phase 7 — Statistical Analysis & Human Evaluation (Weeks 13–14)

**Week 13 — Statistical Testing**: Bootstrapped confidence intervals on every factuality delta; regression of factuality gain on topology sophistication, backbone family, and token-cost multiplier (resolves H1, H2, H4, H5a); paired trained-vs-untrained delta analysis (resolves H5b, H5c). Hypotheses are pre-registered as confirmatory vs. exploratory, with a multiple-comparisons correction (Holm-Bonferroni or Benjamini-Hochberg FDR) applied to the confirmatory set.

**Week 14 — Human Evaluation**: All three students independently rate a stratified sample (~150–200 outputs) for factual consistency and fluency, blinded to topology/backbone; compute inter-annotator agreement (Fleiss' kappa / Krippendorff's alpha) and correlate with automatic metrics. T5-standalone and train+orchestrate outputs are deliberately oversampled, since human rating is the only instrument capable of detecting reward exploitation that the metric itself scores as success.

### Phase 8 — Guidelines, Paper, and Code Release (Weeks 15–16)

**Week 15 — Research Paper Draft**: Related Work, Methods, and Dataset sections are drafted incrementally from Phase 2 onward, so Week 15 is reserved for Results, the two frontier analyses, guidelines, and integration.

Paper structure (8–10 pages, ACL/EMNLP/NAACL Findings or trustworthy-NLG/LLM-agents workshop format):
1. Abstract — motivation, scope, key findings (H1–H5c)
2. Introduction — the small-model gap in the multi-agent-factuality literature
3. Related Work — Self-Refine, Reflexion, Multi-Agent Debate, ChatEval, CRITIC, MetaGPT/CAMEL, RL for factual generation
4. FactAgent-Bench — topologies, backbones, tasks, RL training setup, evaluation protocol
5. Results — topology-fidelity spectrum, backbone dependence, homogeneous vs. heterogeneous
6. The Factuality-per-Token-Cost Pareto Frontier
7. Training-Time vs. Inference-Time Factuality — break-even point (H5a); composition effects (H5b, H5c)
8. Practical Guidelines for Single-GPU Agentic NLG Deployment
9. Conclusion & Future Work — tool-augmented RAG, larger agent counts, RL on orchestrated rollouts

**Week 16 — Code Release & Documentation**
- Publish the FactAgent-Bench GitHub repository: config-driven `run_benchmark.py --topology all --backbone all --task all`
- Release trained QLoRA adapter weights and GRPO training configuration
- Jupyter notebooks: one per phase, plus one cross-condition analysis notebook
- README with quickstart, single-GPU reproduction guide, and vLLM serving setup
- `requirements.txt` with pinned dependencies; final presentation

---

## 5. Timeline

| Week | Milestones |
|------|-----------|
| 1 | Setup; three-tier data pipeline; `model_registry.csv`, `run_matrix.csv` |
| 2 | Three backbones deployed via vLLM (4-bit); sanity checks; **GRPO feasibility gate passed**; deep/shallow track split flagged |
| 3 | T0 baseline on Tier 1; factuality-metric pipeline validated vs. AggreFact |
| 4 | T1 Self-Refine across all backbones on Tier 1; reward function built; **deep-track backbone confirmed** |
| 5 | T2 Critique-Revise with tool-augmented Critic; GRPO training begins (deep track + shallow track, both on XSum) |
| 6 | T0/T1/T2 extended to Tier 2; ALCE metrics added; deep-track XSum completes, ASQA training begins; shallow-track XSum completes |
| 7 | T3 homogeneous debate; deep-track ASQA completes (2 RL variants); standalone T5 evaluation, incl. transfer checks |
| 8 | T3 heterogeneous (H3 test); first train+orchestrate runs (deep-track → T1/T2; shallow-track → T1) |
| 9 | T4 implemented; deep-track variant → T3 (homogeneous) |
| 10 | T4 full sweep; deep-track → T3 heterogeneous & T4 (deep-track matrix complete); shallow-track → T2 (confirmatory pass complete) |
| 11 | Held-out generalization check on Tier 3 (HaluEval, RAGTruth) |
| 12 | Master benchmarking DataFrame assembled; **H1–H4 and H5a–H5c hypothesis tests run** |
| 13 | Statistical analysis; factuality-gain regression; paired delta analysis; multiple-comparisons correction |
| 14 | Human evaluation (~150–200 outputs, oversampling T5/train+orchestrate); inter-annotator agreement |
| 15 | Research paper draft — Results, frontier analyses, guidelines, integration |
| 16 | Code release, adapter weights, README, notebooks, final presentation |

**Total: 16 weeks (one semester)**

### Key Milestones

- **Week 2** — GRPO feasibility confirmed; deep/shallow split decided before dependent work begins
- **Week 4** — Single-agent & Self-Refine baselines complete; reward function ready; deep-track backbone confirmed
- **Week 6** — Critique-Revise complete; extended to grounded QA; deep-track XSum training complete, ASQA underway; shallow-track training complete
- **Week 7** — All RL training complete (4 fine-tunes: 2 deep-track, 2 shallow-track); standalone T5 results in hand
- **Week 8** — Multi-agent debate complete (incl. heterogeneous); first train+orchestrate results available
- **Week 10** — Planner-Executor-Verifier complete; deep-track matrix complete; shallow-track confirmatory pass complete
- **Week 12** — All hypothesis tests (H1–H4, H5a–H5c) resolved
- **Week 14** — Human evaluation complete; metrics validated; reward-exploitation audit complete
- **Week 16** — Paper submitted; code released

### Deliverables by Week 16

- A benchmark spanning five inference-time topologies, an RL-trained condition, and the RL-tuned agent re-run through T1–T4 (deep track: full matrix; shallow track: confirmatory T1/T2 pass), across three backbones, homogeneous/heterogeneous configurations, and two NLG tasks
- Quantitative answers on whether small-model multi-agent factuality gains hold, are backbone-dependent, benefit from heterogeneity, and are worth their inference cost
- A measured training-vs-inference break-even point (H5a) and a direct measurement of whether the two spends compose, substitute, or interfere (H5b), including generalization across backbones (H5c)
- A human-validated automatic factuality-metric pipeline, including a reward-exploitation audit
- A practical topology-selection guideline table for single-GPU agentic NLG deployment
- Released QLoRA adapter weights (4 fine-tunes) and GRPO training configuration
- Research paper draft (8–10 pages)
- Open-source FactAgent-Bench repository with reproducible notebooks

---

## 6. Expected Number of Students

**Recommended: 3 students**

| Student | Focus | Responsibilities | Skills |
|---------|-------|-------------------|--------|
| **1** | Serving infrastructure & critique-based topologies (T0–T2) | vLLM multi-backbone serving, T0/T1/T2 implementation, NLI-based tool-augmented Critic, factuality-metric pipeline & AggreFact validation, `model_registry.csv`; runs one shallow-track GRPO run (Week 5); extends T1/T2 to accept RL-tuned checkpoints; owns Week 8/10 shallow- and deep-track train+orchestrate runs through T1/T2 | LLM serving/quantization, prompt engineering, Python, NLI/NLP evaluation |
| **2** | Multi-agent debate & planner-executor-verifier (T3–T4) | Debate implementation (homo + hetero), Planner-Executor-Verifier pipeline, cost/latency instrumentation, master benchmarking DataFrame, hypothesis testing (H1–H4); runs the other shallow-track GRPO run; extends T3/T4 for RL-tuned checkpoints; owns Week 9/10 deep-track train+orchestrate runs through T3/T4 | Agent orchestration (AutoGen), statistical analysis, ALCE-style citation evaluation |
| **3** | RL track (deep & shallow), benchmarking infrastructure & visualization (T5) | Full RL track design (reward functions for XSum & ASQA, shared QLoRA training script, reward-exploitation monitoring); personally runs deep-track training (both datasets, Weeks 5–7); standalone T5 evaluation and transfer checks; H5a/H5b/H5c analysis design and break-even calculation; config-driven experiment orchestrator and `run_matrix.csv` tracker; GPU scheduling protocol; all publication-quality figures | RL for LLMs (GRPO/PPO), QLoRA/PEFT, TRL, experiment orchestration, data visualization |

### Shared Responsibilities (all three students)

- Cross-condition analysis, human evaluation and inter-annotator agreement, guideline synthesis, paper writing (incremental Related Work/Methods/Dataset drafting from Phase 2), code documentation, final presentation
- Weekly integration meetings; Weeks 5–10 meetings additionally track GPU scheduling, since RL training and topology re-runs compete for the same hardware

---

## 7. Possible Issues

| # | Issue | Solution |
|---|-------|----------|
| 1 | **Multi-agent pipelines multiply inference cost** — N agents × multiple rounds means T3/T4 can cost 5–15× the T0 baseline | 4-bit quantization, vLLM continuous batching/PagedAttention, fixed max-round budget (3) with early stopping; cost logged as a first-class metric feeding the H4 Pareto analysis |
| 2 | **Small models may lack reliable self-critique ability** — gains may be smaller, absent, or negative vs. GPT-4-scale prior work | This is the project's central research question (H1), not a bug to engineer away; the paper narrative accommodates any outcome from Week 1 |
| 3 | **GPU memory pressure** serving multiple backbones and concurrent agent contexts | Serve one backbone at a time per experiment batch; 4-bit quantization; bounded context lengths; inference-only workload keeps memory within budget |
| 4 | **Automatic factuality metrics are imperfect proxies** — known to disagree with human judgment in some cases | Week 3 validates the metric pipeline against AggreFact before trusting it; Week 14 human evaluation re-validates it, reporting human-automatic correlation explicitly |
| 5 | **Debate/Self-Refine loops may not converge** — agents can oscillate instead of converging | Fixed max-round budget with early stopping on consensus/no change; non-convergence rate logged as a reported statistic, not discarded |
| 6 | **Total run count could balloon** — full cross product of role-to-backbone assignments alone would exceed 500 heterogeneous configurations; train+orchestrate re-runs add a second growth axis | `run_matrix.csv` enumerates the full bounded run set in Week 1; heterogeneous configs only run where meaningful (T3, T4) as principled contrasts; only the deep-track backbone gets the full T1–T4 re-run (4 trained variants total, not 6) |
| 7 | **Library/version drift** — vLLM, AutoGen, TRL, PEFT, transformers are actively maintained; API changes could break reproducibility | Pin all dependency versions in `requirements.txt` from Week 1 |
| 8 | **Reward exploitation by the RL-trained policy** — a metric validated for scoring baselines isn't necessarily robust to direct optimization (hedging, verbatim copying, omitting checkable claims) | Planned mitigations, to be tuned during training: a composite reward with a length floor and a quality term aimed at discouraging the most common degenerate solutions; a KL penalty against the frozen reference policy; per-step reward/KL logging to catch divergence early; T5-standalone and train+orchestrate outputs oversampled in the Week 14 human evaluation as a further check |
| 9 | **GRPO memory/wall-clock ceiling on a single A10G**, across four training runs — peak VRAM scales with group size × sequence length; long-source datasets can exceed 24 GB | A small-scale preliminary test prior to submission is encouraging: a short 50-step run (8B backbone, XSum, group size 4, 128-token cap) completed without OOM at both a 512-token prompt cap (~14 GB peak reserved) and a 1080-token prompt cap (~23 GB peak reserved). These figures are indicative, not a guarantee at full scale, so the project plans to operate in a conservative ~768–896 token range and re-validate memory/throughput once full training runs begin. Fallback if the ceiling binds on a specific run: drop the affected backbone to standalone-only (shallow track) or drop the ASQA run and scope H5a/H5b to Tier 1 only (deep track) |
| 10 | **GPU contention across a three-person team** — RL training occupies a GPU for hours and competes with inference sweeps other members need | Each member operates an independent g5.2xlarge; runs partitioned by owner (not time-shared) via `run_matrix.csv`; QLoRA adapters checkpointed to shared storage after every run; Student 3 provides the shared GRPO script before Week 5 so others can launch shallow-track runs unattended |
| 11 | **Train+orchestrate re-integration inflates T1–T4 workload** — each topology re-runs once more per trained variant, landing in the already-busy Weeks 8–10 | T1/T2 and T3/T4 written config-driven from Week 1 (generator specified by model/checkpoint path); re-running against an RL-tuned checkpoint is a config change, not new code. Deep/shallow split bounds the cost — only the deep-track backbone reaches the full T1–T4 re-run |

### Risk Mitigation Timeline

- **Weeks 1–3** — Verify backbone serving throughput and factuality-metric pipeline against AggreFact before the main sweep
- **Week 2** — GRPO feasibility gate passed; deep/shallow split decided before dependent work begins
- **Weeks 4–10** — Monitor per-topology token cost and non-convergence rate; checkpoint intermediate results after every phase
- **Weeks 5–7** — Monitor reward/KL trajectories at every RL step across all four training runs; halt and re-tune on divergence
- **Weeks 8–10** — Confirm train+orchestrate runs reuse config-driven topology code; track against `run_matrix.csv` to catch scope creep
- **Weeks 11–12** — Cross-check held-out stress-test results against Tier 1–2 findings before finalizing H1–H5c
- **Weeks 13–14** — All three students independently verify hypothesis-test results and cross-check human-eval inter-annotator agreement
- **Weeks 15–16** — 3-day code freeze for README and notebook review before public release

---

## Contact

- **Author:** Amir Jafari
- **Email:** [ajafari@gwu.edu](mailto:ajafari@gwu.edu)
- **GitHub:** [sameerbatra1/fall-2026-group1](https://github.com/sameerbatra1/fall-2026-group1)
