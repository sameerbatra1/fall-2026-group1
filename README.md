# FactAgent-Bench

A proposed single-GPU benchmark to study whether multi-agent critique/debate pipelines improve factual consistency in small (7–8B) open-weight LLMs, and whether reinforcement learning (GRPO) is a better place to spend compute than orchestration.

**Team:** Sameer Batra, Kartik Pruthi, Siddhanth Saxena · **Advisor:** Dr. Amir Jafari · GWU Data Science Program
**Contact:** [ajafari@gwu.edu](mailto:ajafari@gwu.edu) · **Repo:** [sameerbatra1/fall-2026-group1](https://github.com/sameerbatra1/fall-2026-group1)

*This README summarizes the proposed scope. Many of the finer methodological details (reward-function design, specific configs, hyperparameters) are starting points that still need to be researched and tested — see the full proposal for caveats and planned fallbacks.*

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

See [`proposal.md`](./proposal.md) for the full proposal (objectives, datasets, methodology, timeline, team roles, and risk mitigation).
