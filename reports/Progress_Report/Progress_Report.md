Note: Use Markdown Cheat Sheet download in the directory as needed.

- Useful links
  - https://github.com/im-luka/markdown-cheatsheet

---
## Date: Week 1 - September 1 2026
- Topics of discussion
    - Repository created with the course folder template (cookbooks, demo, presentation, reports, research_paper, src)

- Action Items:

* [x] Create the GitHub repository with the course directory template (Sep 1)
---

## Date: Week 2 - September 8 2026
- Topics of discussion
    - Core package `factagent_bench`: config, registries, seeding, logging, run directories, shared types
    - Pinned dependencies in `requirements.txt`
    - First design decisions logged (D-001 to D-028, Sep 10–12): the three backbones, frozen 500-document evaluation samples, vLLM serving with NF4 quantization, decoding settings, and the seven metrics
    - Tier 1 XSum dataset loader

- Action Items:

* [x] Core package merged (PR #5, Sep 11)
* [x] XSum loader merged (PR #8, Sep 12)
* [x] Metrics chosen and ported (D-018 to D-028)
---

## Date: Week 3 - September 15 2026
- Topics of discussion
    - T0 single-agent baseline: vLLM serving, Generator agent, `run_benchmark.py` (D-033)
    - All five model-based metric ports validated against published numbers (D-032)
    - T0 on XSum-500 for all three backbones, seeds 0–2
    - Tier 1 CNN/DailyMail adapter (D-035 to D-038); 32,768-token serving context verified on the A10G (D-039, D-040)
    - EDA for XSum and CNN/DailyMail
    - Proposal and README added to the repository

- Action Items:

* [x] T0 pipeline and Qwen2.5-7B XSum runs (PR #14, Sep 13)
* [x] Mistral-7B and Llama-3.1-8B XSum runs (PRs #15 and #16, Sep 13–14)
* [x] EDA for XSum and CNN/DailyMail (Sep 14)
* [x] Proposal and README committed (Sep 15)
---

## Date: Week 4 - September 22 2026
- Topics of discussion
    - Instructor Review #1 (Sep 20)
    - EDA moved from notebooks to a script (PR #20)
    - Repository restructure (PR #21), which also removed the course template folders
    - README and run-flow diagram (PR #22)
    - Working-session asks: branch protection on main, merge open branches, figures as SVG/EPS/PDF, draw.io diagrams (high level, then low level), share the papers behind FactCC and SummaC
    - Instructor Review #2 (Sep 26, issue #23)

- Action Items:

* [x] Branch protection ruleset on main (in place by Oct 4)
* [ ] Merge or delete open branches
* [ ] Regenerate figures as SVG
* [ ] draw.io source and SVG export for the pipeline diagram
---

## Date: Week 5 - September 29 2026
- Topics of discussion
    - CI: pytest on every pull request and on main (PR #26)
    - CNN/DailyMail merged (PR #27); decision log tracked in `src/docs` (PR #28)
    - Quantization confirmed with Dr. Jafari (D-041, Sep 27)
    - T1 Self-Refine implemented on `feature/T1-topology-libraries` (Sep 29)
    - `config.py` split into a config package (PR #30, Sep 30)
    - Tier 1 SAMSum adapter, frozen sample and prompt (D-042, D-043, Sep 30)
    - T0 on CNN/DailyMail and SAMSum, three backbones, seeds 0–2 (PR #32, Oct 1)

- Action Items:

* [x] CI on pull requests (PR #26)
* [x] Every merge reviewed by a teammate (PRs #26, #27, #28)
* [ ] Review and merge PR #30 and PR #32
* [ ] Open a pull request for T1
---

## Date: Week 6 - October 6 2026
- Topics of discussion
    - Instructor Review #3 (Oct 4)
    - Literature review draft: Introduction and Related Work (20 works) in the course LaTeX template; `reports/` restored per the course sample (PR open, in review)
    - T1 Self-Refine on XSum-500 with Mistral-7B, seeds 0–2, run on the T1 branch: `20261004_184105_t1_self_refine_tier1_xsum_mistral-7b-instruct-v0.3_seed0`, `20261004_191342_..._seed1`, `20261004_194653_..._seed2`
    - Questions for Dr. Jafari: T5 scope (deep track only, shallow track only, or deferred); whether committed SAMSum outputs can stay public under CC BY-NC-ND

- Action Items:

* [ ] Literature review PR merged (Sameer, Oct 6)
* [ ] Primary metrics for XSum recorded as a decision: AlignScore and MiniCheck (Sameer, Oct 5)
* [ ] T1 PR reviewed and merged; T0-vs-T1 comparison on XSum (Siddhanth, Oct 6)
* [ ] Review and merge PR #32, then PR #30 (Kartik, Siddhanth)
---
