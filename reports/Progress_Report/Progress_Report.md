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

## Date: Week 7 - October 13 2026
- Topics of discussion
    - Instructor Review #4 (Oct 11)
    - Literature review merged (PR #36); progress report started (PR #38); pipeline diagram (PR #40); SAMSum T0 runs merged (PR #32) (Sameer; reviewed and merged by Kartik)
    - XSum primary metrics recorded: AlignScore and MiniCheck (D-045, Sameer)
    - T5 scope and method: GRPO only, standalone, three backbones, XSum then ASQA; AlignScore reward, MiniCheck held out (D-046 to D-050; PRs #43, #45; Sameer)
    - T1 Self-Refine redesigned to follow Madaan et al. (2023); the nine earlier Mistral T1 runs superseded (D-051, D-052; Sameer)
    - T5 training settings fixed: TRL GRPOTrainer, Dr. GRPO loss, LoRA r16/α32, 10,000 XSum articles, group size 8, 1,536-token cap; memory measured on the A10G (D-053 to D-063; Sameer)

- Action Items:

* [x] Literature review PR merged (PR #36, Oct 11)
* [x] Primary metrics for XSum recorded (D-045)
* [x] T5 reward and training design approved and merged (PRs #43, #45)
* [ ] T1 PR reviewed and merged
---

## Date: Week 8 - October 20 2026
- Topics of discussion
    - T5 XSum fine-tunes complete for all three backbones; no evaluation article in the training pool (D-068; PRs #53, #54; Sameer)
    - T1 Self-Refine rebuilt as Algorithm 1 with a separate feedback role, at most 4 rounds (D-100 to D-107); worked-example leak found and fixed (D-109, D-110); nine clean XSum runs (D-113) (Sameer)
    - T1 merged (PR #34, Oct 20, Sameer); T2 merged (PRs #46, #63, Kartik)
    - T5 inference and XSum results: nine runs (D-111, D-112, D-114; Sameer)
    - Instructor Review #5 (Oct 19); preliminary presentation and demo walkthrough (PR #60, Oct 20)

- Action Items:

* [x] T1 PR reviewed and merged (PR #34)
* [x] T2 merged (PRs #46, #63)
* [x] T5 XSum fine-tunes and results (D-068, D-114)
* [x] Preliminary presentation and demo (PRs #60, #66)
---

## Date: Week 9 - October 27 2026
- Topics of discussion
    - Headline metric and aggregation approved: MiniCheck, paired per-article gain over T0 with a 95% bootstrap CI (D-115; PR #67)
    - GRPO trainer, T5 inference, paper methodology and preliminary deck merged (PRs #48, #65, #66, #68; Sameer)
    - Tier 2 ASQA dataset code and T0: ALCE data, top-5 passages, 2-shot prompt, 300-token cap, MiniCheck plus exact-match recall; judges validated (D-116 to D-129; PRs #70, #77; Sameer)
    - ASQA T0 results, nine runs (D-130); T5 transfer to CNN/DM and SAMSum, eighteen runs (D-131) (Sameer)
    - T5 trained on ASQA with a citation reward (D-132 to D-141); Qwen2.5-7B fine-tune beats its T0 (D-141) (Sameer)
    - T1 on ASQA: nine runs; Llama gains, Qwen ties, Mistral loses (D-150 to D-153; Sameer)
    - Instructor Review #6 (Oct 25); working session Oct 27 (ground-truth idea)

- Action Items:

* [x] ASQA T0 merged (PR #77, Oct 27)
* [x] T5 ASQA fine-tunes on all three backbones (D-142)
* [ ] 100-sample ground truth to check the judges
---

## Date: Week 10 - November 3 2026
- Topics of discussion
    - T5 on ASQA finished for Llama and Mistral; citation scores rise on all three backbones, exact match flat (D-142; PR #80; Sameer)
    - ASQA T1 merged (PR #79); ASQA analysis merged (PR #83) (Sameer)
    - Tier 3 RAGTruth dataset code, evaluation only and never trained on: QA and Summary tasks, 150 test sources each, released prompt, MiniCheck headline (D-155 to D-169; PR #84; Sameer)
    - Small-model T5 arm added at the instructor's request: Qwen2.5-1.5B gains +0.162 MiniCheck over its own T0 (D-170, D-171; Sameer)
    - T3 debate designed: heterogeneous debaters, Llama-3.1-8B judge chosen on AggreFact-XSum (D-174, D-177, D-178; Sameer)
    - Instructor Review #7 (Nov 1); working session Nov 3 (merge branches, clean the repo, choose a journal)

- Action Items:

* [x] Tier 3 RAGTruth runs (PR #91, Nov 7)
* [x] T3 debate design recorded (D-174 to D-178)
* [ ] Merge all branches and clean the repo
* [ ] Choose a journal and use its LaTeX template
---

## Date: Week 11 - November 10 2026
- Topics of discussion
    - Paper skeleton merged (PR #96); small-model T5 merged (PRs #93, #94); T5 correctness pilot, 2:1:1 reward (D-179; PR #105) (Sameer)
    - T1 on CNN/DM, SAMSum and RAGTruth: 36 runs; Llama gains on all four, Qwen ties, Mistral ties or loses (D-190 to D-193; PRs #101, #107; Sameer)
    - T3 on six datasets: debate never beats its own debaters on MiniCheck, at 7 to 15 times T0's tokens (D-196 to D-198; PR #99; Sameer)
    - Second small family: Llama-3.2-1B; three fine-tunes each for both small models (D-194, D-195, D-199; Sameer)
    - T4 Planner-Executor-Verifier on XSum, CNN/DM, ASQA and SAMSum (D-214 to D-221; PR #109 opened; Siddhant and Kartik)
    - Instructor Review #8 (Nov 8); working session Nov 10: one week behind; T2 and T4 to be checked; all findings into the paper; 1-minute video

- Action Items:

* [x] T3 results with paired intervals (D-198)
* [x] Three fine-tunes per small model (D-199)
* [ ] T2 and T4 checked and merged
* [ ] All findings in the paper
---

## Date: Week 12 - November 17 2026
- Topics of discussion
    - T6 weight editing, asked for by the instructor: Claude Opus 5 edits Llama-3.2-1B's weights directly; framing, Lead-1 and prompt controls; every edit is worse than copying the first sentence (D-200 to D-210; PR #118; Sameer)
    - Claim-by-claim check of T6: Opus and Sonnet labels agree at κ 0.80 on 400 summaries; T5 removes almost only unsupported claims (D-211, D-212; Sameer)
    - T3 RAGTruth and small-model T5 merged (PRs #111, #113); `.dump/` removed (PR #114) (Sameer; reviewed and merged by Kartik)
    - CI on main went red after PR #118; fixed by running CI from a virtual environment (PR #122, Sameer); main green
    - T4 merged (PR #109, Siddhant and Kartik; review fixes in PR #116, Sameer; reviewed and merged by Kartik); T4 ASQA results (D-222, D-223)
    - Journal chosen: Computational Linguistics (MIT Press); paper in its template on PR #120 (Sameer)
    - Instructor Review #9 (Nov 15): technical freeze on Nov 22, no new arms

- Action Items:

* [x] CI green on main (PR #122)
* [x] T4 merged (PRs #109, #116)
* [x] Journal chosen (PR #120 open)
* [ ] Merge PR #120 into main
* [ ] Write D-193 to D-223 into the paper by Nov 22
* [ ] Close or merge #98 and #103; delete merged branches
---

## Date: Week 13 - November 24 2026
- Topics of discussion
    - Technical freeze on Nov 22 reached; no session on Nov 24 (Thanksgiving break)
    - T2 merged with clean re-runs (PR #78), and T2 on ASQA and RAGTruth (D-238, D-239; PRs #133, #134); T2 cost and break-even (D-240; PR #135 open) (Kartik; review and merge Sameer)
    - Heterogeneous T4 and T4 on RAGTruth (D-224 to D-226, D-230 to D-232; PRs #123, #127) (Siddhant and Kartik)
    - Ground truth for the judges merged (D-213; PR #98); inter-annotator check: three of us labelled 75 outputs blind, Fleiss' κ 0.84 where the LLM labelers agree, 0.36 where they disagree (D-235, D-241) (Sameer, Kartik, Siddhant)
    - T5 on RAGTruth (D-236; PR #130); cost and break-even for every topology (D-237; PR #131); ELI5 dropped at the instructor's request (D-233; PR #128) (Sameer)
    - Homogeneous T3: 54 runs, one backbone per debate; never beats T0 (D-242, D-243; PR open) (Sameer)
    - Pooled hypothesis tests H1 to H5a with Holm and Benjamini-Hochberg (D-234, D-244; PR open) (Sameer)
    - Error analysis: FRANK error types of 658 unsupported claims, labelled by Sonnet 4.5 and checked by hand on 60 claims (κ 0.44); training cuts the number of errors, not their kind (D-245, D-246; PR open) (Sameer)
    - Paper updated with every result, the hypothesis tests, the error analysis, Discussion and Conclusion (35 pages; PR open) (Sameer)
    - Repo clean-up after Review #9: 21 old T2 runs removed from `results/` (D-247), README install and run section, `cookbooks/`, `reports/Readme.md` (PR open) (Sameer)
    - Journal template merged (PR #120); progress report Weeks 7 to 12 merged (PR #126)

- Action Items:

* [x] Journal template merged (PR #120)
* [x] #98 merged; duplicate #56 closed
* [x] Every result written into the paper
* [ ] Review and merge the open PRs in order: #135, homogeneous T3, hypothesis tests and error analysis, paper, repo clean-up
* [ ] Move the paper into the journal template by Nov 29
* [ ] Delete merged branches once everything is on main
* [ ] Poster draft by Nov 29; deck and 1-minute video script by Dec 1
---
