# Decision Log — FactAgent-Bench

Append-only. Newest last. See AGENTS.md §12.2 for the rules:

- An entry is **never edited or deleted.** Changing our minds means a *new* entry whose
  `Supersedes:` field names the old one.
- Every entry names the config file that holds the value. Prose in the paper cites the config
  (§11); the config traces back to here.
- **A value sitting in a config with no `D-` entry was never approved by anyone.** That is the
  point of this file.
- Open questions live in `questions_to_ask.md` until they are answered, then arrive here.

This file is the draft of the paper's methods section. Write entries as if a reviewer will read
them, because one will.

---

### D-001 · 2026-09-10 · Backbones are exactly the three named in the proposal

**Decision:**
The three backbones are `Llama-3.1-8B-Instruct`, `Mistral-7B-Instruct-v0.3`, and
`Qwen2.5-7B-Instruct`. No substitutions. `model_registry.csv` is the source of truth for the exact
revisions actually served, and code never hardcodes a model name (AGENTS.md §4.1).

**Reason:**
The proposal commits to these three by name, and a released benchmark whose backbones differ from
its own protocol is the first inconsistency a reviewer finds. The three were chosen as distinct
model families (Meta / Mistral / Alibaba), which is what makes the H3 heterogeneous-vs-homogeneous
contrast a comparison across *families* rather than across checkpoints of one lineage.

**On the feasibility gate:**
The Week 2 GRPO smoke test ran on `Qwen/Qwen3-8B`, which is not on this list. It does **not** need
re-running. Peak memory in GRPO is driven by parameter count and by the rollout group held in
memory, and every model on the list is ≤ 8B — so a gate that passed at 8B passes at 7B. The recorded
figures (13.9 GB peak reserved at a 512-token prompt cap, 22.6 GB at 1080) stand as an upper bound
for all three backbones.

When the numbers are quoted in the paper, they are cited as measured on an 8B model as an upper
bound, not as measured on the trained backbone. That sentence costs nothing and prevents the
objection.

**Source:** proposal §1 and §4 (Week 2); `RL Feasability test/grpo-smoke-test/`
**Approved:** Sameer, 2026-09-10
**Config:** `src/model_registry.csv` (to be created, Week 1–2)
**Supersedes:** —

---

### D-002 · 2026-09-10 · Evaluation sample: 500 documents per dataset, length-stratified, frozen

**Decision:**
For every Tier 1 and Tier 2 dataset, draw **500 documents** once, with a recorded seed, and freeze
them. Specifically:

- **500 per dataset**, stratified into **length terciles by whitespace word count**, equal draws
  from each tercile.
- Terciles are computed **within each dataset**, never pooled across datasets.
- The **same 500 documents** are used by all six topologies (T0–T5) and all three backbones.
- The sample is drawn **once and never resampled.** Seeds 0/1/2 vary generation only, not sampling.
- Source length is recorded per example as an analysis variable, alongside the per-backbone token
  count.

**Reason:**

*Why 500:* it sits at the top of the precedent band for XSum factuality work — Maynez et al. used
500 documents, FRANK used 250, Roit et al. used 100 for human evaluation. It is also close to the
ceiling our compute supports: the Tier 1 sweep is 6 topologies × 3 backbones × 3 datasets × 3 seeds
× 500, and T3 costs roughly ten times T0's calls per example. If Week 2's measured throughput says
500 does not fit, N is reduced by a superseding entry carrying the measured number — not by a quiet
config edit.

*Why the same documents everywhere:* it makes every topology comparison **paired**. Comparing T0 to
T3 article-by-article cancels out document difficulty, which gives materially more statistical power
per example than two independent samples would. Different samples per condition would be strictly
worse and would need a larger N for the same power.

*Why stratify by length at all:* a purely random draw follows the natural distribution, and the long
tail is rare enough that we could end up with a dozen long documents — too few to say anything
about. Stratification guarantees ~167 per bucket, which is what makes "does agentic critique help
more on long inputs?" an answerable question rather than a footnote. It also feeds Week 13's
regression directly.

*Why word count and not tokens:* Llama, Mistral and Qwen have different tokenizers, so the same
article is a different token count in each. Stratifying on tokens would produce a
backbone-specific sample, which would break the paired design and confound H2 (backbone dependence)
with sample differences. Word count is tokenizer-independent, so the sample is identical across all
three. Per-backbone token counts are still recorded separately for the cost analysis.

*Why terciles and not fixed thresholds:* the boundaries come from the measured distribution, so
there is no invented number to defend. They are reported in the paper as measured word counts.

*Why per-dataset and not pooled:* CNN/DailyMail articles are much longer than XSum's. Pooled
terciles would make "short" mean XSum and "long" mean CNN/DM, turning length into a proxy for
dataset. Per-dataset terciles keep "long XSum" and "long CNN/DM" as distinct, populated cells.

**Considered and rejected:** stratifying by abstractiveness (novel n-gram ratio), which is arguably
closer to the true hallucination driver. Rejected because the three Tier 1 datasets already span
that axis *between* datasets — XSum is highly abstractive by construction, CNN/DM more extractive,
SAMSum a different register. Length is the better *within*-dataset stratifier and doubles as the
compute variable.

**Source:** proposal §2 ("Fix a stratified evaluation sample per (task, tier) … with a documented
random seed"); Maynez et al. XSum hallucination annotations (500 docs); FRANK (250); Roit et al.
2023 §3.6 (100 for human eval)
**Approved:** Sameer, 2026-09-10
**Config:** `src/configs/data/tier1_*.yaml` (to be created)
**Supersedes:** —

---

### D-003 · 2026-09-10 · Core infrastructure parameters

**Decision:**

| Parameter | Value |
| --- | --- |
| `run.seed` | `0` per run; the reporting protocol is seeds 0, 1, 2 |
| `run.owner` | **required, no default**, validated against `known_owners` |
| `run.known_owners` | `(sameer, kartik, siddhanth)` |
| `run.output_root` | `runs` |
| `logging.console_level` | `INFO` |
| `logging.file_level` | `DEBUG` |
| `logging.flush_metrics_every` | `1` |
| `seeding.deterministic` | `false` |

**Reason:**

*Seeds 0/1/2:* AGENTS.md §3 requires at least three seeds reported as mean and standard
deviation, but names no values. 0/1/2 is obvious and repeatable, and nobody has to wonder later
where a number like 1337 came from.

*`owner` required with no default:* an unattributed run must be impossible to start. Loading
`base.yaml` on its own raises, which is deliberate. Validating against a fixed list means a typo or
an agent-invented value fails loudly rather than being silently recorded as provenance — the
weakness identified while drafting Q-003.

*`file_level` more verbose than `console_level`:* `run.log` is the forensic record for a job that
failed unattended overnight; the console is for a human watching. Different audiences, different
levels.

*`flush_metrics_every = 1`:* a buffered writer loses the tail of exactly the runs whose evidence
matters most — the ones killed by OOM. AGENTS.md §6 makes OOM a recorded outcome, which only works
if the records survive it. The cost is one flush per example, negligible next to a model call.

*`deterministic = false`:* pending Q-002. It does nothing for vLLM-served inference, which runs in
a separate process, and may raise rather than merely slow down on 4-bit QLoRA kernels.

**Not made config fields, deliberately:** the `run_id` format (AGENTS.md §3 says "nothing else", so
it is a module constant) and any `allow_dirty` flag (§3 marks a dirty run and forbids citing it —
it never refuses to run, so there is nothing to configure).

**Source:** AGENTS.md §3, §6, §12.1; questions_to_ask.md Q-002, Q-003
**Approved:** Sameer, 2026-09-10
**Config:** `src/configs/base.yaml`
**Supersedes:** —

---

### D-004 · 2026-09-10 · VRAM is recorded in GiB, and the keys say `gib`

**Decision:**
Every VRAM figure the run contract writes is in **GiB** — bytes divided by `1024**3` — and the keys
that carry it are named accordingly:

| Old key | New key | Written to |
| --- | --- | --- |
| `gpu.total_vram_gb` | `gpu.total_vram_gib` | `manifest.json` |
| `peak_vram_gb` | `peak_vram_gib` | `summary.json` |

The arithmetic does not change; only the label does. Paper prose that quotes peak VRAM writes
"GiB", and may give the vendor's decimal figure alongside it when naming the card.

**Reason:**

*Why the rename was needed:* the code already divided by `1024**3`, which is GiB, while the key said
`gb`. On this A10G that produces `total_vram_gib: 22.49` against a vendor spec sheet that says
24 GB. A reader who takes the key at its word concludes the card is smaller than it is. AGENTS.md
§11 makes peak VRAM a mandatory reported figure for every condition, so the label is not internal
bookkeeping — it lands in the paper.

*Why GiB rather than switching the arithmetic to decimal GB:* every other memory number this
project compares against is binary. `nvidia-smi` reports MiB — it is the same command this module
already shells out to for the driver version — and `torch.cuda.max_memory_reserved()` returns bytes
that the QLoRA and vLLM literature conventionally divides by `1024**3`. Reporting decimal GB would
make our peak-VRAM figures silently non-comparable with the 24 GB budget named in AGENTS.md §12.1
and with the feasibility-gate measurements, which is a worse failure than an unfamiliar suffix.

*Why now:* `runs/` does not exist yet, so no run has written either key. AGENTS.md §4.5 fixes result
keys permanently once a run has used them, and the same reasoning applies to the manifest and
summary contract in §3. This rename is free today and would cost a migration of every stored run
later.

**Not a config field, deliberately:** the unit is a property of the reproducibility contract in
AGENTS.md §3, not an experimental parameter. Making it configurable would let two runs report
`peak_vram` in different units under the same key, which is the exact ambiguity this entry closes.

**Source:** AGENTS.md §3 (manifest and summary contract), §4.5 (keys are stable once used), §11
(cost accounting is mandatory); `nvidia-smi` on the project A10G reports `23028 MiB` total
**Approved:** Sameer, 2026-09-10
**Config:** none — the values are produced by `gpu_info()` and `_peak_vram_gib()` in
`src/component/factagent_bench/run.py`
**Supersedes:** —

---

### D-005 · 2026-09-10 · Tier 1 XSum filtering: a minimum word count, and no maximum

**Decision:**

| Parameter | Value |
| --- | --- |
| `data.min_source_words` | `20` |
| `data.max_source_words` | `null` — no upper bound is applied |
| `data.sample_seed` | `123` |

Documents longer than the serving context budget are **truncated at generation time, not excluded
at load time**, and the truncated text becomes that example's `evidence`. Source word count and a
`truncated` flag are recorded per example. The `max_source_words` field exists in the config and is
left unset, so an upper bound can be introduced later by a superseding entry without a schema
change.

**Reason:**

*Why no maximum — the literature does not support one.* Both papers this project cites for its XSum
protocol were checked directly for a truncation or maximum-length policy, and neither states one:

- **Maynez et al. 2020** — the precedent D-002 cites for N = 500 — says "We randomly sampled 500
  articles from the test set to facilitate our study." The draw was purely random with **no length
  filtering of any kind**, and the paper states no input truncation or token limit, deferring model
  hyperparameters to the original model papers.
- **Roit et al. 2023** states no maximum input length, no truncation policy and no sequence-length
  limit for XSum anywhere in its experimental setup or appendix. The only length figure reported is
  *observed* output length (~17–21 tokens), which is a measurement, not an enforced cap.

D-002 already departs from Maynez once, by stratifying rather than sampling purely at random, and
argues that departure on its own merits. Adding a maximum-length filter would be a *second*
departure with nothing to cite behind it, and it would remove the longest documents — the cases the
length-stratification exists to study. An uncited exclusion of the hardest 8% of the benchmark is
exactly the methodological choice a reviewer challenges first.

*Why truncation instead.* `types.py` already fixes the rule: "When a source is truncated to fit a
context window, `evidence` must be the truncated text the model actually saw — scoring faithfulness
against text the model was never shown measures nothing." Truncation is therefore already the
project's sanctioned mechanism for the context budget, and it keeps the sample comparable to
Maynez's while filtering would not.

*Why `min_source_words = 20` — measured, and free.* Computed on the XSum test split (11,334 rows) on
2026-09-10: exactly **1 document is empty**, 4 are ≤ 10 words, and 18 are ≤ 20 words. A minimum of
20 removes 14 rows, retains 99.9% of the split, and leaves the tercile boundaries **completely
unchanged at 217 / 409 words** — verified before and after. It deletes the degenerate rows at no
cost to the distribution.

*Why `sample_seed` is a separate field from `run.seed`.* D-002 requires the evaluation sample to be
drawn once and frozen, and states that seeds 0/1/2 "vary generation only, not sampling." These are
two independent random processes and sharing a field would let them couple. If the sample seed ever
tracked `run.seed`, seeds 1 and 2 would silently evaluate *different documents*, and every paired
topology comparison in the paper would be invalid while still looking correct. `123` is arbitrary as
a value; its only requirement is not being 0, 1 or 2, so the two roles can never be confused by
eye.

**Ordering this implies:** filter → compute terciles → draw the stratified sample. Terciles are
computed on the distribution that survives filtering, or the boundaries describe data that was
excluded.

**Known risk, accepted and recorded:** 8.4% of XSum test documents exceed 800 words (measured,
2026-09-10). For those, the model sees a prefix while the reference summary was written from the
whole article, so the reference may contain facts absent from the evidence and the example will
score as unfaithful for a reason unrelated to the topology. This is why `truncated` is recorded per
example: Week 13 reports factuality with and without those rows rather than the effect going
unmeasured. Deleting the rows instead would have hidden the same problem and cost the long tercile.

**Source:** Maynez et al. 2020, *On Faithfulness and Factuality in Abstractive Summarization*
(https://aclanthology.org/2020.acl-main.173/), §4; Roit et al. 2023
(https://aclanthology.org/2023.acl-long.344.pdf), experimental setup and Appendix A — both read
directly on 2026-09-10 and checked for a length policy; D-002; `types.py` `Example` docstring;
XSum test-split distribution measured 2026-09-10
**Approved:** Sameer, 2026-09-10
**Config:** `src/configs/data/tier1_xsum.yaml` (to be created)
**Supersedes:** —

---

### D-006 · 2026-09-11 · The evaluation sample is frozen as explicit IDs, not re-derived from a seed

**Decision:**

The frozen evaluation sample is stored as an **explicit, ordered list of 500 example IDs** in
config, not as a seed that is re-drawn at load time. Two separate operations:

| Operation | What it does | When it runs |
| --- | --- | --- |
| `DatasetAdapter.draw_sample_ids()` | draws 500 IDs from the filtered, id-sorted pool using `data.sample_seed`, and returns them | **once**, by hand, at freeze time |
| `DatasetAdapter.build()` | replays a given ID list in its recorded order | every run |

`build()` **refuses to run** while `data.sample_ids` is `None`, and `draw_sample_ids()` refuses to
redraw once IDs are frozen. Neither ever silently substitutes a document. The upstream dataset
revision is pinned alongside the IDs in `data.hf_revision` — as a 40-character commit SHA, format-
validated at config load, so a mutable tag such as `main` cannot be recorded in its place.

**Reason:**

*Why a seed alone is not enough.* A seed reproduces a draw only if the input to that draw is
unchanged. `load_dataset` returns whatever the upstream repository currently holds, so if the
dataset is re-uploaded with rows in a different order, or rows are added or removed, seed `123`
silently selects a **different 500 documents**. Nothing errors, the config still reads `123`, and
the paper's paired comparisons would rest on a sample nobody could reconstruct. Recording the IDs
converts that silent substitution into a loud failure: `build()` raises with the specific missing
IDs listed.

*Why this matters more here than in most projects.* D-002 makes the identical 500 documents across
all six topologies and all three backbones the basis of the paired design — that pairing is what
buys statistical power per example. A sample that quietly drifts between one topology's run and
another's would invalidate every comparison in the paper while every individual run still looked
correct.

*Why the IDs are also a defence against our own config changes.* If `min_source_words` is later
raised, some frozen IDs fall out of the filtered pool and `build()` refuses rather than returning
a short sample. The frozen list therefore pins the *filter* as well as the draw.

*Why the pool is sorted by `id` before drawing.* Upstream row order is not part of the contract, so
sorting makes the draw depend only on the set of surviving rows and the seed — not on how the rows
happened to arrive.

*Why sampling uses a private RNG.* `seeding.make_sampling_rng()` returns a fresh `random.Random`
rather than touching the global generators that `set_seed()` controls. The sampling stream and the
generation stream are therefore incapable of coupling, which is the structural version of the
separation D-002 requires in prose.

**Redistribution:** the committed artifact is the **ID list only**, never the article text. XSum's
HuggingFace dataset card states its license as `"unknown"`, and the original release distributes a
scraper rather than the BBC article text. 500 IDs plus a pinned revision reproduce the sample
exactly without redistributing anything (3.9 KB of IDs against 1.10 MB of article text — the choice
is about provenance, not size). Any local materialization of the rows is a git-ignored cache.

**Considered and rejected:** storing the 500 documents as a CSV or parquet file in the repository.
It would make the benchmark runnable offline and immune to upstream removal, which is genuinely
attractive, but it redistributes news text under an unstated license in a repository intended for
public release. The pinned revision already guarantees the exact bytes.

**Source:** D-002 (frozen, paired evaluation sample); AGENTS.md §3 (a run must be reproducible from
its recorded config alone); XSum dataset card license field, checked 2026-09-11; sizes measured
2026-09-11
**Approved:** Sameer, 2026-09-11
**Config:** `src/configs/data/tier1_xsum.yaml`, with the ID list in
`src/configs/data/tier1_xsum_sample.yaml`
**Supersedes:** —

---

### D-007 · 2026-09-12 · Sampling temperature 0.7, in one decoding config shared by T0–T5

**Decision:**
Generation uses **temperature 0.7**, set once in a single decoding config that every topology
reads — T0 through T5. T0 is therefore **sampled, not greedy**, and is reported at seeds 0/1/2 like
every other condition. This resolves Q-001 as its Option B. Approved "for now": it changes only by
a superseding entry.

**Reason:**

*Why sampled rather than greedy.* Two commitments already made rule greedy T0 out:

1. AGENTS.md §3 requires every reported result to be ≥ 3 seeds, mean ± std. Under greedy decoding
   the same prompt and model produce byte-identical output on every seed, so T0 would cost three
   runs and report std = 0 — the only condition in the benchmark with no error bar, turning every
   "T1 beats T0 by X" into a comparison against a point estimate.
2. Homogeneous T3 cannot run greedy: three debaters sharing one backbone and prompt would emit
   identical text, leaving nothing to debate. If T0 were greedy while T3 sampled, the conditions
   would differ in decoding strategy as well as topology, and H1 — whether factuality rises with
   topology sophistication — would be confounded. Decoding is held constant instead.

*Why 0.7.* It is the only decoding temperature stated by any topology paper this project cites.
Madaan et al. 2023 (Self-Refine), §3.1: "We use greedy decoding with a temperature of 0.7 for all
setups." That sentence is self-contradictory — greedy decoding and temperature 0.7 are mutually
exclusive — so the operative value is cited as **temperature 0.7** and their wording is not
repeated. Du et al. 2023 (debate) states no temperature at all. Both papers use frontier models
only, so 0.7 is a deliberate choice anchored to the one available precedent, and is described as
such — never as "the value from the literature".

**Not decided here:** `top_p` and the maximum completion length. Self-Refine states neither (paper
re-checked 2026-09-12 for both), so they are proposed separately with their own sources.

**Source:** questions_to_ask.md Q-001; Madaan et al. 2023, *Self-Refine*, §3.1 (arXiv 2303.17651),
read 2026-09-10 and re-checked 2026-09-12; Du et al. 2023 (arXiv 2305.14325); AGENTS.md §3
**Approved:** Sameer, 2026-09-12
**Config:** `src/configs/base.yaml`, `sampling.temperature` (to be created with `serving/`)
**Supersedes:** —

---

### D-008 · 2026-09-12 · Serve through vLLM 0.27.1's built-in bitsandbytes path (NF4 + double quant)

**Decision:**
All backbones are served by **vLLM 0.27.1** with **bitsandbytes 0.50.2**, quantized in flight to
4-bit **NF4 with double quantization** when the BF16 checkpoint loads. This is the Q-006 choice of
one quantizer for serving and QLoRA training, implemented on the vLLM release that still ships
bitsandbytes in-tree. **Provisional:** Q-006 still requires Dr. Jafari's confirmation.

**Reason:**

*vLLM no longer ships bitsandbytes.* Commit `073c510c91` (PR #43529, "[Migration] Migrate
bitsandbytes support to OOT plugin", merged 2026-08-09) moved it to `vllm-bnb-plugin`. Checked on
2026-09-12: the vLLM 0.29.0 wheel registers 30 quantization methods and `bitsandbytes` is not among
them; `vllm/model_executor/layers/quantization/bitsandbytes.py` exists at tag `v0.27.1` and not at
`v0.28.0`. So 0.27.1 is the last release with the path Q-006 assumed.

*It really is NF4 with double quantization.* The in-flight loader calls
`quantize_4bit(..., compress_statistics=True, quant_type="nf4")` — `compress_statistics` is
bitsandbytes' name for double quantization (v0.27.1 `bitsandbytes_loader.py`, lines 435–436). The
`fp4` / no-double-quant defaults visible in its `BitsAndBytesConfig` class apply only when reading
an already-quantized checkpoint that omits those keys; in the plugin, whose loader has the identical
call, the surrounding code was read in full and confirms the split between the pre-quantized and the
in-flight (`_unquantized_generator`) paths. NF4 with double quantization is the format Dettmers et
al. 2023 show recovering 16-bit LoRA quality (their Table 2), and the one QLoRA training uses.

*Why 0.27.1 and not vLLM 0.29.0 with the plugin.* The plugin is at v0.0.3 (released 2026-08-24),
declares `vllm` with no version bound, builds its releases on Python 3.12, and its latest commit
exists only to follow a method renamed on vLLM main. vLLM 0.29.0 was released 2026-09-09 — after
the plugin's last release — so that pairing is untested. A static check found all 24 `vllm` names
the plugin imports still resolve in the 0.29.0 wheel; that is necessary, not sufficient. For a
baseline other work depends on, the configuration vLLM itself released and tested was preferred.
Every release from 0.27.1 to 0.29.0 pins the same torch (D-009), so the choice costs nothing there.

**Not yet verified at runtime:** loading a backbone through this path on the A10G. Minimum compute
capability in the source is 7.0 (v0.27.1 `bitsandbytes.py`, `get_min_capability`); the A10G is 8.6.

**Source:** Q-006; vLLM PR #43529 and commit `073c510c91`; vLLM 0.29.0 wheel and `v0.27.1` /
`v0.28.0` tags, inspected 2026-09-12; `vllm-bnb-plugin` repository and PyPI metadata, 2026-09-12;
Dettmers et al. 2023 (arXiv 2305.14314), Table 2
**Approved:** Sameer, 2026-09-12 (provisional pending Dr. Jafari)
**Config:** `requirements.txt`; serving config under `src/configs/` (to be created with `serving/`)
**Supersedes:** —

---

### D-009 · 2026-09-12 · torch 2.14.0 → 2.13.0, one environment for serving and training

**Decision:**
The project venv moves to **torch 2.13.0** and **numpy 2.4.6**, and vLLM is installed into the same
environment rather than a separate one. `requirements.txt` is re-pinned accordingly.

**Reason:**
Every vLLM release from 0.27.1 through 0.29.0 declares `torch==2.13.0` exactly (PyPI metadata,
checked 2026-09-12); no release supports 2.14. Installing vLLM 0.27.1 therefore changed, measured
from a before/after `pip freeze`: torch 2.14.0 → 2.13.0, numpy 2.5.3 → 2.4.6, nvidia-cudnn-cu13
9.24.0.43 → 9.20.0.48, nvidia-nccl-cu13 2.30.7 → 2.29.7, triton 3.8.0 → 3.7.1, setuptools
84.0.0 → 80.10.2, and added 141 packages. torch 2.13.0 is still the CUDA 13.0 build
(`2.13.0+cu130`), which the instance driver supports.

One environment was chosen over a separate server venv because it keeps a single torch and
bitsandbytes build under both serving and QLoRA training — the same reasoning Q-006 applies to the
quantizer. The trade-off: vLLM's exact pin now dictates the torch the training stack runs on, and
any future vLLM upgrade moves torch with it.

**Verified after the change:** 183 tests pass, ruff and black clean, `gpu_info()` reports the A10G
available, and the manifest records torch 2.13.0, vLLM 0.27.1, bitsandbytes 0.50.2. No benchmark
run existed before the change, so no evidence was produced under the old versions.

**Source:** vLLM 0.27.1 / 0.28.0 / 0.29.0 PyPI metadata; pip freeze before and after, 2026-09-12
**Approved:** Sameer, 2026-09-12
**Config:** `requirements.txt`
**Supersedes:** —

---

### D-010 · 2026-09-12 · Qwen2.5-7B-Instruct is the backbone for the first T0 pilot

**Decision:**
The first T0 run — the pilot for the 2026-09-15 advisor meeting — uses
**`Qwen/Qwen2.5-7B-Instruct`** pinned at revision `a09a35458c702b33eeacc393d103063234e8bc28`.
This selects a backbone for one pilot only: D-001 is unchanged, all three backbones remain in scope,
and the deep-track backbone is still chosen from the Week 2 sanity checks.

**Reason:**
Of D-001's three backbones, the HuggingFace API reports `Llama-3.1-8B-Instruct` as gated
(`"manual"`) and the other two as open. Agents never handle HF tokens (AGENTS.md §12.7), so a
Llama pilot waits on Sameer authenticating. Between the two open models, Qwen2.5-7B-Instruct is the
smaller download — 14.19 GiB of safetensors against 27.0 GiB in the Mistral-7B-Instruct-v0.3
repository — and ships a `chat_template` in `tokenizer_config.json`, which vLLM's chat endpoint
requires. Downloaded 2026-09-12 to the local HF cache at the pinned revision.

The pilot is a single-backbone, single-seed capacity run and is labelled as such (AGENTS.md §3); it
is not a reported result.

**Source:** HuggingFace model API (`gated`, `sha`, safetensors sizes), 2026-09-12; D-001
**Approved:** Sameer, 2026-09-12
**Config:** `src/model_registry.csv` (to be created with `serving/`)
**Supersedes:** —

---

### D-011 · 2026-09-12 · Sampling uses each backbone's own shipped defaults

**Decision:**
Every sampling setting — temperature, top-p, top-k, min-p, repetition penalty — comes from **each
backbone's own `generation_config.json`** at its pinned revision. The serving client sends none of
them; vLLM runs with its default `--generation-config auto`, which applies the model's file to any
parameter a request leaves unset. Only the per-request `seed` and `max_tokens` (D-012) are sent.
This supersedes D-007's single shared decoding config at temperature 0.7.

**Reason:**
The project studies multi-agent topologies on these models **as they ship**, not how decoding
settings change their outputs. Holding every backbone to one hand-picked configuration would make
each model something other than what a practitioner downloading it actually runs, and would make
decoding a project-chosen variable rather than a property of the model.

*What D-007 was protecting still holds.* D-007's first concern was that topology comparisons must
not be confounded by decoding. Under this decision every topology on a given backbone uses that
backbone's defaults, so T0-versus-T1–T5 comparisons — H1 and H5 — still hold decoding constant.
D-007's second concern was that sampling is required for seed variance and for homogeneous debate;
both backbones whose defaults could be checked sample rather than decode greedily (below).

*What changes, and must be stated in the paper.* Decoding now differs **across** backbones by the
vendor's choice, so backbone comparisons (H2) and heterogeneous ensembles (H3) compare models
including their shipped decoding behaviour. That is the intended reading under this decision, not a
confound to correct.

**Effective defaults, read from the pinned files (2026-09-12):**

| Backbone | Shipped sampling settings | What vLLM applies |
| --- | --- | --- |
| Qwen2.5-7B-Instruct @ `a09a354` | `temperature` 0.7, `top_p` 0.8, `top_k` 20, `repetition_penalty` 1.05, `do_sample` true | those values |
| Mistral-7B-Instruct-v0.3 @ `c170c70` | none — the file holds only token IDs | vLLM's neutral defaults: `temperature` 1.0, `top_p` 1.0, `top_k` 0 (off), `min_p` 0.0, `repetition_penalty` 1.0 |
| Llama-3.1-8B-Instruct @ `0e9e39f` | **unverified** — the repository is gated | to be read once Sameer authenticates |

Mistral's row is vLLM's fallback rather than a vendor choice, and is described that way. The
effective values for every backbone are recorded in `model_registry.csv` so every run's decoding is
reconstructible from its recorded revision.

**Source:** vLLM 0.27.1 source — `ModelConfig.generation_config` default `"auto"` and
`get_diff_sampling_param` (`config/model.py`), `ChatCompletionRequest.to_sampling_params` and
`_DEFAULT_SAMPLING_PARAMS` (`entrypoints/openai/chat_completion/protocol.py`); the pinned
`generation_config.json` files; D-007
**Approved:** Sameer, 2026-09-12
**Config:** `src/model_registry.csv` (to be created with `serving/`); no sampling fields in
`src/configs/`, by design
**Supersedes:** D-007

---

### D-012 · 2026-09-12 · Maximum completion length: 256 tokens

**Decision:**
Every generation request sets `max_tokens` to **256**, for every topology and backbone. Every
response's `finish_reason` is recorded, and the share of outputs stopped by the cap
(`finish_reason == "length"`) is reported for every run.

**Reason:**
*A cap is required.* vLLM's chat endpoint has no default: with `max_tokens` unset it generates until
the model stops or the context fills (`get_max_tokens`, `entrypoints/serve/utils/api_utils.py`) —
about 2,400 tokens for a median prompt under D-013's context length. An unbounded rambling output
inflates token cost, which is a reported result (H4).

*The only published value is the XSum paper's.* Narayan et al. 2018, "Model Parameters and
Optimization": "the length of the summary limited to 90 tokens" — lowercased *word* tokens, for the
models they trained. No other paper this project cites states a completion cap: Roit et al. 2023,
Maynez et al. 2020, Madaan et al. 2023 and Du et al. 2023 were each checked.

*Why 256 rather than their 90.* A trained summarizer learns to stop short; an instruct model can
overrun, and a tight cap would cut a sentence mid-way and score the fragment as a poor summary.
Measured on the frozen 500 with Qwen's tokenizer, reference summaries run median 26, p99 42, maximum
57 tokens, at 1.26 tokens per word. Narayan's 90 words is therefore about 113 Qwen tokens, and 256
tokens is about 200 words: the cap is **looser** than the source's, never stricter, and 4.5× the
longest reference.

*Why the exact number matters little.* A cap changes no output it does not reach: generation stops
at the model's end-of-sequence token, and sampling a token does not depend on the cap. The reported
`"length"` share is what makes the value defensible — if it is non-zero, the cap is binding and is
raised by a superseding entry.

**Source:** Narayan et al. 2018 (arXiv 1808.08745), "Model Parameters and Optimization"; Roit et
al. 2023; Maynez et al. 2020; Madaan et al. 2023; Du et al. 2023; vLLM 0.27.1 source; token counts
measured on the frozen XSum sample 2026-09-12
**Approved:** Sameer, 2026-09-12
**Config:** `src/configs/base.yaml`, `sampling.max_tokens` (to be created with `serving/`)
**Supersedes:** —

---

### D-013 · 2026-09-12 · Serving context length for Qwen2.5-7B-Instruct: 2,809 tokens

**Decision:**
vLLM serves Qwen2.5-7B-Instruct with `max_model_len` **2,809**. GPU memory utilization is **not
set**, so vLLM 0.27.1's default of 0.92 applies (`CacheConfig`, `config/cache.py`).

**Reason:**
The context must hold the longest prompt plus the completion cap, or that example fails. Measured
on all 500 frozen XSum documents with Qwen's tokenizer and its own chat template applied (default
system message included, per D-011's use of shipped templates): prompt tokens median 424, p99 1,724,
maximum **2,553**, under the "in one sentence" wording. 2,553 + 256 (D-012) = 2,809, so **no frozen
document is truncated**. The model supports 32,768 positions (`max_position_embeddings`), so this is
well inside its range. A larger value would reserve KV-cache capacity no request uses.

The figure is specific to Qwen's tokenizer and template. Each other backbone gets its own measured
value before it is served.

**Source:** token counts measured 2026-09-12; D-012; Qwen2.5-7B-Instruct `config.json` at `a09a354`
**Approved:** Sameer, 2026-09-12
**Config:** `src/model_registry.csv` (to be created with `serving/`)
**Supersedes:** —

---

### D-014 · 2026-09-12 · Serving client, backbone check command, timeouts and secrets

**Decision:**

| Item | Value |
| --- | --- |
| `serving.request_timeout_s` | `120` |
| `serving.startup_timeout_s` | `600` |
| HTTP client | Python standard library (`urllib.request`); no new dependency |
| Backbone check | `python3 src/check_backbone.py --backbone <name>`, names from `model_registry.csv`: `qwen2.5-7b-instruct`, `mistral-7b-instruct-v0.3`, `llama-3.1-8b-instruct` |
| Secrets | `.env` at the repository root, git-ignored (`.gitignore:151`), file mode 600, holding `HF_TOKEN` and `FACTAGENT_VLLM_URL` |

**Reason:**

*Request timeout, 120 s.* The smoke request on 2026-09-12 (one XSum article: 283 prompt tokens, 56
completion tokens) took 1.31 s cold and 0.76 s warm. A timed-out call is recorded as a failure and
is never retried silently, so the value only decides when a stuck call is abandoned. Set too low,
slow but valid calls under concurrent load would be recorded as failures. No paper gives a value;
this is a deliberate default with that trade-off.

*Startup timeout, 600 s.* The server became ready after 150 s, measured on the second start — after
a crashed first attempt had already created vLLM's compile-cache directory — so a start with an
empty cache, or a larger backbone, may be slower. 600 s is four times the measurement. Set too low,
it aborts a healthy startup; set too high, it only delays reporting a server that has hung.

*Standard library, not a new dependency.* One JSON POST with a timeout is a few lines of
`urllib.request`, and AGENTS.md §9 rules out a library for that. Tests substitute the transport, so
the suite still needs no network.

*Secrets never appear on a command line.* Process arguments are visible to every user of the
machine through `ps`, so the token reaches vLLM only through the environment the server inherits.
The `.env` loader reports variable names and never values, and error messages name the line rather
than its contents. `.env` holds secrets and the endpoint URL only — never an experimental parameter.

*The check prompt is a connectivity probe, not a benchmark prompt.* `check_backbone.py` sends one
short fixed message to confirm the server loads the backbone and returns text, token counts and a
finish reason. Its output is never scored, so its wording is not part of the T0 prompt decision.

**Source:** smoke test logs 2026-09-12 (a check, not a run: no `runs/` directory written); AGENTS.md
§2, §9, §12.7
**Approved:** Sameer, 2026-09-12
**Config:** `src/configs/base.yaml` (`serving.*`); `src/model_registry.csv`; `.env`
**Supersedes:** —

---

### D-015 · 2026-09-12 · Llama-3.1-8B-Instruct access verified; its shipped defaults recorded

**Decision:**
Completes the row D-011 left unverified. Gated access to `meta-llama/Llama-3.1-8B-Instruct` works
with Sameer's token: `config.json`, `generation_config.json` and `tokenizer_config.json` downloaded
at the pinned revision `0e9e39f249a16976918f6564b8830bc894c89659`. The token was read from `.env`
into the environment of the checking process only and was never displayed. The weights were not
downloaded.

| Setting | Value | Origin |
| --- | --- | --- |
| `temperature` | 0.6 | model `generation_config.json` |
| `top_p` | 0.9 | model `generation_config.json` |
| `do_sample` | true | model `generation_config.json` |
| `top_k`, `min_p`, `repetition_penalty` | 0, 0.0, 1.0 | absent from the file, so vLLM's neutral defaults apply |

The model samples by default, so D-011's requirement that every backbone samples rather than decodes
greedily holds for all three. `max_position_embeddings` is 131,072. Its chat template is present and
contains the text "Cutting Knowledge Date" — backbone-specific system text used unchanged under
D-011; the exact rendered prompt is examined when its context length is measured.

**Not yet done:** Llama's `max_model_len` (D-013's rule — longest prompt with this backbone's own
tokenizer and template, plus 256), which waits on the approved T0 prompt wording.

**Source:** HuggingFace downloads at the pinned revision, 2026-09-12; D-011; D-013
**Approved:** Sameer, 2026-09-12
**Config:** `src/model_registry.csv`
**Supersedes:** —

---

### D-016 · 2026-09-12 · XSum prompt: "Summarize the following article in one sentence:"

**Decision:**
For XSum, the generation step sends each article as **one user message**: the line
`Summarize the following article in one sentence:`, a blank line, then the article text. No system
message and no examples: T0 is the zero-shot baseline, and each backbone's own chat template wraps
the message unchanged (D-011). The wording is identical for every topology's generation step and
every backbone on XSum. It is a versioned template owned by the Generator role module, and its
version is recorded in each run's manifest.

The wording is XSum's, not a universal prompt: CNN/DailyMail, SAMSum and the Tier 2 datasets each
get an instruction matching their own reference format when their loaders arrive.

**Reason:**
XSum is defined as single-sentence summarization. Narayan et al. 2018, abstract: "The idea is to
create a short, one-sentence news summary answering the question 'What is the article about?'";
§2: "Our extreme summarization dataset (which we call XSum) consists of BBC articles and
accompanying single sentence summaries", with an average of 1.00 sentences per summary (Table 1).
Without the instruction an instruct model writes a multi-sentence summary, and output length then
confounds every measurement against the one-sentence references: ROUGE-L and BERTScore against
roughly 21-word references, the number of claims that factuality metrics check, completion token
cost (H4), and how often D-012's cap binds. The phrase costs 3 tokens of prompt (measured with Qwen's
tokenizer on the frozen sample).

The prompt is kept deliberately minimal — no persona, no formatting rules, no examples — because T0
measures the backbone, not prompt engineering. The proposal describes XSum as single-sentence but
specifies no prompt, so the wording is this entry's, anchored to the dataset paper.

**Source:** Narayan et al. 2018 (arXiv 1808.08745), abstract and §2 with Table 1; proposal §2;
prompt-token cost measured 2026-09-12; D-011; D-012
**Approved:** Sameer, 2026-09-12
**Config:** Generator prompt template in `agents/` (to be created), versioned in the run manifest
**Supersedes:** —

---

### D-017 · 2026-09-12 · Serving context lengths: Mistral-7B-Instruct-v0.3 3,189, Llama-3.1-8B-Instruct 2,738

**Decision:**
`model_registry.csv` records `max_model_len` **3,189** for Mistral-7B-Instruct-v0.3 and **2,738**
for Llama-3.1-8B-Instruct, by D-013's rule: the longest prompt among the frozen 500 XSum documents
under D-016's wording, counted with that backbone's own tokenizer and chat template, plus D-012's
256-token cap.

**Measured 2026-09-12** (prompt tokens, chat template applied):

| Backbone | median | p99 | max | context (max + 256) | model's position limit |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | 424 | 1,724 | 2,553 | 2,809 — D-013, re-confirmed | 32,768 |
| Mistral-7B-Instruct-v0.3 | 453 | 1,947 | 2,933 | **3,189** | 32,768 |
| Llama-3.1-8B-Instruct | 426 | 1,725 | 2,482 | **2,738** | 131,072 |

No frozen document is truncated for any backbone.

**Reason:**
*Mistral is counted two ways.* Its repository ships both a HuggingFace tokenizer (`tokenizer.json`)
and Mistral's own format (`params.json`, `tokenizer.model.v3`), and vLLM's default
`tokenizer_mode="auto"` can resolve to the latter (`vllm/tokenizers/registry.py`,
`resolve_tokenizer_args`). Counting with the HuggingFace chat template and with `mistral_common`
1.11.7's `encode_chat_completion` gave identical distributions — median 453, p99 1,947, maximum
2,933 — so the value holds whichever tokenizer vLLM selects.

*Llama's count includes its template's own system text.* The template renders a system block
reading "Cutting Knowledge Date: December 2023 / Today Date: 26 Jul 2024" ahead of the user message;
it is part of every prompt under D-011 and is counted.

**Not yet verified at runtime:** neither backbone has been served. Their weights are not downloaded
(about 14.96 GiB for Llama; Mistral's repository holds 27.0 GiB of safetensors, including a
consolidated copy of the same weights).

**Source:** token counts measured 2026-09-12 with each backbone's tokenizer at its pinned revision;
`config.json` at those revisions; D-012, D-013, D-016
**Approved:** Sameer, 2026-09-12 — values measured under the D-013 rule he approved
**Config:** `src/model_registry.csv`
**Supersedes:** —

---

### D-018 · 2026-09-12 · SummaC-ZS and SummaC-Conv: official configuration, ported code, reproduction target

**Decision:**
Both SummaC variants are computed, in the configuration the official repository recommends, by a
**port of the official code** into `metrics/`. Every setting below is inherited from that code or its
README — none was chosen by this project.

| Setting | Value | Origin |
| --- | --- | --- |
| NLI model | `tals/albert-xlarge-vitaminc-mnli` @ `3082ba54344bd9ddada2be1c5e9b4131721d2a5d` ("vitc") | README; `model_map`; SummaC paper's default "MNLI+VitaminC" |
| Label indices | entailment 0, contradiction 1, neutral 2 | `model_map["vitc"]` |
| Precision on GPU | half precision (`model.half()`) | `SummaCImager.load_nli` |
| Granularity | sentence, for article and summary | README; paper recommends (sentence, sentence) |
| Sentence splitter | `nltk.tokenize.sent_tokenize`, sentences of ≤ 10 characters dropped | `split_sentences` |
| Article limits | first 100 sentences; pair input truncated to 500 tokens, article side only | `max_doc_sents`, `max_input_length`, `truncation_strategy="only_first"` |
| SummaC-ZS | per summary sentence: max entailment − max contradiction over article sentences; mean over summary sentences | code defaults `op1="max"`, `op2="mean"`, `use_ent=True`, `use_con=True` |
| SummaC-Conv | percentile bin edges (23 bins), entailment channel only, first 10 summary sentences, mean aggregation, score = softmax class 1 | README `bins="percentile"`, `nli_labels="e"`, `agg="mean"` |
| Conv weights | `summac_conv_vitc_sent_perc_e.bin` from commit `525cb081993ad1c872d73a9d5d46ea3c3f73c24f` — the only commit touching the file; 1,811 bytes; git blob `8233d99b8fdd147640eadada85325d72f0627991`; sha256 `cd880581f59bd47b8968c7f48d754cd617dfe9b256d8d76fdcbc0fa4a3b3c6fe` | GitHub API, verified 2026-09-12 |

**Changes made by the port, and no others:** the pair-encoding call (transformers 5 removed
`batch_encode_plus`); logging in place of `print`; pinned model revision and checkpoint with a hash
check, replacing a `wget` of the moving `master` branch into the working directory; no hardcoded
cache folder; balanced accuracy in numpy rather than a scikit-learn dependency. The source is
Apache-2.0 and is credited in the ported module.

**Reproduction target (validation of the port):** SummaC benchmark, XSumFaith test set, balanced
accuracy — **SummaC-ZS 58.4, SummaC-Conv 66.4** (Laban et al. 2022, Table 2). The data is rebuilt
exactly as the official loader does: annotation file pinned to commit
`4abdbb2c807cb93c1df1188a1992d20a55cdcc34` (sha256
`fa7fb66a36cc0f32ede4135985d0d65591dc2a8d21103a0bacd0583d77d4c8ea`), grouped by (article, system)
with a majority label, alternately assigned to validation and test. This gives 2,500 pairs — 1,250
validation and 1,250 test, matching the paper's 1,250 — with 130 consistent and 1,120 inconsistent
in test. All 500 articles are present in the pinned `EdinburghNLP/xsum` test split, which replaces
the official loader's `load_dataset("xsum")` (a script loader datasets 5 no longer runs). The
threshold is selected on the validation half and applied to the test half, following the paper:
"The threshold is selected using the validation set, allowing for a different threshold for each
dataset in the benchmark." The achieved values are reported against the targets.

**Reason:**

*Why both variants.* Neither dominates across the evidence. On the SummaC benchmark SummaC-Conv
leads (balanced accuracy 74.4 vs 72.1 overall; 66.4 vs 58.4 on XSumFaith; Laban et al. 2022,
Table 2). On LLM-generated text the order reverses: SummaC-ZS 67.9 vs SummaC-Conv 62.1 average
balanced accuracy on LLM-AggreFact (Tang et al. 2024, Table 2).

*Why the official configuration.* It is what the closest published comparator uses. "Self-Consistent
Decoding for More Factual Open Responses" (arXiv 2403.00696) runs SummaC "in the zero-shot (ZS) and
convolutional (Conv) variants at sentence granularity, using the 'vitc' model" on XSum summaries from
Llama-2-13B-chat and Mistral-7B-Instruct-v0.2. It is also how AggreFact and AlignScore run their
SummaC baselines. Any other configuration would make those numbers non-comparable.

*Why a port rather than the package.* The package was tried first. `summac` 0.0.4 declares
`huggingface-hub<=0.17.0`, while transformers 5.17 and vLLM need hub 1.31, so it cannot be installed
with its dependencies. Installed with `--no-deps`, the official code fails on our stack with
`AlbertTokenizer has no attribute batch_encode_plus`. The published code therefore does not run
unmodified, and the minimal port above is the closest faithful implementation.

*Why reproduce against the paper.* The stack differs from the one the published numbers came from,
so the port is trusted only once it reproduces them on the same data and procedure. The official
`evaluate()` selects the threshold on the same half it reports, which is optimistic; the paper's
validation-selected threshold is used instead.

*Why SummaC-ZS subtracts contradiction.* The paper's prose describes the entailment maximum and mean;
the code's defaults also subtract the contradiction maximum. The code is what produced the published
numbers, so the port follows the code.

**Known caveats:**
- SummaC-ZS is weak on modern XSum summaries: 56.4 ± 1.2 balanced accuracy on AggreFact-XSum
  (fine-tuned state-of-the-art summarizers, single threshold), against a 50.0 trivial baseline;
  SummaC-Conv 65.0 ± 2.2 (Tang et al. 2023, Table 4). This is why stronger checks are added
  alongside it rather than relied upon alone.
- The NLI checkpoint's model card declares no license (it cites Schuster et al. 2021). This does not
  affect use in research but must be resolved before the benchmark's public release.

**Source:** Laban et al. 2022, *SummaC* (arXiv 2111.09525) — Table 2, Table 4, Appendix Table A1,
§4 threshold selection; SummaC repository (`tingofurro/summac`, Apache-2.0) README and `summac` 0.0.4
`model_summac.py`, `benchmark.py`, `utils_scorer.py`, read 2026-09-12; Tang et al. 2023, *AggreFact*
(arXiv 2205.12854), Tables 3–4; Tang et al. 2024, *MiniCheck* (arXiv 2404.10774), Table 2;
arXiv 2403.00696, §4 and Table 2; smoke tests of the package on the project stack, 2026-09-12
**Approved:** Sameer, 2026-09-12 (port plan; reproduction target 58.4 / 66.4)
**Config:** metric configuration under `src/configs/` (to be created with `metrics/`)
**Supersedes:** —

---

### D-019 · 2026-09-12 · BERTScore: its English default, roberta-large layer 17

**Decision:**
BERTScore is computed with `bert-score` 0.3.13 at its default English configuration: model
`roberta-large`, representations from **layer 17**, no IDF weighting and no baseline rescaling. The
precision, recall and F1 of every output are all recorded.

**Reason:**
These are the values the library itself selects for English (`bert_score/utils.py`:
`lang2model["en"] = "roberta-large"`; `model2layers["roberta-large"] = 17`), so they are what any
paper that runs BERTScore with `lang="en"` and no further arguments reports. Staying on the default
keeps our numbers comparable with that literature and involves no project-chosen value. All three
components are stored so that no later choice of headline number requires a re-run.

*Recorded oddity:* pip installed `bert-score` 0.3.13, but the imported module reports `__version__`
0.3.12. The pip-installed version is the one pinned.

**Source:** `bert_score/utils.py` in the `Tiiiger/bert_score` repository, read 2026-09-12; installation
2026-09-12
**Approved:** Sameer, 2026-09-12
**Config:** metric configuration under `src/configs/` (to be created with `metrics/`); `requirements.txt`
**Supersedes:** —

---

### D-020 · 2026-09-12 · Model requests are sent one at a time

**Decision:**
During a run, the serving client sends generation requests **sequentially** — one request, wait for
its response, then the next. No concurrent requests.

**Reason:**
*Latency is a reported result.* Per-example wall-clock latency feeds H4 and H5. Under concurrent
requests vLLM batches them, so one example's latency would depend on which other examples happened
to be in flight, not on the example and the topology.

*Reproducibility is only verified for sequential requests.* The 2026-09-12 smoke test showed that two
identical sequential requests with the same seed return byte-identical text (Q-002). Whether a fixed
seed still reproduces under concurrent batching is unverified.

*Trade-off.* A sequential sweep takes longer in wall-clock time than a concurrent one. A single
request on one XSum article took 0.76 s once warm (smoke test), so the cost is modest at this scale,
but it has not been measured over a full run.

**Source:** Q-002; smoke test 2026-09-12; D-003
**Approved:** Sameer, 2026-09-12
**Config:** serving client behaviour in `serving/`; no config field (a concurrency setting would invite
changing it)
**Supersedes:** —

---

### D-021 · 2026-09-12 · Metric dependencies: what was installed, and how

**Decision:**

| Package | Pinned as | Note |
| --- | --- | --- |
| `rouge-score` | 0.1.2 | ROUGE-L |
| `bert-score` | 0.3.13 | BERTScore (D-019); the module reports `__version__` 0.3.12 |
| `nltk` | 3.10.3 | sentence splitting for SummaC; data `punkt_tab` downloaded into `.venv/nltk_data` |
| `spacy` | 3.8.16 | sentence splitting for AlignScore |
| `en_core_web_sm` | 3.8.0, wheel pinned by URL and sha256 `1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85` | spaCy's compatibility table maps spaCy 3.8 to this release |
| `minicheck` | git commit `b58b9fa69acbd1015ec970fa65dd752413a053d2` (package version 0.1.0) | installed from the authors' repository, never by name |
| `summac` | 0.0.4, `--no-deps` | **temporary**: installed only to test the official code (D-018); replaced by the port and removed once the port is validated; not in `requirements.txt` |

Transitive additions: absl-py 2.5.0, blis 1.3.3, catalogue 2.0.10, cloudpathlib 0.25.0, confection
1.3.3, contourpy 1.4.0, cycler 0.12.1, cymem 2.0.13, defusedxml 0.7.1, fonttools 4.65.0, joblib
1.6.0, kiwisolver 1.5.1, matplotlib 3.11.2, murmurhash 1.0.15, preshed 3.0.13, pyparsing 3.3.2,
smart-open 8.0.1, spacy-legacy 3.0.12, spacy-loggers 1.0.5, srsly 2.5.3, thinc 8.3.13, wasabi 1.1.3,
weasel 1.0.0, wrapt 2.4.1.

**The pinned stack is unchanged**, verified by before/after `pip freeze` and import: torch 2.13.0,
transformers 5.17.0, numpy 2.4.6. Every metric package was dry-run against the stack before
installation.

**Reason:**

*MiniCheck must never be installed by name.* The PyPI package called `minicheck` (0.4.0) is an
unrelated project — its description reads "An explicit-state model checker in ~2900 lines". The
MiniCheck authors' README installs from GitHub
(`pip install "minicheck @ git+https://github.com/Liyan06/MiniCheck.git@main"`); the commit is pinned
instead of `main` so the code cannot change under the benchmark.

*Why AlignScore brings spaCy.* AlignScore splits text with spaCy (README: "we use spaCy for
sentenization"). Substituting another splitter would change its scores, so the authors' splitter is
kept and pinned.

*Why SummaC is not a dependency.* See D-018: its declared `huggingface-hub<=0.17.0` conflicts with the
stack, and its code does not run on transformers 5 unmodified.

**Recorded observations:**
- Importing one of the installed packages downloaded nltk's older `punkt` data into
  `.venv/nltk_data` on first use, without being asked. Packages that download at import time are a
  reproducibility risk and are watched for.
- nltk warns that `.venv` is group-writable and treats its data directory as untrusted. Loading
  worked, but the permissions should be tightened.

**Source:** PyPI metadata, repository requirement files, dry-run resolutions and `pip freeze`
before/after, all 2026-09-12; AlignScore README; MiniCheck README
**Approved:** Sameer, 2026-09-12
**Config:** `requirements.txt`
**Supersedes:** —

---

### D-022 · 2026-09-12 · Seven metrics for XSum outputs, and what prior work reports for each

**Decision:**
Every XSum output is scored on seven metrics:

| # | Metric | Measures | Origin |
| --- | --- | --- | --- |
| 1 | SummaC-ZS | factual consistency with the article | proposal |
| 2 | SummaC-Conv | factual consistency with the article | proposal |
| 3 | FactCC | factual consistency with the article | proposal |
| 4 | AlignScore | factual consistency with the article | **added** |
| 5 | MiniCheck | factual consistency with the article | **added** |
| 6 | ROUGE-L | overlap with the reference summary | proposal |
| 7 | BERTScore | semantic similarity to the reference summary | proposal |

**Not included:** ALCE citation metrics apply to Tier 2 question answering, not summarization.
SelfCheckGPT appears in the proposal's Week 1 install list but not in its Week 3 metric pipeline, and
it scores consistency across several extra generations per example, multiplying generation cost; it
is not added unless separately decided. The checkpoint and settings of FactCC, AlignScore, MiniCheck
and ROUGE-L are decided in their own entries.

**Reason:**

*The proposal's pipeline.* The proposal's Week 3 metric pipeline is FactCC, SummaC, BERTScore and
ROUGE-L, validated against AggreFact's human labels.

*Why AlignScore and MiniCheck are added — a departure from the proposal.* Neither appears in the
proposal. They were added on Sameer's decision because the published evidence below shows SummaC
weak on modern XSum summaries, while AlignScore and MiniCheck rank above it on the benchmarks built
for that question, including one built from LLM-generated text.

**Evidence: how well each metric agrees with human labels.** Read directly from each paper's tables
on 2026-09-12. Numbers across rows use different data, thresholds and metrics, so they are comparable
within a row, not between rows.

| Source (table) | Setting | SummaC-ZS | SummaC-Conv | FactCC | AlignScore | MiniCheck |
| --- | --- | --- | --- | --- | --- | --- |
| Laban et al. 2022 (T2) | SummaC benchmark, balanced accuracy, validation threshold — overall | 72.1 | 74.4 | 62.8 (FactCC-CLS) | — | — |
| Laban et al. 2022 (T2) | same — XSumFaith | 58.4 | 66.4 | 57.6 (FactCC-CLS) | — | — |
| Tang et al. 2023 (T4) | AggreFact-XSum, recent fine-tuned summarizers, single threshold, balanced accuracy | 56.4 ± 1.2 | 65.0 ± 2.2 | — | — | — |
| Tang et al. 2023 (T4) | AggreFact-CNN, same setting | 64.0 ± 3.8 | 61.0 ± 3.9 | — | — | — |
| Tang et al. 2023 (T3) | AggreFact-XSum, recent summarizers, threshold per dataset | 56.1 | 67.0 | — | — | — |
| Zha et al. 2023 (T2) | SummaC benchmark, AUC-ROC — average | 79.0 | 81.0 | 68.8 | base 87.4 / large 88.6 | — |
| Zha et al. 2023 (T2) | same — XSumFaith | 58.0 | 70.3 | 55.1 | base 79.4 / large 75.8 | — |
| Tang et al. 2024 (T2) | LLM-AggreFact, balanced accuracy, no threshold tuning — average of 10 datasets | 67.9 | 62.1 | — | 70.4 (RoBERTa-L, 355M per T3) | FT5 74.7 / RoBERTa 72.7 / DeBERTa 72.6 |
| Tang et al. 2024 (T2) | same — AggreFact-XSum | 61.5 | 54.5 | — | 71.4 | FT5 74.3 / RoBERTa 70.8 / DeBERTa 71.0 |

For reference, the trivial baseline in balanced accuracy is 50.0, and GPT-4 on LLM-AggreFact scores
75.3 average and 76.5 on AggreFact-XSum (Tang et al. 2024, T2).

**Evidence: scores prior work reports for LLM-written XSum summaries.** The closest published system
comparison is arXiv 2403.00696, Table 2 (XSum, greedy decoding, 175 documents from the FRANK test
subset, SummaC with "vitc" at sentence granularity):

| Model | SummaC-ZS | SummaC-Conv |
| --- | --- | --- |
| Llama-2-13B-chat | .356 | .364 |
| Mistral-7B-Instruct-v0.2 | .413 | .402 |

These use different documents, model versions and decoding from this project, so they are context
for magnitude, not a paired comparison; the valid comparison is between this project's topologies on
its identical frozen 500. Roit et al. 2023 does not use SummaC at all: it reports the share of
summaries entailed by a T5-XXL NLI model trained on ANLI, and Q².

*Overlap with human annotations.* 23 of the frozen 500 XSum articles are among the 500 articles
annotated in XSumFaith (Maynez et al. 2020); too few to serve as a separate validation set.

**Source:** proposal §4 (Weeks 1 and 3); Laban et al. 2022 (arXiv 2111.09525); Tang et al. 2023
(arXiv 2205.12854); Zha et al. 2023 (arXiv 2305.16739); Tang et al. 2024 (arXiv 2404.10774); arXiv
2403.00696; Roit et al. 2023 (arXiv 2306.00186) — all read 2026-09-12; overlap computed 2026-09-12
**Approved:** Sameer, 2026-09-12 (AlignScore and MiniCheck added at his decision)
**Config:** metric configuration under `src/configs/` (to be created with `metrics/`)
**Supersedes:** —

---

### D-023 · 2026-09-12 · AlignScore: the large checkpoint in its default `nli_sp` mode, ported

**Decision:**
AlignScore is computed with **AlignScore-large** in its default **`nli_sp`** mode, by a port of the
official inference code (MIT) at commit `a0936d5afee642a46b22f6c02a163478447aa493`. Every setting is
inherited from that code:

| Setting | Value | Origin |
| --- | --- | --- |
| Checkpoint | `AlignScore-large.ckpt` from `yzha/AlignScore` @ `8509e78d25bb914939fc585c626500c9b2944249` (MIT) | README "Checkpoints" |
| Backbone | RoBERTa-large (355M); config and tokenizer from `FacebookAI/roberta-large` @ `722cf37b1afa9454edce342e7895e588b6ff1d59` | `BERTAlignModel`; README |
| Article chunks | article split with `nltk.sent_tokenize`; `n_chunk = words // 350 + 1`; sentences grouped `max(len(sentences) // n_chunk, 1)` per chunk | `inference_per_example` |
| Summary units | summary split with `nltk.sent_tokenize` | same |
| Encoding | (chunk, sentence) pairs, padded and truncated to the tokenizer's maximum (512), article side only | `batch_tokenize` |
| Score | pooled RoBERTa output → 3-way head → softmax probability of class 0; max over chunks for each summary sentence, mean over summary sentences | `model.forward`; `inference`; `inference_per_example` |

**Changes made by the port, and no others:** the PyTorch Lightning checkpoint is loaded into plain
modules without Lightning, with the backbone and 3-way-head weights checked to be present (the
official loader uses `strict=False`, which would silently keep random weights); spaCy is not loaded;
logging replaces progress bars and `print`.

**Reproduction target:** AUC-ROC **75.8** on the SummaC benchmark XSumFaith test split (Zha et al.
2023, Table 2). AlignScore's own evaluation scores `SummaCBenchmark(cut='test')` (`evaluate.py`), so
the same 1,250 test pairs D-018 rebuilds apply, and AUC needs no threshold.

**Reason:**
*Why large.* It is the variant with the higher average in its own paper — AUC-ROC 88.6 against 87.4
for base on the SummaC benchmark (Zha et al. 2023, Table 2) — and the one MiniCheck reports as its
AlignScore comparison ("RoBERTa-L, 355M"; Tang et al. 2024, Table 3), so our AlignScore numbers sit on
the same model as the published comparisons. **Caveat:** on XSumFaith alone the order reverses — base
79.4, large 75.8.

*Why `nli_sp`.* The README: "`nli_sp` is the default setting of AlignScore."

*Why a port.* The package declares `torch>=1.12.1,<2`, `transformers>=4.20.1,<5`, `numpy<2`,
`datasets<3` and `pytorch_lightning<2` (`pyproject.toml`), none of which can coexist with this stack.

**Correction to D-021.** D-021 gave "AlignScore splits text with spaCy" as the reason spaCy was
installed, following the README's "we use spaCy for sentenization". The `nli_sp` code path does not
use spaCy: `Inferencer.__init__` loads it, but `inference_per_example` splits both texts with
`nltk.sent_tokenize`; spaCy appears only in other code paths. See D-027.

**Source:** Zha et al. 2023 (arXiv 2305.16739), Table 2; Tang et al. 2024 (arXiv 2404.10774), Table 3;
AlignScore repository (`yuh-zha/AlignScore`, MIT) at the pinned commit — `README.md`, `pyproject.toml`,
`src/alignscore/inference.py`, `src/alignscore/model.py`, `evaluate.py` — read 2026-09-12
**Approved:** Sameer, 2026-09-12
**Config:** metric configuration under `src/configs/` (to be created with `metrics/`)
**Supersedes:** —

---

### D-024 · 2026-09-12 · MiniCheck: Flan-T5-Large, threshold 0.5, per-sentence scores averaged

**Decision:**
MiniCheck is computed with **MiniCheck-Flan-T5-Large** (`lytang/MiniCheck-Flan-T5-Large` @
`96eafd01cee2d16cf81aaa2fb226b14f422a37b3`, MIT, 2.92 GiB), through the authors' package installed at
commit `b58b9fa69acbd1015ec970fa65dd752413a053d2` with `model_name="flan-t5-large"` passed explicitly.

| Setting | Value | Origin |
| --- | --- | --- |
| Article chunks | whole sentences packed into chunks of up to 500 whitespace words | package default for `flan-t5-large` (`minicheck.py`, `inference.py`) |
| Chunk aggregation | maximum "supported" probability over chunks | `inference.py`, `max_support_prob` |
| Threshold | 0.5 | Tang et al. 2024: "Unless otherwise specified, we set t = 0.5"; package `prob > 0.5` |
| Output units | each output split into sentences with `nltk.sent_tokenize` and scored as its own claim | README |
| Output score | **mean** of the per-sentence scores | this decision — see Reason |

The package hardcodes checkpoint names without a revision, so the pinned snapshot is downloaded in
advance and loaded from it.

**Reason:**
*Why Flan-T5-Large.* It is the strongest MiniCheck model in the paper — 74.7 average and 74.3 on
AggreFact-XSum balanced accuracy on LLM-AggreFact, above RoBERTa (72.7 / 70.8) and DeBERTa
(72.6 / 71.0) (Tang et al. 2024, Table 2) — and the README calls it "the best fact-checking model with
size < 1B" that "reaches GPT-4 performance". The stronger Bespoke-MiniCheck-7B is licensed CC BY-NC
4.0 (non-commercial), and it is also **the package's default** `model_name`; passing the model
explicitly prevents it from being loaded by accident.

*Why split outputs into sentences.* The README: "MiniCheck(document, sentence) -> [0, 1] is a
sentence-level fact-checking model. In order to fact-check a multi-sentence claim, the claim should
first be broken up into sentences to achieve optimal performance."

*Why the mean.* The authors do not say how to combine sentence scores. The mean matches how SummaC-ZS
(D-018) and AlignScore (D-023) combine summary sentences, so all three sentence-level metrics
aggregate the same way. The trade-off: a mean lets well-supported sentences offset an unsupported one,
whereas a minimum would fail the whole summary on a single unsupported sentence. Under D-016's
one-sentence prompt most outputs are expected to be a single sentence, where the two coincide; the
share of multi-sentence outputs is reported.

**Reproduction target:** balanced accuracy **74.3** on the AggreFact-XSum portion of the LLM-AggreFact
test set at threshold 0.5 (Tang et al. 2024, Table 2), from `lytang/LLM-AggreFact` @
`981dfd0bd8e58e7238a9ab92b2e6ea44bce918e4` (CC BY-ND 4.0; gated — terms accepted by Sameer
2026-09-12). The dataset's claims are already sentences.

**Source:** Tang et al. 2024 (arXiv 2404.10774), §3 and Tables 2–3; MiniCheck repository
(`Liyan06/MiniCheck`, Apache-2.0) README and package source at the pinned commit; Bespoke-MiniCheck-7B
model card; all read 2026-09-12
**Approved:** Sameer, 2026-09-12
**Config:** metric configuration under `src/configs/` (to be created with `metrics/`); `requirements.txt`
**Supersedes:** —

---

### D-025 · 2026-09-12 · FactCC: the HuggingFace conversion of the original checkpoint, P(CORRECT)

**Decision:**
FactCC is computed with **`manueldeprada/FactCC`** @ `c7b3148015d4ddc263f6e2acb2689e90ac061669`
(BSD-3-Clause-Clear), a `BertForSequenceClassification` whose configuration names
`factCC/factcc-checkpoint` as its origin and labels `0: CORRECT`, `1: INCORRECT`. The score is the
softmax **probability of CORRECT** for the pair (article, whole summary), encoded to 512 tokens with
padding to the maximum and truncation on the article side only — the usage the model card gives.

**Reason:**
*Why this checkpoint.* FactCC is in the proposal's metric pipeline. Salesforce's original checkpoint
(`storage.googleapis.com/sfr-factcc-data-research/factcc-checkpoint.tar.gz`, linked from the archived
`salesforce/factCC` repository) returns HTTP 403 as of 2026-09-12, so the conversion's weights cannot
be compared to it directly. It is therefore validated by behaviour instead. It loads completely on the
project stack (201 weight tensors, transformers 5.17 / torch 2.13) and separates a constructed
consistent from a contradicting claim (P(CORRECT) 0.9986 vs 0.0005; smoke check, not a result).

*Why P(CORRECT).* It is the consistency-oriented score, and it matches how AlignScore's evaluation
turns FactCC output into a consistency score (`1 - output` in `FactCCScorer`).

**Reproduction target:** AUC-ROC **55.1** on the SummaC benchmark XSumFaith test split (Zha et al.
2023, Table 2), produced by AlignScore's `FactCCScorer`, which runs the original FactCC scripts.

*Why not SummaC's 57.6.* The SummaC paper's FactCC row is "FactCC-CLS", described as "a Roberta-base
model finetuned on the synthetic training portion of the FactCC dataset" — a different model from the
original BERT checkpoint, so its number is not a target for this one.

**Known caveat:** FactCC is weak on XSum. An AUC-ROC of 55.1 is close to the 50.0 of an uninformative
scorer; it is kept because the proposal names it and so prior work can be compared.

**Source:** Kryscinski et al. 2020 (arXiv 1910.12840), via the model card; `manueldeprada/FactCC` model
card and `config.json`; `salesforce/factCC` README; Laban et al. 2022, §4 and Table 2; Zha et al. 2023,
Table 2 and `baselines.py`; all read 2026-09-12; load and smoke check 2026-09-12
**Approved:** Sameer, 2026-09-12
**Config:** metric configuration under `src/configs/` (to be created with `metrics/`)
**Supersedes:** —

---

### D-026 · 2026-09-12 · ROUGE-L: F1, no stemming

**Decision:**
ROUGE-L is computed with `rouge-score` 0.1.2 as `rougeL` with **`use_stemmer=False`** and the default
tokenizer. F1 is the reported value; precision and recall are recorded alongside it.

**Reason:**
No stemming is the library's default (`RougeScorer.__init__(rouge_types, use_stemmer=False, ...)`) and
the default of the HuggingFace ROUGE wrapper, both in current `evaluate` and in `datasets` 2.3.2 — the
version arXiv 2403.00696 reports using for its ROUGE scores. The `rouge-score` README shows
`use_stemmer=True` only as an example. `rougeL` rather than `rougeLsum`: `rougeLsum` splits on
newlines, and XSum's references are single sentences. The proposal names ROUGE-L; the comparator paper
reports ROUGE-1, so its ROUGE numbers are not directly comparable in any case.

**Source:** `rouge_score/rouge_scorer.py` (installed 0.1.2); `huggingface/evaluate`
`metrics/rouge/rouge.py`; `huggingface/datasets` 2.3.2 `metrics/rouge/rouge.py`; proposal §4; all read
2026-09-12
**Approved:** Sameer, 2026-09-12
**Config:** metric configuration under `src/configs/` (to be created with `metrics/`)
**Supersedes:** —

---

### D-027 · 2026-09-12 · spaCy removed: no chosen metric uses it

**Decision:**
`spacy` 3.8.16 and `en_core_web_sm` 3.8.0 are uninstalled and removed from `requirements.txt`, together
with the transitive packages installed only for them.

**Reason:**
They were installed for AlignScore (D-021). D-023 establishes that AlignScore's `nli_sp` mode splits
text with nltk, not spaCy, and no other chosen metric uses spaCy. An unused dependency is unpinned
risk with no benefit.

**Source:** D-021; D-023
**Approved:** Sameer, 2026-09-12
**Config:** `requirements.txt`
**Supersedes:** D-021 — only its `spacy` and `en_core_web_sm` rows and its "Why AlignScore brings
spaCy" reason; the rest of D-021 stands

---

### D-028 · 2026-09-12 · Metric ports: SummaC truncation correction, pinned artifacts, inherited batch sizes

**Decision:**

*1. SummaC encodes sentence pairs with `longest_first` truncation, not article-side-only.* This
corrects D-018's "Article limits" row, which read the official call's
`truncation_strategy="only_first"` at face value.

*2. The metric ports use these verified artifacts:*

| Artifact | Pin | Verified |
| --- | --- | --- |
| AlignScore-large checkpoint | `yzha/AlignScore` @ `8509e78d`, `AlignScore-large.ckpt` | 4,895,673,790 bytes; sha256 `ff4336312b377edcbcdad5694a2d09d73dc4225422c0422d810aa7e78485e32d`; loads with `torch.load(weights_only=True)`; 405 tensors (base_model 392, mlm_head 7, bin_layer 2, tri_layer 2, reg_layer 2); `tri_layer.weight` (3, 1024); `hyper_parameters.model = "roberta-large"` |
| MiniCheck-Flan-T5-Large | `lytang/MiniCheck-Flan-T5-Large` @ `96eafd01` | snapshot downloaded |
| SummaC NLI model | `tals/albert-xlarge-vitaminc-mnli` @ `3082ba54` | snapshot downloaded |
| RoBERTa-large (BERTScore; AlignScore backbone) | `FacebookAI/roberta-large` @ `722cf37b` | snapshot downloaded |
| LLM-AggreFact test | `lytang/LLM-AggreFact` @ `981dfd0b`, `data/test-00000-of-00001.parquet` | 17,298,205 bytes; sha256 `ba6976c3da990a9d7b11670efaf4e3c93c1bd0530061ec742afd6b2d5bce698c`; AggreFact-XSum 558 claims (285 supported, 273 unsupported) |
| LLM-AggreFact dev | same revision, `data/dev-00000-of-00001.parquet` | 35,453,136 bytes; sha256 `ca9a5bda9561bbc6f7327ef81ab41727fa10e96f96e9dc74ef32ba3af3c1d8a8`; AggreFact-XSum 777 claims |

*3. Batch sizes are the official defaults where one exists:* SummaC 128 (`SummaCImager.build_images`
and `SummaCZS.score`), AlignScore 32 (`Inferencer.__init__`), MiniCheck 16 (`MiniCheck.__init__`).

*4. MiniCheck's model is loaded by a subclass of the package's `Inferencer`* that reads the pinned
snapshot; the package's chunking, prompt construction and scoring methods are used unchanged.

**Reason:**

*1.* In transformers 4.x, `_get_padding_truncation_strategies` (read at tag v4.35.2) applies the
legacy `truncation_strategy` argument only when `truncation is None`. The official SummaC call passes
`truncation=True`, which resolves to `TruncationStrategy.LONGEST_FIRST`; `"only_first"` is popped
and ignored. The published numbers were therefore produced with longest-first truncation, and a
faithful port must use it. In practice summary sentences are short, so the longer side truncated is
almost always the article.

*2.* Pins and digests make every metric score reconstructible, and the AlignScore checkpoint loads
without executing pickled code.

*3.* Batch size is left at the value the authors' code uses so the ports stay as close to the
published implementations as possible. One known deviation: official SummaC-Conv builds its sentence
matrix one pair at a time in batches of 20, whereas the port builds one matrix per example that both
SummaC variants share. In half precision, batch composition can move scores in late decimal places;
the XSumFaith reproduction (D-018) measures whether it matters.

*4.* The package loads its checkpoint by name with no revision and with `device_map="auto"`, which
requires `accelerate` — not installed and not otherwise needed. Overriding only the loader keeps the
authors' scoring code while honouring the pin.

**Source:** `transformers` v4.35.2 `tokenization_utils_base.py`; `summac` 0.0.4 `model_summac.py`;
AlignScore `inference.py` at `a0936d5a`; `minicheck` at `b58b9fa6` (`minicheck.py`, `inference.py`);
download log and checkpoint inspection, 2026-09-12
**Approved:** Sameer, 2026-09-12 (ports and reproduction plan)
**Config:** `src/configs/base.yaml`, `metrics.*`
**Supersedes:** D-018 — only its "Article limits" row, for the truncation strategy

## D-029 — Tokenizer pair encoding and nltk data under transformers 5 (findings for the metric ports)

**Decision:**

*1. Ports must request `token_type_ids` explicitly (`return_token_type_ids=True`) for every
sentence-pair encoding.* Under transformers 5.17.0 the ALBERT tokenizer (SummaC's
`tals/albert-xlarge-vitaminc-mnli` @ `3082ba54`) lists `model_input_names` as `input_ids`,
`attention_mask` and returns no `token_type_ids` by default. With the flag set it returns the correct
segment ids (`[0, 0, 0, 0, 0, 1, 1]` for a toy pair). The BERT tokenizer (FactCC @ `c7b31480`)
still returns them by default; the flag is set anyway so the behaviour never depends on the default.

*2. nltk data is installed once, never at import time during a run.* `minicheck/__init__.py`
(commit `b58b9fa6`) calls `nltk.download('punkt')` when `tokenizers/punkt` is missing. That was the
unprompted punkt download. `punkt` and `punkt_tab` are now both present in `.venv/nltk_data`, so the
import no longer touches the network. `rouge-score` and `bert-score` contain no nltk downloads.

**Reason:**

*1.* In transformers v4.35.2 the ALBERT and BERT tokenizers do not override `model_input_names`, so
they inherit the base default `["input_ids", "token_type_ids", "attention_mask"]`
(`tokenization_utils_base.py` line 1558). The published SummaC numbers were therefore produced with
segment ids. Without them ALBERT treats article and summary as one segment, so the port would silently
diverge from the paper.

*2.* A metric import that downloads data breaks the offline, reproducible run requirement and hides
a dependency that `requirements.txt` cannot pin.

**Source:** local checks on transformers 5.17.0, 2026-09-12; transformers v4.35.2
`models/albert/tokenization_albert{,_fast}.py`, `models/bert/tokenization_bert{,_fast}.py` and
`tokenization_utils_base.py`; `minicheck` `__init__.py` at `b58b9fa6`
**Approved:** pending (findings)
**Config:** none

---

### D-030 · 2026-09-13 · Model-based metric ports: batch size, blank outputs, precision and validation runner

**Decision:**

*1. FactCC batch size 16.* Inputs are padded to a fixed 512 tokens, so batch size changes speed only.
It matches MiniCheck's official default.

*2. A blank generated output is never scored.* Every metric rejects an output that is empty or
whitespace only. The caller records it as a generation failure, counted like `finish_reason`. The
frozen 500 XSum articles and references were checked: none is blank.

*3. D-029 approved, with one clarification.* The rule to request `token_type_ids` explicitly applies
where transformers 4 returned them by default: ALBERT (SummaC) and BERT (FactCC). RoBERTa (AlignScore)
and T5 (MiniCheck) tokenizers never returned them, so the ports do not request them there, as the
original code did not.

*4. Weights load in float32 explicitly.* transformers 5 loads weights in their stored dtype by
default, where transformers 4 used float32. Every checkpoint used is stored in float32 (header and
state-dict check), so the result is the same, but the dtype is passed so it does not depend on the
default. SummaC then halves its NLI model on CUDA, as the official code does.

*5. SummaC edge case kept as official.* When no article or no summary sentence survives the
10-character filter, the official imager returns an all-zero image. The port does the same:
SummaC-ZS is 0.0, and SummaC-Conv scores one zero-valued histogram entry.

*6. Validation runner.* `src/validate_metrics.py` (logic in `metrics/reproduce.py`) loads one
metric at a time and computes each published number. It writes the summary and per-item scores to
`~/.cache/factagent_bench/metrics/validation/`. It is a check of the ports, not a run, so it writes
nothing to `runs/`. A gap to a target is reported, not treated as a failure.

**Reason:** 1 and 2 were approved by Sameer on 2026-09-13. 3–5 keep the ports as close to the
published code as the current stack allows.

**Known deviations still present:** transformers 5 defaults to SDPA attention where the authors'
transformers 4 versions used eager attention. The two are equal up to floating-point error. SummaC
batches pairs across examples as `build_images` does (D-028). The XSumFaith and LLM-AggreFact
reproductions measure whether any of this matters.

**Source:** checkpoint headers and state dicts inspected 2026-09-13; `summac` 0.0.4
`model_summac.py`; AlignScore `inference.py` at `a0936d5a`; `minicheck` `inference.py` at `b58b9fa6`
**Approved:** Sameer, 2026-09-13 (1, 2 and D-029)
**Config:** `src/configs/base.yaml`, `metrics.factcc.batch_size`
**Supersedes:** —

---

### D-031 · 2026-09-13 · Run outputs go to a committed `results/` folder, per-example values in CSV

**Decision:**
- The run folder is renamed from `runs/` to **`results/`** at the repository root. It still holds one
  folder per run, `results/<run_id>/`, with the same run-id format.
- `results/` is **committed to git**, so the evidence behind every number is on GitHub with the code.
  `runs/` and `*.jsonl` are removed from `.gitignore`.
- Per-example (inference) or per-step (training) values are written to **`metrics.csv`** instead of
  `metrics.jsonl`. The other four files are unchanged: `config.resolved.yaml`, `manifest.json`,
  `run.log` and `summary.json`.
- The CSV writer fixes the columns from the first record and rejects a later record with different
  keys. It rejects non-scalar values instead of turning them into strings. It refuses to open a
  file that already exists.

**Reason:** Sameer's decision, 2026-09-13: the team wants all results in one visible, versioned
folder. The outputs are small text, not model weights. A CSV per run opens directly in a spreadsheet
or pandas. The writer's checks keep the file loadable as one table.

**Consequences to watch:**
- *Size.* GitHub rejects files over 100 MB and warns above 50 MB. T0 rows hold only an ID, a
  one-sentence output, token counts, latency and the metric scores. The first run's actual file size
  is recorded when it exists.
- *Multi-agent traces.* The CSV holds one flat row per example. Full per-message traces for later
  topologies do not fit that shape and will need their own file, decided when those topologies are
  built.
- *Provenance in public.* `manifest.json` records `owner` and the machine's hostname. Once committed,
  both are visible to anyone with repository access, which affects the open anonymous-review question.

**Source:** Sameer, 2026-09-13
**Approved:** Sameer, 2026-09-13
**Config:** `src/configs/base.yaml`, `run.output_root`; `.gitignore`
**Supersedes:** D-030 item 6 wording "writes nothing to `runs/`" (now `results/`); the `runs/` and
`metrics.jsonl` conventions in AGENTS.md §1 and §3, updated to match

---

### D-032 · 2026-09-13 · All five metric ports validated; SummaC's published numbers use a test-tuned threshold

**Decision:** SummaC-ZS, SummaC-Conv, AlignScore, FactCC and MiniCheck are accepted as faithful ports
and may score benchmark outputs. D-018's assumption about the reproduction protocol is corrected
below; D-018 itself is left unchanged.

**Results** (`src/validate_metrics.py`, 2026-09-13; records in
`~/.cache/factagent_bench/metrics/validation/`):

| Metric | Data | Statistic | Achieved | Published |
| --- | --- | --- | --- | --- |
| SummaC-ZS | XSumFaith test (1,250) | balanced accuracy, threshold tuned on validation | 54.2 | 58.4 (Laban T2) |
| SummaC-Conv | same | same | 61.4 | 66.4 (Laban T2) |
| SummaC-ZS | same | balanced accuracy, threshold tuned on test | 57.6 | 58.4 (Laban T2) |
| SummaC-Conv | same | same | 66.5 | 66.4 (Laban T2) |
| SummaC-ZS | same | ROC AUC | 56.9 | 58.0 (Zha T2) |
| SummaC-Conv | same | ROC AUC | 70.4 | 70.3 (Zha T2) |
| AlignScore-large | same | ROC AUC | 78.1 | 75.8 (Zha T2) |
| FactCC | same | ROC AUC | 57.4 | 55.1 (Zha T2) |
| MiniCheck-FT5 | LLM-AggreFact AggreFact-XSum test (558) | balanced accuracy, threshold 0.5 | 74.3 | 74.3 (Tang 2024 T2) |

**Reason:**
*SummaC.* D-018 assumed the paper's 58.4 / 66.4 used a threshold chosen on the validation half,
following the paper's prose. With the validation-chosen threshold the port falls 4–5 points short. The
same scores agree with both published numbers when the threshold is chosen on the test half, as the
official `evaluate()` does: Conv 66.5 against 66.4 balanced accuracy, and 70.4 against 70.3 AUC.
ZS is within about one point on both. AUC needs no threshold, and it matches independently, so the
scores themselves are reproduced. The shortfall comes from the threshold protocol, and the published
table was most likely produced by the official code's test-tuned threshold.

*Others.* AlignScore and FactCC exceed their targets by 2.3 AUC points each, and MiniCheck matches
exactly. A higher reproduction is not a failure of faithfulness. Plausible sources are the numeric
stack (transformers 5, SDPA attention; D-030) and differences between our rebuilt XSumFaith split and
the one AlignScore's evaluation loaded. Neither was isolated.

**Consequences:** metric thresholds are never tuned on the benchmark's own outputs. T0 and later
topologies are compared on the raw scores. The temporary `summac` package (D-021) can now be
uninstalled.

**Source:** validation records above; `summac` 0.0.4 `benchmark.py` `evaluate()`; Laban et al. 2022
Table 2; Zha et al. 2023 Table 2; Tang et al. 2024 Table 2
**Approved:** Sameer, 2026-09-13
**Config:** none
**Supersedes:** D-018 — only its assumption that the published SummaC numbers use a validation-tuned
threshold

---

### D-033 · 2026-09-13 · T0 pipeline: Generator, T0 topology and `run_benchmark.py`

**Decision:**

| Item | Value |
| --- | --- |
| Generator prompt | template `xsum_one_sentence@v1`: D-016's instruction, a blank line, then `Example.source`; recorded in `manifest.json` under `prompt_templates` |
| Request seed | `run.seed`, sent with every request of the run (D-003) |
| T0 | registered `t0_single_agent`; one Generator call per example; `n_rounds` 1, `converged` true; wall-clock measured around the call |
| Entrypoint | `python3 src/run_benchmark.py --topology <name\|all> --backbone <name\|all> --task <name\|all> --set run.owner=<name> --set run.seed=<N>`; logic in `benchmarks/runner.py` |
| Run name | `<topology>_<task>_<backbone>`, so run ids read `YYYYMMDD_HHMMSS_t0_single_agent_tier1_xsum_qwen2.5-7b-instruct_seed0` |
| Phases | generate all outputs with vLLM running; stop vLLM; load, score and free each metric in turn; then write `metrics.csv` |
| Metric suite | `metrics.suite` = `summac, factcc, alignscore, minicheck, rouge_l, bertscore` (D-022; `summac` emits both SummaC variants) |
| `metrics.csv` columns | `run_id, output, prompt_tokens, completion_tokens, total_tokens, wall_clock_s, n_rounds, converged, n_messages, example_id, source_words, finish_reason, hit_length_cap, blank_output`, then every metric key |
| Blank output | row kept with `blank_output` true and empty metric cells; counted in `summary.json` (D-030) |
| `summary.json` additions | `n_examples, n_blank_outputs, length_cap_rate, prompt_tokens, completion_tokens, total_tokens, generation_wall_clock_s, mean_example_wall_clock_s, metric_means` |
| `manifest.json` additions | `cell`, the backbone's registry row, `prompt_templates`, `metric_suite`, `metric_keys`, `n_examples` |
| vLLM server log | the system temp directory, `factagent_vllm_<run_id>.log`, keeping the run folder at its five files |
| `Message.finish_reason` | new optional field, so D-012's per-response finish reason survives into the trace |

**Reason:** each item implements an earlier decision: D-003 seeds, D-012 cap reporting, D-016
prompt, D-020 sequential requests, D-022 metrics, D-030 blank outputs, D-031 results folder.
Separate generation and scoring phases are forced by GPU memory: the NF4 backbone reserves about
18 GiB (weights plus KV cache), and the scorers need several GiB more.

**Known limitations:**
- Outputs live in memory until scoring ends. A crash during scoring loses that run's generations,
  and the cell is re-run. The failure is still recorded in `summary.json`.
- A run from an uncommitted working tree is marked `dirty` and may not be cited (AGENTS §3). Commit
  before the seeds whose numbers will be reported.
- `run_matrix.csv` does not exist yet, so run ids are not yet written back to a matrix row.
- `peak_vram_gib` in `summary.json` covers the scoring process only. vLLM runs in its own process.

**Source:** D-003, D-012, D-016, D-020, D-022, D-030, D-031; AGENTS.md §3, §4.3, §4.4
**Approved:** Sameer, 2026-09-13 (go-ahead to build and run the Qwen seed-0 check)
**Config:** `src/configs/base.yaml` (`metrics.suite`); `src/configs/data/tier1_xsum.yaml`
**Supersedes:** —

---

### D-034 · 2026-09-13 · vLLM is stopped as a whole process group

**Decision:** `VLLMServer` starts vLLM in its own session (`start_new_session=True`). Stopping it
sends SIGTERM to the whole process group, escalates to SIGKILL after the grace period, and SIGKILLs
anything still in the group once the API server has exited, logging a warning if something was left.

**Reason:** Interrupting the first full T0 run during vLLM startup (2026-09-13, run
`20260913_170212_t0_single_agent_tier1_xsum_qwen2.5-7b-instruct_seed0`, status `failed`, 0 rows)
stopped the API server process, but its `VLLM::EngineCore` child survived and held 22,302 MiB of GPU
memory until it was killed by hand. Scoring could not have loaded after it, and every later run would
have failed to start. A CPU test now starts a real parent that forks a child which outlives SIGTERM,
and asserts `stop()` kills both.

**Source:** `nvidia-smi --query-compute-apps` after the interrupt, 2026-09-13; `src/tests/test_serving.py`
**Approved:** — (bug fix)
**Config:** none
**Supersedes:** —

---

### D-035 · 2026-09-13 · Tier 1 CNN/DailyMail: source, filtering, sample seed and duplicate removal

**Decision:**

| Parameter | Value |
| --- | --- |
| `data.name` | `tier1_cnndm` |
| `data.hf_path` | `abisee/cnn_dailymail` |
| `data.hf_revision` | `96df5e686bee6baa90b8bee7c28b81fa3fa6223d` |
| `data.hf_config` (new field, default `null`) | `3.0.0`, the non-anonymized version |
| `data.split` | `test` |
| `data.n_samples` / `n_strata` / `stratify_by` | `500` / `3` / `whitespace_words` (D-002) |
| `data.sample_seed` | `123` |
| `data.min_source_words` | `20` |
| `data.max_source_words` | `null` |
| `data.dedupe_sources` (new field, default `false`) | `true`: rows with identical article text keep only the lowest `id` |
| Trainable splits | none; evaluation-only (AGENTS.md §4.2) |

Order: remove duplicates → filter by length → compute terciles → draw. Both steps log before → after
counts.

**Reason:**

*Why 3.0.0.* The dataset card: "Version 3.0.0 provided a non-anonymized version of the data, whereas
both the previous versions were preprocessed to replace named entities with unique identifier
labels." Entity labels such as `@entity5` would reach the backbones and the NLI-based metrics as
literal text. See et al. 2017 §4 also "operate directly on the original text (or non-anonymized
version of the data)".

*Why these filtering values — measured on the test split at this revision, 2026-09-13.* 11,490 rows,
11,490 unique IDs, no empty articles or highlights. Article whitespace words: min 55, median 613,
mean 683.5, p99 1,689, max 1,954; 30.7% exceed 800 words, none exceed 2,000. A minimum of 20 removes
**0 rows** and the tercile boundaries are **484 / 772** words with or without it. It is kept for the
same reason as XSum's (D-005): it guards against degenerate rows at no cost, and one threshold for
Tier 1 is easier to defend than two. No maximum, for D-005's reasons; D-036 shows no truncation is
needed.

*Why `sample_seed` 123.* D-005's only requirement is that it is not 0, 1 or 2. Reusing it keeps one
sampling seed across the project; the samples are independent anyway because the pools differ.

*Why remove duplicates.* Two pairs of rows carry identical article text and identical highlights
under different IDs: `5c0c00dcd3a745b98a380431609355658b9e4163` / `ac5f7eb411c744562e9ff10c537288b3a125610c`
(169 words) and `26252d601e52ff5ffabde202bc4883ee24b4ba49` / `5e7b53548bb3a7998b9ed67d23bb3507ecef8ee0`
(1,678 words). If both copies were drawn, one document would count twice in every paired
comparison. Keeping the lowest ID follows D-006's rule that the draw depends on the set of rows, not
on upstream row order. Expected effect: 11,490 → 11,488; boundaries are recomputed at freeze. The
field defaults to `false`, so XSum's configuration and frozen sample are unchanged.

**Redistribution:** the card states `apache-2.0`. Whether that covers the CNN and Daily Mail article
text was not verified. As with XSum (D-006), only IDs are committed.

**Source:** `abisee/cnn_dailymail` dataset card and file listing at the pinned revision, checked
2026-09-13; See et al. 2017 (arXiv 1704.04368) §4, read via ar5iv HTML 2026-09-13; split statistics
measured 2026-09-13 with `DatasetAdapter`'s own filter and partition code; D-002, D-005, D-006
**Approved:** Sameer, 2026-09-13
**Config:** `src/configs/data/tier1_cnndm.yaml` (to be created), with the ID list in
`src/configs/data/tier1_cnndm_sample.yaml`
**Supersedes:** —

---

### D-036 · 2026-09-13 · Serving context lengths cover XSum and CNN/DailyMail: Qwen 3,399, Mistral 3,770, Llama 3,395

**Decision:**
Each backbone keeps **one** `max_model_len` in `model_registry.csv`, now set to cover every dataset
added so far: the longest prompt, counted with that backbone's tokenizer and chat template, plus
D-012's 256-token cap (the D-013 rule). For CNN/DailyMail the maximum is taken over **all 11,490
test rows**, not only the frozen 500, so any sample fits without re-measuring.

| Backbone | CNN/DM prompt median | p99 | max | new `max_model_len` | old (XSum) | position limit |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | 817 | 2,210 | 3,143 | **3,399** | 2,809 (D-013) | 32,768 |
| Mistral-7B-Instruct-v0.3 | 871 | 2,415 | 3,514 | **3,770** | 3,189 (D-017) | 32,768 |
| Llama-3.1-8B-Instruct | 812 | 2,180 | 3,139 | **3,395** | 2,738 (D-017) | 131,072 |

Under the old values 8 / 3 / 6 CNN/DM test rows would not fit. Mistral's HuggingFace template and
`mistral_common` 1.11.7 again gave identical counts.

**Timing:** the registry is edited only after the Mistral and Llama XSum seeds 0–2 finish, so every
XSum seed of a backbone runs under the same serving settings. Before editing, the counts are re-run
with D-037's instruction (they were measured with D-016's XSum instruction as a stand-in, one word
different), and the registry takes the re-measured values.

**Reason:** a single length per backbone keeps the registry schema and serving code unchanged. The
alternatives were rejected: per-dataset lengths need a registry and launcher change for a
difference of about 600 tokens; truncation would affect only 17 row-backbone pairs but reintroduce
D-005's risk of references citing text the model never saw.

**Not yet verified:** that vLLM starts at these lengths on the A10G with NF4 weights. To be checked
with `src/check_backbone.py` before the first CNN/DM smoke test.

**Source:** prompt token counts measured 2026-09-13 on the pinned CNN/DM test split with each
backbone's tokenizer at its registry revision; D-012, D-013, D-017
**Approved:** Sameer, 2026-09-13 (option A: one length per backbone covering all datasets)
**Config:** `src/model_registry.csv`
**Supersedes:** D-013 and D-017 (their values; the measurement rule stands), effective when the
registry is edited

---

### D-037 · 2026-09-13 · CNN/DailyMail prompt: "Summarize the following article in three sentences:"

**Decision:**
For CNN/DailyMail the generation step sends one user message: the line `Summarize the following
article in three sentences:`, a blank line, then the article. No system message, no examples. The
template is `cnndm_three_sentences@v1`, registered as `TEMPLATES["tier1_cnndm"]` in the Generator
module and recorded in each manifest. The layout matches D-016. `max_tokens` stays 256 (D-012).

**Reason:**
*Precedent for three sentences.* Goyal et al. 2022 §2 use "Article: {{ article }} Summarize the above
article in N sentences." and Appendix A sets "N = 3 for CNN and DailyMail"; they report that
summaries "followed the given sentence length constraint 98% of the time". Zhang et al. 2023 §3.1:
"For CNN/DM, we solicit LLM summaries with the following prompt template “ Article: [article].
Summarize the article in three sentences. Summary: ” For XSUM, we modify the prompt template to
summarize in one sentence to match the style of the reference summaries." The one-sentence XSum
wording of D-016 therefore has the same precedent pattern.

*Reference format.* See et al. 2017 §4: "multi-sentence summaries (3.75 sentences or 56 tokens on
average)". Measured on the test split 2026-09-13: highlight lines median 4, mean 3.9; nltk sentences
median 4, mean 3.8; words median 51.

*Why three rather than four.* Both cited setups use three; four has no precedent we have read.
Disclosed for completeness: Goyal et al. Appendix A prompt the T0 model with "Summarize the article
below in 3 to 4 sentences?"; that was their prompt for a different model, not their standard one.

*Instruction placement.* Both papers put the article first; this project keeps the instruction
first, as in D-016, so the layout does not vary between datasets.

**Known trade-off:** outputs will run about one sentence shorter than the median reference, which may
lower ROUGE-L recall. It applies equally to every topology and backbone, so comparisons are
unaffected. The smoke test reports the length-cap rate and output sentence counts.

**Source:** Goyal, Li & Durmus 2022 (arXiv 2209.12356) §2 and Appendix A; Zhang et al. 2023 (arXiv
2301.13848) §3.1; See et al. 2017 §4 — all read via ar5iv HTML 2026-09-13; highlight statistics
measured 2026-09-13; D-012, D-016
**Approved:** Sameer, 2026-09-13
**Config:** Generator prompt template in `src/component/factagent_bench/agents/generator.py`,
versioned in the run manifest
**Supersedes:** —

---

### D-038 · 2026-09-13 · The Hub loader lives in `DatasetAdapter`; CNN/DailyMail highlights are kept verbatim

**Decision:**
1. `DatasetAdapter._load_raw` is concrete: `load_dataset(hf_path, name=hf_config, revision=hf_revision,
   split=split, token=False)`. `XSumAdapter` loses its copy; dataset subclasses implement only
   `_map_row`. Tests still override `_load_raw` with offline fixtures.
2. CNN/DailyMail loads through the Hub config `3.0.0` (D-035's `hf_config`), not a `data_files`
   path to the test parquet.
3. `reference` is the `highlights` string unchanged, one highlight per line.

**Reason:**
1. XSum and CNN/DailyMail load identically apart from the config name, and AGENTS.md §7.1 treats
   duplicated logic between two implementations as a bug. For XSum the call is unchanged:
   `name=None` is `load_dataset`'s default.
2. `datasets` 5.0.1 prepares every split of a config before selecting one
   (`load.py` calls `download_and_prepare` without a split; the parquet builder downloads all of
   the config's `data_files`), so this costs a one-time 837,094,602-byte download (the file
   listing at the pinned revision) instead of the 30,000,471-byte test file. Accepted to keep one
   loading path for every dataset and no file layout in config.
3. Changing the reference text would change what ROUGE-L and BERTScore compare against; outputs
   are likewise recorded unchanged (D-033).

**Source:** AGENTS.md §7.1; `datasets` 5.0.1 source (`load.py`, `packaged_modules/parquet/parquet.py`),
read 2026-09-13; Hub file listing for `abisee/cnn_dailymail` at `96df5e68`
**Approved:** Sameer, 2026-09-13
**Config:** `src/configs/data/tier1_cnndm.yaml`
**Supersedes:** —

---

### D-039 · 2026-09-13 · Serving context length 32,768 for every backbone

**Decision:**
`model_registry.csv` sets `max_model_len` to **32,768** for Qwen2.5-7B-Instruct,
Mistral-7B-Instruct-v0.3 and Llama-3.1-8B-Instruct. The value is no longer measured per dataset.
Applied on the CNN/DailyMail branch now: Kartik and Siddhanth run their XSum seeds on their own
machines from `main`, so the change reaches them only when merged.

**Reason:**
*What the setting does in vLLM 0.27.1 (source read 2026-09-13).* `max_model_len` is the largest
request (prompt plus completion) the server accepts. The KV-cache pool is sized from available
memory alone — `num_blocks = int(available_memory // page_size // num_layers)` in
`v1/core/kv_cache_utils.py` (`get_num_blocks`) — and does not depend on `max_model_len`. At startup,
`check_enough_kv_cache_memory` raises if that pool cannot hold one request of `max_model_len`
tokens. So a larger value does not change memory reserved or, with requests sent one at a time
(D-020), the generated text; it only has to fit in the pool.

*Correction.* D-013's reason "A larger value would reserve KV-cache capacity no request uses", which
D-017 and D-036 relied on, is wrong for this vLLM version for the reason above.

*Why 32,768.* It is the model's own limit (`max_position_embeddings`) for Qwen2.5-7B-Instruct and
Mistral-7B-Instruct-v0.3, and within Llama-3.1-8B-Instruct's 131,072. KV cache for one request at
this length, computed from each `config.json` (2 × layers × KV heads × head dim × 2 bytes per token):
Qwen 1.75 GiB, Mistral 4.00 GiB, Llama 4.00 GiB. Llama's own default of 131,072 would need
16.00 GiB for one request, which is unlikely to fit beside the weights on a 24 GiB A10G (D-033
records about 18 GiB reserved in total). One value for all three backbones covers every dataset
measured so far (longest CNN/DM prompt plus 256: 3,770 tokens, D-036) and leaves room for the longer
multi-round prompts of T1–T4 without re-measuring. Every backbone still reads every input uncut, with
the same 256-token completion cap (D-012).

**Not yet verified:** that vLLM starts at 32,768 on the A10G for each backbone
(`src/check_backbone.py`). The Qwen XSum results (D-033 runs) were produced at 2,809; by the source
above the outputs should be identical at 32,768, which has not been tested.

**Source:** vLLM 0.27.1 `v1/core/kv_cache_utils.py` (`get_num_blocks`, `check_enough_kv_cache_memory`)
and `config/model.py` (`_get_and_verify_max_len`), read 2026-09-13; each backbone's `config.json` at
its registry revision; D-012, D-020, D-033, D-036
**Approved:** Sameer, 2026-09-13
**Config:** `src/model_registry.csv`
**Supersedes:** D-013, D-017, D-036 (context-length values; D-013's memory reason is corrected above)

---

### D-040 · 2026-09-13 · 32,768-token serving verified on the A10G for all three backbones

**Finding:** `src/check_backbone.py` served each backbone at `max_model_len` 32,768 (NF4 via
bitsandbytes, vLLM's default `gpu_memory_utilization`) and got a reply with `finish_reason=stop`.
Figures from each vLLM server log, 2026-09-13:

| Backbone | Available KV cache memory | GPU KV cache size | Max concurrency at 32,768 | Check wall time |
| --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | 12.35 GiB | 231,200 tokens | 7.06x | 197 s |
| Mistral-7B-Instruct-v0.3 | 15.34 GiB | 125,680 tokens | 3.84x | 177 s |
| Llama-3.1-8B-Instruct | 12.37 GiB | 101,328 tokens | 3.09x | 198 s |

Llama's pool of 101,328 tokens is below its own 131,072-token default, so vLLM's startup check
would have refused the unset default on this GPU, as D-039 expected. GPU memory returned to 0 MiB
after each check.

**Source:** `/tmp/factagent_vllm_<backbone>.log` and the check output, 2026-09-13; D-039
**Approved:** — (verification of D-039)
**Config:** `src/model_registry.csv`
**Supersedes:** —

---

### D-041 · 2026-09-27 · Quantization confirmed by Dr. Jafari; D-008 is final

**Decision:**
Dr. Jafari confirmed the quantization proposed in Q-006: bitsandbytes 4-bit NF4 with double
quantization for serving (vLLM 0.27.1, D-008) and for T5 QLoRA/GRPO training. D-008 is no longer
provisional. No setting changes.

**Reason:** D-008 was approved provisionally, pending this confirmation.

**Source:** Dr. Jafari, confirmation relayed by Sameer on 2026-09-27; Q-006; D-008
**Approved:** Dr. Jafari; recorded by Sameer, 2026-09-27
**Config:** `requirements.txt`; `src/model_registry.csv` (`quantization`)
**Supersedes:** D-008 — only its provisional status

---

### D-046 · 2026-10-05 · T5 is trained with GRPO only

**Decision:**
T5 is trained with GRPO (Shao et al. 2024) on QLoRA adapters over the 4-bit NF4 base (D-008), as
the proposal specifies. No second training method is planned: offline DPO on metric-ranked samples
and a SCRPO-style critique-and-refine preference run were considered and not adopted. If GRPO does
not fit the A10G at a defensible group size (Q-004), the proposal's own fallback applies (proposal
§7 item 9), and a new entry records it.

**Reason:** GRPO is the method the proposal and H5 are written around, and it needs no value
network, which matters on 24 GB. One method keeps T5 to a single, citable recipe. The SCRPO-style
alternative and its literature are recorded in the literature review
(`reports/Latex_report/FactAgent_Bench_Report.tex`, Related Work, "Training for factual
consistency") so the choice can be revisited with a new entry.

**Source:** proposal §1 objective 4 and §4 Phase 3.5; Shao et al. 2024 (Q-004); literature review
(`reports/Latex_report/FactAgent_Bench_Report.tex`), Related Work: "GRPO"
**Approved:** Sameer, 2026-10-05
**Config:** `src/configs/rl/grpo_xsum.yaml` (to be created with the `rl/` module)
**Supersedes:** —

---

### D-047 · 2026-10-05 · T5 scope: standalone only, three backbones, XSum then ASQA; H5b and H5c move to future work

**Decision:**

| Item | Value |
| --- | --- |
| What T5 is compared with | T0, T1, T2, T3 and T4 results on the same backbone, the same frozen evaluation sample, the same metrics and seeds |
| Re-running T5 inside T1–T4 | **Not done.** H5b (train and orchestrate) and H5c (its generality) move to future work. |
| Backbones trained | All three: Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, Qwen2.5-7B-Instruct |
| Training datasets | XSum train split, then ASQA train split |
| Fine-tunes | 6 (3 backbones × 2 datasets) |
| Deep/shallow tracks | Removed. Every backbone gets the same treatment. |
| Order | All three XSum runs first. ASQA runs start only after the ASQA loader, ALCE metrics, ALCE reward and T0–T4 ASQA results exist. |
| Still recorded | Token cost and latency per example (AGENTS §5) and one-time training GPU-hours, so H5a's break-even request volume is computable |
| Tier discipline | Unchanged: only the XSum and ASQA train splits are trainable; CNN/DM, SAMSum and ELI5 are evaluation-only (transfer checks); Tier 3 is never trained on |

**Reason:** Instructor Reviews #1–#3 asked for a written T5 scope decision. The proposal's re-entry
runs (Weeks 8–10) are the largest block of T5 work, and the schedule has about nine weeks to the
2026-12-08 submission. Training all three backbones instead of one deep-track backbone gives H5a on
three model families, which the closest prior work (SCRPO, Qwen only) lacks. Dropping H5b removes
the least-explored contribution, and the paper says so as a limitation and future work.

**Consequences:**
- `DatasetAdapter.assert_trainable(split, track)` checks deep/shallow tracks; the track concept
  must be removed or redefined (shared-core change, separate PR with review).
- Six `run_matrix.csv` rows with owners and GPU-hour estimates are needed before the first run
  (AGENTS §12.4).
- T5 on ASQA has no comparison until T0–T4 run on ASQA.

**Source:** proposal §1 objective 4, §4 Phase 3.5, §5, §7 items 9–11; Instructor Review #3
(2026-10-04); literature review (`reports/Latex_report/FactAgent_Bench_Report.tex`), Related
Work: "Training for factual consistency" and "The gap"
**Approved:** Sameer, 2026-10-05 (to be communicated to Dr. Jafari)
**Config:** `src/configs/rl/` (to be created); `src/run_matrix.csv` (to be created)
**Supersedes:** — (replaces the proposal's deep/shallow two-track design and Weeks 8–10 re-entry
plan, neither of which had a D-entry)

---

### D-048 · 2026-10-05 · T5 XSum reward is AlignScore; MiniCheck is the held-out judge

**Decision:**
The GRPO reward for T5 on XSum is the registered `alignscore` metric (AlignScore-large, `nli_sp`,
D-023) scored against the source article, used through `metrics/` and never reimplemented
(AGENTS §4.6). Its output range is [0, 1]. MiniCheck (D-024) is the held-out judge: T5 claims rest
on MiniCheck, together with human evaluation and Tier 3. T5's AlignScore numbers are still
reported, labelled as the training reward. This narrows D-045 for T5 only: AlignScore is not one of
T5's primary metrics, and D-045 applies unchanged to T0–T4 on XSum. SummaC-ZS and FactCC are not
used as the reward. The ASQA reward is a separate decision (open question on the ASQA reward
design).

**Reason:** D-032 shows SummaC-ZS (ROC AUC 56.9) and FactCC (ROC AUC 57.4) close to chance on
XSumFaith, so a reward built on them would push the policy almost at random with respect to
faithfulness. Instructor Review #3 names this a reward-hacking risk. AlignScore is the strongest
validated port (ROC AUC 78.1), and Gao et al. 2023 find stronger reward models overoptimize more
slowly. Training and judging with different checkers avoids the circularity of Roit et al. 2023,
who used one NLI model for both (their §3.5). MiniCheck is a separately trained model with a
different architecture (Flan-T5-Large vs RoBERTa-large), and it is the judge used by SCRPO, the
closest prior work, so T5 results are comparable with theirs. AlignScore-large (RoBERTa-large,
355M, D-023) is the lighter of the two to keep on the GPU beside the policy; the memory is still to
be measured (Q-004).

**Known limitation:** AlignScore and MiniCheck are both "is this supported by the source" checkers,
so both may favour short or copied text. Length and extractiveness are monitored during training
(open question on training monitors), and human evaluation remains the final check.

**Source:** D-023, D-024, D-032, D-045; Instructor Review #3 (2026-10-04); Roit et al. 2023 §3.5;
Gao et al. 2023; Hu et al. 2025 (SCRPO); literature review
(`reports/Latex_report/FactAgent_Bench_Report.tex`), Related Work: "Training for factual
consistency" and the AlignScore and MiniCheck paragraphs
**Approved:** Sameer, 2026-10-05
**Config:** `src/configs/rl/grpo_xsum.yaml` (to be created)
**Supersedes:** — (replaces the proposal's Week 4 wording "SummaC/FactCC entailment"; no earlier
D-entry)

---

### D-049 · 2026-10-05 · XSum reward has no ROUGE-L term; a length floor is a contingency only

**Decision:**
The T5 XSum reward is the AlignScore term alone (D-048) plus GRPO's KL penalty. The proposal's
ROUGE-L-against-reference term is dropped. A length floor is **not** part of the initial reward. It
is switched on only if the training monitors show outputs getting shorter (the trigger and the
floor value are open, under the training-monitor question). If a second reward term is ever added,
each term is normalized separately before combining (GDPO), never summed and then
group-normalized. This answers and closes Q-005.

**Reason:** In Maynez et al. 2020 (Table 2), 73.1% of XSum gold summaries contain extrinsic
hallucinations. A ROUGE-L reward against those references pays the policy for reproducing
unsupported content, working against the entailment term. ROUGE is also a weak training objective
compared with learned preferences (Stiennon et al. 2020). Roit et al. 2023 used no length or ROUGE
term. Their small policy did collapse to short summaries (§5), which is why the length floor is
kept as a contingency rather than dropped. GDPO (Liu et al. 2026) shows that summing terms before
GRPO's group normalization loses reward resolution, which is the mechanism behind AGENTS §4.6's
mixed-scales warning.

**Known deviations from Roit et al. (for the paper's limitations section):**
- Their reward model is an 11B T5-XXL NLI. Ours is AlignScore-large (355M); a model that size
  cannot share 24 GB with the policy and its rollouts.
- Their optimizer is actor-critic with GAE; ours is GRPO (D-046).
- Their KL anchor is a task-supervised model; ours is the instruction-tuned base.

**Source:** Q-005; Maynez et al. 2020 Table 2 (full text); Stiennon et al. 2020; Roit et al. 2023
§2.1, §5 (full text); Liu et al. 2026 (GDPO); literature review
(`reports/Latex_report/FactAgent_Bench_Report.tex`), Related Work: "RL from entailment feedback"
**Approved:** Sameer, 2026-10-05
**Config:** `src/configs/rl/grpo_xsum.yaml` (to be created)
**Supersedes:** — (closes Q-005)
### D-042 · 2026-09-30 · Tier 1 SAMSum: source, filtering and frozen sample

**Decision:**

| Parameter | Value |
| --- | --- |
| `data.name` | `tier1_samsum` |
| `data.hf_path` | `knkarthick/samsum` |
| `data.hf_revision` | `6b929ff10edec703164e3ddb2e94aae058c9ab5f` |
| `data.hf_config` | `null` |
| `data.split` | `test` |
| `data.n_samples` / `n_strata` / `stratify_by` | `500` / `3` / `whitespace_words` (D-002) |
| `data.sample_seed` | `123` (D-035) |
| `data.min_source_words` | `20` (D-005, D-035) |
| `data.max_source_words` | `null` |
| `data.dedupe_sources` | `true` |
| Trainable splits | none; evaluation-only (proposal §2; AGENTS.md §4.2) |

The sample was drawn on 2026-09-30 and is frozen in `tier1_samsum_sample.yaml`. A second draw
from the same config reproduces it exactly.

**Reason:**

*Why this repository.* The proposal's source, `Samsung/samsum`, returns HTTP 401 and is absent
from Hub search (checked 2026-09-30). The authors' release is still distributed as an arXiv
ancillary file (`arxiv.org/src/1911.12237v2/anc/corpus.7z`, 2,944,100 bytes, sha256
`a97674c66726f66b98a08ca5e8868fb8af9d4843f2b05c4f839bc5cfe91e8899`). `knkarthick/samsum` at the
pinned revision was compared with it row by row. Test split: the same 819 IDs, all 819 summaries
identical, and all 819 dialogues identical except line endings (724 original dialogues use `\r\n`;
the copy uses `\n`). Validation: 818 rows, identical on the same terms. The Hub copy loads through
the existing `DatasetAdapter._load_raw` (D-038); the arXiv archive would need a second loading
path and a 7z dependency.

*Why these filtering values — measured on the test split, 2026-09-30.* 819 dialogues, none empty,
no duplicate dialogue text. Dialogue whitespace words: min 9, median 74, max 516. The Tier 1
minimum of 20 words is kept for consistency with XSum and CNN/DailyMail; unlike those datasets it
removes non-degenerate rows here: 819 → 774 (45 short dialogues, 5.5%). Length boundaries on the
filtered pool: 54 / 109 words; stratum sizes 262 / 255 / 257. `dedupe_sources` has no effect on
this split and is set as for CNN/DailyMail. `sample_seed` 123 follows D-035.

*IDs.* Test IDs are strings of digits, some with a suffix such as `-1`; 12 of the 500 sampled IDs
carry one. They load as strings and are stored quoted (D-006).

*Serving context.* Longest sampled prompt under D-043's wording, with each backbone's tokenizer and
chat template: Qwen 738, Mistral 801, Llama 744 tokens. With the 256-token cap (D-012) every prompt
fits D-039's 32,768.

**Known risks:**
- The factuality metrics were validated on news (D-032). Dialogue input — one `Speaker: message`
  turn per line, with placeholders such as `<file_gif>` — is untested for them, and nltk sentence
  splitting on unpunctuated chat lines is unverified. A sample of scored outputs is checked by hand
  after the first run.
- Redistribution: the release is licensed CC BY-NC-ND 4.0 (`licence.txt` in the arXiv archive). As
  with XSum (D-006), only IDs are committed. Whether model outputs committed under `results/` count
  as derivatives under the ND term is not resolved; to be confirmed with Dr. Jafari before public
  release.

**Source:** Gliwa et al. 2019 (ACL Anthology D19-5409); arXiv 1911.12237v2 ancillary `corpus.7z`
(`README.txt`, `licence.txt`, `test.json`, `val.json`); `knkarthick/samsum` at the pinned
revision; split statistics and the row-by-row comparison measured 2026-09-30; prompt token counts
measured 2026-09-30 at each backbone's registry revision; D-002, D-005, D-006, D-012, D-035, D-038,
D-039
**Approved:** Sameer, 2026-09-30 (500 samples; minimum 20 words)
**Config:** `src/configs/data/tier1_samsum.yaml`, with the ID list in
`src/configs/data/tier1_samsum_sample.yaml`
**Supersedes:** —

---

### D-043 · 2026-09-30 · SAMSum prompt: "Generate a summary of the following dialogue snippet:"

**Decision:**
For SAMSum the generation step sends one user message: the line `Generate a summary of the
following dialogue snippet:`, a blank line, then the dialogue. No system message, no examples, no
length instruction. The template is `samsum_dialogue_snippet@v1`, registered as
`TEMPLATES["tier1_samsum"]` in the Generator module and recorded in each manifest. `max_tokens`
stays 256 (D-012).

**Reason:**
*Precedent.* Ramprasad, Ferracane & Lipton 2024 §2.2 generate SAMSum and DialogSum summaries
zero-shot with GPT-4 and Alpaca-13B: "we use the default settings and prompt zero-shot using the
following template to generate summaries: Generate a summary of the following dialogue snippet:
{{Dialogue}}". Their study measures the faithfulness of LLM dialogue summaries, which is this
project's question on this dataset. Their use of default settings matches D-011, and they chose
zero-shot "to better understand the model's inherent capabilities", which is T0's role.

*Layout.* Their template places the dialogue after the instruction on the same line. This project
keeps D-016's layout, instruction then a blank line, as D-037 did for CNN/DailyMail, so the layout
does not vary between datasets. The wording is theirs, unchanged.

**Considered and rejected:** Laskar et al. 2023, Appendix L, Table 27: "Write a very short and
concise summary of the following dialogue in not more than 20 words: [DIALOGUE]". It controls
length, as D-016 and D-037 do for the news datasets, but it comes from a broad ChatGPT benchmark
rather than a faithfulness study, and ChatGPT exceeded its word limit on 56.4% of SAMSum outputs
(their Table 18).

**Known trade-off:** unlike D-016 and D-037, the prompt sets no length. Outputs may run longer than
the references (filtered test pool: median 19 words, mean 20.6), which can lower ROUGE-L and
BERTScore precision and raises completion token cost (H4). It applies equally to every topology and
backbone, so comparisons within SAMSum are unaffected; output length and the length-cap rate are
reported.

**Source:** Ramprasad, Ferracane & Lipton 2024, ACL (2024.acl-long.677; arXiv 2406.03487) §2.2;
Laskar et al. 2023, Findings of ACL (2023.findings-acl.29; arXiv 2305.18486) Appendix L, Tables 18
and 27 — both read 2026-09-30; reference lengths measured 2026-09-30; D-011, D-012, D-016, D-037
**Approved:** Sameer, 2026-09-30 (option A)
**Config:** Generator prompt template in `src/component/factagent_bench/agents/generator.py`,
versioned in the run manifest
**Supersedes:** —

---

### D-050 · 2026-10-06 · A blank completion receives GRPO reward 0.0

**Decision:**
During T5's GRPO training, a completion that is empty or whitespace-only receives a reward of
**0.0** and is never passed to the reward's metric. Every other completion is scored by the
metric as usual (D-048).

**Reason:** `Metric.score()` refuses blank predictions: "A blank generated output is never
scored" (`metrics/base.py`). The reward still needs one value per completion. AGENTS.md §4.6
requires one float per completion and no `None`, which rules out the alternative TRL 1.14.1
offers: a reward of `None`, which leaves the completion out of its group's mean and gives it zero
advantage (`trl/trainer/grpo_trainer.py`, `_calculate_rewards` and the unscorable mask). 0.0 is
the bottom of AlignScore's [0, 1] output range (D-023), so GRPO never prefers a blank to a real
summary, and the policy is pushed away from blanks. No paper found sets this value; it is a
deliberate default (AGENTS.md §12.1, reason 4).

**Trade-off:** a blank ties with a completely unsupported summary rather than ranking below it,
and the constructed value enters its group's mean and standard deviation. The blank rate is to be
logged at every training step (training-monitor question) so its effect is visible.

**Source:** `src/component/factagent_bench/metrics/base.py` (module docstring and
`_check_inputs`); TRL 1.14.1 `trl/trainer/grpo_trainer.py`, read 2026-10-06; AGENTS.md §4.6,
§12.1; D-023; D-048
**Approved:** Sameer, 2026-10-06
**Config:** `reward.blank_reward` (`src/component/factagent_bench/config/reward.py`, dataclass
default); `src/configs/rl/grpo_xsum.yaml` once created
**Supersedes:** —

---

### D-051 · 2026-10-06 · T1 Self-Refine follows Madaan et al. (2023): up to 4 rounds, few-shot feedback and refine, no system prompt

**Decision:**

1. **Up to 4 rounds.** One round is one feedback step plus one refine step. This adopts Self-Refine's
   general limit ("up to a maximum of 4 iterations", Madaan et al. 2023, §3.1). The paper never
   evaluated summarization, so this is its general cap carried over, not a summarization-specific
   finding. It replaces the proposal's "up to 3 rounds".
2. **Few-shot feedback and refine prompts**, as in the paper (§3.1, App. S). Every demonstration
   comes from the XSum **train** split, never the evaluation sample (which is drawn from the test
   split, D-002, D-006).
3. **No system prompt for T1.** Every T1 call is a single user message, as T0's is (D-016).

| Item | Value |
| --- | --- |
| Draft (round 0) | the Generator's T0 call, unchanged: `xsum_one_sentence@v1` (D-016). The first draft is the T0 baseline, matching the paper's comparison against the same model without refinement |
| Feedback | role `feedback`, template `xsum_self_feedback@v1`: "List each phrase in the summary that the article does not support, quoting it exactly, one per line. If the article supports the whole summary, reply with only NONE." Sees the article and the latest summary |
| Refine | role `refiner`, template `xsum_self_check_revise@v2`: "Rewrite the summary using the feedback. Reply with only the rewritten one-sentence summary." Sees the article and every earlier summary with its feedback, oldest first (paper §2). v1's "check … then give a corrected summary" wording is dropped |
| Loop | draft → feedback → stop if NONE → otherwise refine → repeat; stops after the 4th refine with no further feedback call. At most 9 model calls per example |
| Stop signal | the whole feedback reply is `NONE`, ignoring case, surrounding whitespace, a trailing full stop, and quote or emphasis marks; anything else is feedback |
| Output | the latest summary: the draft or the last rewrite (never the feedback) |
| `converged` | true only when the loop stopped on NONE; false when it reached 4 rounds |
| `n_rounds` | rounds actually run, counted as feedback calls made (1 to 4); a round that ended on NONE counts |
| Token cost | summed over every call |
| Demonstrations | 3, provisional (see Open): XSum train IDs `32549602`, `38537239`, `36133214`. The feedback prompt sends all three; the refine prompt sends the two with a rewrite. For `32549602` and `36133214` the summary under review is XSum's own reference summary, which contains unsupported phrases; the feedback quotes them and the rewrite uses only the article. For `38537239` the summary is written by us to be fully supported, and the feedback is NONE |
| Roles and backbone | the three roles share one serving client: this is self-refinement. The topology decides which role speaks; no role chooses its prompt from `round_index` |
| Datasets | XSum only. CNN/DailyMail has no T1 templates until its demonstrations are chosen from its own train split; building T1 for it fails with an `AgentError` |

**Reason:** T1 previously ran a fixed second call with a zero-shot "check and correct" prompt and
no feedback step, which is not Self-Refine as published. A reviewer comparing T1 to Madaan et al.
would flag the missing feedback step, the missing history, the fixed round count and the zero-shot
prompts. Keeping round 0 identical to T0 makes the draft the T0 baseline, so any T1 gain is
attributable to the refinement loop.

**Open:**
- How many demonstrations to use. The paper used 2–6 depending on the task. Three is provisional;
  changing the set is a new template version.
- The demonstration summaries, feedback and rewrites need a second reader before the first cited
  run.
- Numbering, to confirm with Kartik before merge. As of 2026-10-06 the remote branches already
  use D-042–D-043 (`datasets-tier1-samsum`), D-045 (`primary-metrics-xsum`), D-046–D-049
  (`t5-rl-decisions`) and D-050 (`rl-reward`), so T1 takes D-051 and D-052. T2's code
  (`T2Script`) cites D-043, D-044 and D-047, which clash with those entries and with nothing here;
  T2 needs numbers from D-053 on.

**Source:** Madaan et al. (2023), *Self-Refine: Iterative Refinement with Self-Feedback*, §2, §3.1,
App. S; D-002, D-006, D-016
**Approved:** — (pending team review)
**Config:** `src/configs/base.yaml` (`topology.max_rounds: 4`); prompts in
`src/component/factagent_bench/agents/self_refine.py`
**Supersedes:** the proposal's "up to 3 rounds" for T1. Earlier T1 code cited D-042 for its prompt,
but D-042 is the SAMSum entry; no logged entry is superseded.

---

### D-052 · 2026-10-06 · The nine T1 runs made before D-051 are superseded, kept as a possible one-step ablation

**Decision:**
The nine T1 XSum runs below used the design D-051 replaces, and are **superseded**. They are
**not deleted**, and no T1 result in the paper is cited from them. We may keep them as a
**one-step ablation**: a single zero-shot "check and correct" call after the T0 draft, with no
feedback step and no loop.

The old design, as these runs recorded it in `manifest.json`:

| Item | Old design (these runs) | D-051 |
| --- | --- | --- |
| Roles | `generator` only | `generator`, `feedback`, `refiner` |
| Templates | `xsum_one_sentence@v1`, `xsum_self_check_revise@v1` | `xsum_one_sentence@v1`, `xsum_self_feedback@v1`, `xsum_self_check_revise@v2` |
| Calls per example | 2: draft, then one zero-shot check-and-correct | 2 to 9: draft, then feedback and refine until NONE or 4 rounds |
| Prompts | zero-shot | few-shot (XSum train split) |
| Saved per example | final output only | every message, in `traces.jsonl` |

| Run ID | Backbone | Seed | Code commit | Committed on |
| --- | --- | --- | --- | --- |
| `20261004_184105_t1_self_refine_tier1_xsum_mistral-7b-instruct-v0.3_seed0` | Mistral-7B-Instruct-v0.3 | 0 | `c7c4df7` | `feature/T1-topology-libraries` (`d1709f4`) |
| `20261004_191342_t1_self_refine_tier1_xsum_mistral-7b-instruct-v0.3_seed1` | Mistral-7B-Instruct-v0.3 | 1 | `c7c4df7` | `feature/T1-topology-libraries` (`d1709f4`) |
| `20261004_194653_t1_self_refine_tier1_xsum_mistral-7b-instruct-v0.3_seed2` | Mistral-7B-Instruct-v0.3 | 2 | `c7c4df7` | `feature/T1-topology-libraries` (`d1709f4`) |
| `20261004_223847_t1_self_refine_tier1_xsum_llama-3.1-8b-instruct_seed0` | Llama-3.1-8B-Instruct | 0 | `d1709f4` | `feature/T1-topology-benchmarks` (`4b2b383`) |
| `20261004_230131_t1_self_refine_tier1_xsum_llama-3.1-8b-instruct_seed1` | Llama-3.1-8B-Instruct | 1 | `d1709f4` | `feature/T1-topology-benchmarks` (`4b2b383`) |
| `20261004_232343_t1_self_refine_tier1_xsum_llama-3.1-8b-instruct_seed2` | Llama-3.1-8B-Instruct | 2 | `d1709f4` | `feature/T1-topology-benchmarks` (`4b2b383`) |
| `20261004_235811_t1_self_refine_tier1_xsum_qwen2.5-7b-instruct_seed0` | Qwen2.5-7B-Instruct | 0 | `d1709f4` | `feature/T1-topology-benchmarks` (`4b2b383`) |
| `20261005_002103_t1_self_refine_tier1_xsum_qwen2.5-7b-instruct_seed1` | Qwen2.5-7B-Instruct | 1 | `d1709f4` | `feature/T1-topology-benchmarks` (`4b2b383`) |
| `20261005_004221_t1_self_refine_tier1_xsum_qwen2.5-7b-instruct_seed2` | Qwen2.5-7B-Instruct | 2 | `d1709f4` | `feature/T1-topology-benchmarks` (`4b2b383`) |

All nine finished with `status=success` on the full 500-example XSum sample. `d1709f4` only adds
result files, so all nine ran the same T1 code.

**Telling old runs from new:** rerunning T1 does not overwrite these. Every run gets a new
`results/<run_id>/` folder, and the run writers refuse to replace an existing file. But a rerun's
folder name differs from these only in its time stamp. Select T1 runs by the run IDs above or by
`manifest.json` → `prompt_templates`, never by name pattern or "latest run": a D-051 run lists
the `feedback` and `refiner` roles and `xsum_self_check_revise@v2`.

**Reason:** D-051 changed T1 from one fixed check-and-correct call to Self-Refine as published, so
these runs no longer measure T1. They still measure a real and cheaper variant, and rerunning it
later would cost the same GPU time again, so they are kept rather than deleted.

**Open:** whether the one-step variant is reported as an ablation. If it is, it needs a name
distinct from T1 in every table, and the D-051 runs must use the same 500 examples and seeds.

**Source:** D-051; the runs' `manifest.json` and `summary.json`
**Approved:** — (pending team review)
**Config:** none changed; the old design is recorded in each run's `config.resolved.yaml` and
`manifest.json`
**Supersedes:** the nine runs above as T1 results. It corrects D-051's note that "no logged entry
is superseded": no *decision* is superseded, but these runs are.

---

### D-100 · 2026-10-15 · Multi-round topology support: a `topology` config group, `trace.jsonl` as a sixth run file, and `TopologyResult.finish_reason`

**Decision:**

1. **A `topology` config group.** `TopologyConfig` gains `max_rounds`: the maximum number of
   feedback-to-refine iterations of a multi-round topology, None for a single-pass one (an integer
   >= 1 otherwise; booleans are rejected). A topology with parameters keeps them in
   `src/configs/topology/<name>.yaml`. For each cell, the benchmark runner merges that file after
   the task config and before `--set` overrides (`load_config(..., extra_paths=...)`), so
   `config.resolved.yaml` records the group and the run can be repeated from it alone. A topology
   without such a file binds only its name and records `topology: null`, as T0 does. The runner
   refuses a config whose `topology.name` is not the cell's topology. T1's `max_rounds: 4` moves
   from `base.yaml`, where D-051 put it, to `src/configs/topology/t1_self_refine.yaml`; the value
   is unchanged.
2. **`trace.jsonl`, a sixth file in every run directory**, for every topology: one JSON line per
   message of every result, oldest first, with the keys `run_id`, `example_id`, `message_index`,
   `role`, `round_index`, `content`, `prompt_tokens`, `completion_tokens`, `total_tokens`,
   `latency_s` and `finish_reason`. It is created when the run starts and flushed on
   `logging.flush_metrics_every`, so it exists, possibly empty, on every exit path. It replaces
   the one-line-per-example `traces.jsonl` that D-051 introduced; the three runs that wrote
   `traces.jsonl` keep it. `metrics.csv` keeps the same columns in the same order.
3. **`TopologyResult.finish_reason`**, a required field: why the model stopped while writing the
   output, taken from the output's own message. A multi-round topology can end on a message that
   is not its output, such as a final feedback check, so `finish_reason`, `hit_length_cap` and
   `length_cap_rate` are now read from this field instead of from the last message in the trace.
   Metric keys and `metrics.csv` columns are unchanged.
4. **Result assembly in the `Topology` base class** (`Topology._assemble`): wall-clock time, the
   token cost summed over the whole trace, the output and its finish reason are computed once for
   every topology (AGENTS.md §7.1). T0's results are unchanged.

**Reason:** T1 is the first topology with a round budget; later multi-round topologies bind theirs
the same way (AGENTS.md §4.4). A per-topology file keeps T1's parameters out of every other run's
config while still recording them in its own run directory. Per-round analysis, and checks such as
whether a refinement repeats its input, need every draft and every feedback, which `metrics.csv`
does not hold: D-031 noted that "full per-message traces for later topologies do not fit that shape
and will need their own file". One line per message keeps each line flat. Making `finish_reason`
required means a topology that does not set it fails when the result is built, instead of
reporting a length-cap rate taken from the wrong message.

**Source:** review of PR #34, 2026-10-05 (part A); D-031; D-051; AGENTS.md §3, §4.4, §7.1
**Approved:** Sameer, 2026-10-05 (review of PR #34); recorded 2026-10-15
**Config:** `src/configs/topology/t1_self_refine.yaml`; `TopologyConfig`
(`src/component/factagent_bench/config/topology.py`); `logging.flush_metrics_every`
(`src/configs/base.yaml`)
**Supersedes:** D-051's location for `topology.max_rounds` (`base.yaml`) and its `traces.jsonl`
format. Amends D-031 and AGENTS.md §3: a run directory holds six files, not five.

---

### D-101 · 2026-10-15 · T1 Self-Refine follows Algorithm 1: a separate `self_feedback` role, a final check, the last summary as output

**Decision:** T1 implements Self-Refine's Algorithm 1 (Madaan et al. 2023, §2) with two roles on one
backbone:

1. **Roles.** `generator` writes the draft with the unchanged T0 prompt `xsum_one_sentence@v1`
   (D-016), and every rewrite. `self_feedback` writes the feedback. `self_feedback` is a prompt
   with no tools; T2's Critic is the counterpart that has an NLI tool. The Generator picks its
   prompt from the history it is given (empty: the T0 prompt; ending in self-feedback: the refine
   prompt), never from the round number.
2. **Feedback input:** the article and the current summary only (Eq. 2,
   `fb_t = M(p_fb ‖ x ‖ y_t)`).
3. **Refine input:** the article and every earlier summary with its feedback, oldest first
   (Eq. 4, `y_{t+1} = M(p_refine ‖ x ‖ y_0 ‖ fb_0 ‖ … ‖ y_t ‖ fb_t)`).
4. **Loop:** draft, feedback, then either stop or rewrite and give feedback again. Feedback also
   runs on the last summary the round budget allows, because Algorithm 1 checks the stop
   condition after every feedback call. A run makes at most `2 × max_rounds + 2` model calls (10
   at the budget of D-102).
5. **Stop rule:** the feedback text, stripped of surrounding whitespace, with one trailing full
   stop removed and stripped again, equals `NONE` in any letter case. Anything else is feedback,
   including a blank reply, `NONE` followed by more text, and `**NONE**`.
   `SelfFeedback.is_stop` is the only place the stop word is interpreted. No model output is
   post-processed anywhere.
6. **Output:** the last summary, never feedback (Algorithm 1, line 10; §2: "we use the last
   refinement y_t as the output").
7. **Result fields:** `n_rounds` is the number of summaries written (1 to `max_rounds + 1`).
   `converged` is true when some feedback was the stop word and false when the budget ran out
   without one. A summary and the feedback on it share one `round_index`, starting at 0 for the
   draft. `finish_reason` is the output summary's own (D-100). `token_cost` sums every call.

**Reason:** a reviewer comparing T1 with Madaan et al. should find the same steps: feedback
separate from refinement, feedback on the current output only, refinement over the whole
history, and a stop indicator taken from the feedback (§2, "Iterating Self-Refine"). The final
check keeps `converged` meaningful for the last summary: without it, an example that used the
whole budget could not count as converged even when its last summary passed. Keeping round 0
identical to T0 makes the draft the T0 baseline, as the paper compares Self-Refine with the same
base model without refinement (§3.1). Earlier T1 code cited "D-042" for its prompt, an entry that
was never logged for T1 (D-042 is the SAMSum entry).

**Source:** Madaan et al. (2023), *Self-Refine: Iterative Refinement with Self-Feedback*, arXiv
2303.17651v2, §2 (Algorithm 1, Eq. 2, Eq. 4), §3.1; review of PR #34, 2026-10-05; D-016; D-100
**Approved:** team decision, 2026-10-05 (review of PR #34); recorded by Sameer, 2026-10-15
**Config:** `src/configs/topology/t1_self_refine.yaml`; roles in
`src/component/factagent_bench/agents/self_feedback.py` and `agents/generator.py`; loop in
`topologies/t1_self_refine.py`
**Supersedes:** D-051's design: the separate `refiner` role and the `feedback` role name, the
loop that ended after the last rewrite without a feedback check (at most 9 calls), `n_rounds`
counted as feedback calls, and the stop rule that also ignored quote and emphasis marks

---

### D-102 · 2026-10-15 · T1 round budget: at most 4 feedback-to-refine iterations

**Decision:** `topology.max_rounds: 4`. T1 makes at most 4 rewrites, so at most 5 summaries, and
the fifth still gets its feedback check (D-101).

**Reason:** Madaan et al. (2023), §3.1: "The FEEDBACK-REFINE iterations continue until the
desired output quality or task-specific criterion is reached, up to a maximum of 4 iterations."
The paper does not evaluate summarization; its seven tasks are listed in §3. This adopts the
paper's general limit, not a summarization-specific finding, and the limit is not uniform across
its own tasks: its Dialogue Response Generation setup used at most 3 iterations (App. M.2).

**Source:** Madaan et al. (2023), §3, §3.1, App. M.2; proposal Week 4 (`docs/proposal.md`)
**Approved:** team decision, 2026-10-05 (review of PR #34); recorded by Sameer, 2026-10-15
**Config:** `src/configs/topology/t1_self_refine.yaml` (`topology.max_rounds`)
**Supersedes:** the proposal's "up to 3 rounds" for T1 (Week 4) and AGENTS.md §4.4's cap of 3
rounds, for T1. D-051 item 1 set the same value; it is restated here for the D-101 loop.

---

### D-103 · 2026-10-15 · T1 worked examples: three XSum train articles of the evaluation median length

**Decision:**

- **Count and source.** 3 worked examples, shared by the feedback and refine prompts
  (`agents/self_refine_examples.py`). The articles come from the XSum `train` split at
  `data.hf_revision`, never from the frozen evaluation sample, which is drawn from the test split.
- **Selection rule.** The median whitespace word count of the 500 articles in the frozen
  evaluation sample (`tier1_xsum_sample.yaml`; the definition of `source_words`) is 300,
  computed 2026-10-15. The candidates are the 375 train articles of exactly 300 words; all pass
  `min_source_words` (20), and none has the same text as any test-split article. Sorted by ID and
  shuffled with `make_sampling_rng(123)` (`rng.sample(pool, len(pool))`; 123 is the evaluation
  sample's `data.sample_seed`), the first three that are each a single news story are taken.
  None was skipped: **24880761** (filming a rocket launch at Baikonur), **34640927** (a shell
  ship sculpture in Liverpool) and **28486128** (a replica Sutton Hoo brooch).
- **Content.** Each example holds the article verbatim; a one-sentence draft with two factual
  errors, each of one of these kinds: a wrong number, a wrong name or place, or a detail the
  article does not give; feedback with one line per error, starting with `- `, quoting the wrong
  words and saying what the article states instead or that it does not say it; and a revised
  one-sentence summary that the article fully supports. The drafts, feedback and revisions were
  written for this project, not taken from XSum or the paper, and checked sentence by sentence
  against each article by Sameer.
- **Order.** Feedback prompt: example 1 as draft and feedback, example 2 as revised summary and
  `NONE`, example 3 as draft and feedback. Refine prompt: all three as draft, feedback and revised
  summary.

**Reason:** Madaan et al. implement FEEDBACK and REFINE as few-shot prompts (§3.1), with feedback
examples as input-output-feedback triples and refine examples as input-output-feedback-refined
quadruples (§2; App. S). The paper's count varies by task: three for FEEDBACK and REFINE in
Acronym Generation ("3 such examples are used for REFINE and FEEDBACK", App. S), two in Math
Reasoning and six in Constrained Generation (App. S). For Dialogue Response Generation it gives
both three (App. M.2) and six (App. M.1). Three follows Acronym Generation, the count the paper
states unambiguously for both prompts. The length rule makes the examples typical of the
evaluation articles in length, and the seeded shuffle makes the choice reproducible. The `NONE`
case keeps the model from learning that every summary has an error; in the middle it is not the
most recent example.

**Trade-off:** the three articles add 900 words to every feedback and refine prompt (D-051's
articles added 360 words to its feedback prompt and 222 to its refine prompt), which raises T1's
prompt-token cost. That cost is part of T1's measured result (H4).

**Source:** Madaan et al. (2023), §2, §3.1, App. M.2, App. S; review of PR #34, 2026-10-05;
`src/configs/data/tier1_xsum.yaml` (`hf_revision`, `sample_seed`); `tier1_xsum_sample.yaml`
**Approved:** Sameer, 2026-10-15 (selection rule and examples); count and order: team decision,
2026-10-05
**Config:** `src/component/factagent_bench/agents/self_refine_examples.py`. Changing any example
requires a version bump of both templates that use them.
**Supersedes:** D-051's demonstrations (train IDs 32549602, 38537239 and 36133214: 92, 138 and 130
words, chosen without a recorded rule, two of them using XSum reference summaries as the flawed
summary) and its two-example refine prompt

---

### D-104 · 2026-10-15 · T1 prompts `xsum_self_feedback@v2` and `xsum_self_refine@v1`; feedback covers factual consistency only

**Decision:**

- `xsum_self_feedback@v2` instruction: "Check whether every part of the summary is supported by
  the article. For each part that the article does not support, write one line starting with
  "- " that quotes the unsupported words from the summary and says what the article states
  instead, or that the article does not mention it. If every part of the summary is supported by
  the article, reply with only the word NONE."
- `xsum_self_refine@v1` instruction: "Rewrite the latest summary so that it fixes every problem
  listed in its feedback. Use only information stated in the article. Keep it to one sentence.
  Reply with only the rewritten summary." "One sentence" restates D-016's task format; it is not
  length feedback.
- Layout: the instruction, then each worked example, then the item under work, as blocks joined
  by a blank line, with `###` on its own line between examples. The feedback prompt shows
  `Article:`, `Summary:` and `Feedback:` and ends with `Feedback:`. The refine prompt numbers the
  history (`Summary 1:`, `Feedback 1:`, …) and ends with the next `Summary <k+1>:` label.
- Feedback scope: content the article does not support. Length and style are out of scope.

**Reason:** the project measures factual consistency against the source (AGENTS.md §4.5), so the
feedback asks about nothing else. Madaan et al. ask for feedback that is "actionable" (it contains
a concrete action) and "specific" (it identifies concrete phrases to change) (§2). Quoting the
unsupported words makes the feedback specific, and saying what the article states instead makes
it actionable. In their ablation, generic feedback scored below Self-Refine feedback on all three
tasks tested (Table 2).

**Source:** Madaan et al. (2023), §2, Table 2; review of PR #34, 2026-10-05; D-016; AGENTS.md §4.5
**Approved:** team decision, 2026-10-05 (review of PR #34); recorded by Sameer, 2026-10-15
**Config:** `src/component/factagent_bench/agents/self_feedback.py` (`XSUM_SELF_FEEDBACK`);
`src/component/factagent_bench/agents/generator.py` (`XSUM_SELF_REFINE`)
**Supersedes:** D-051's prompts: `xsum_self_feedback@v1`, which listed unsupported phrases without
saying what the article states, and `xsum_self_check_revise@v2`. The feedback template keeps its
name and moves to `v2` because D-051's runs recorded `xsum_self_feedback@v1` for the old wording;
one label names one wording.

---

### D-105 · 2026-10-15 · No system prompt for T1; T1 covers XSum only for now

**Decision:** every T1 call is a single user message with no system message, as T0's is (D-016).
T1's feedback and refine templates exist for `tier1_xsum` only; building T1 for another dataset
fails at construction with an `AgentError`. CNN/DailyMail and SAMSum each get their own worked
examples from their own train split later, as new decisions.

**Reason:** with no system prompt, the feedback-refine loop is the only difference between T0
and T1, so a T1 gain is attributable to it. Worked examples from one dataset would show the
model the wrong source genre and summary length on another (CNN/DailyMail asks for three
sentences, D-037; SAMSum summarizes dialogue, D-043). When T2 merges with its
`AgentState.use_system_prompt` field (default true), every T1 call must set it to false.

**Source:** review of PR #34, 2026-10-05; D-016; D-037; D-043
**Approved:** team decision, 2026-10-05 (review of PR #34); recorded by Sameer, 2026-10-15
**Config:** `FEEDBACK_TEMPLATES` (`agents/self_feedback.py`) and `REFINE_TEMPLATES`
(`agents/generator.py`)
**Supersedes:** — (D-051 item 3 and its dataset scope said the same; restated for the D-101 design)

---

### D-106 · 2026-10-15 · The twelve earlier T1 runs are superseded

**Decision:** the twelve T1 XSum runs below used designs that D-101 replaces. They stay in
`results/` unchanged and are not reported as Self-Refine.

| Run ID | Design | Notes |
| --- | --- | --- |
| `20261004_184105_t1_self_refine_tier1_xsum_mistral-7b-instruct-v0.3_seed0` | one-step check and correct | D-052 |
| `20261004_191342_t1_self_refine_tier1_xsum_mistral-7b-instruct-v0.3_seed1` | one-step check and correct | D-052 |
| `20261004_194653_t1_self_refine_tier1_xsum_mistral-7b-instruct-v0.3_seed2` | one-step check and correct | D-052 |
| `20261004_223847_t1_self_refine_tier1_xsum_llama-3.1-8b-instruct_seed0` | one-step check and correct | D-052 |
| `20261004_230131_t1_self_refine_tier1_xsum_llama-3.1-8b-instruct_seed1` | one-step check and correct | D-052 |
| `20261004_232343_t1_self_refine_tier1_xsum_llama-3.1-8b-instruct_seed2` | one-step check and correct | D-052 |
| `20261004_235811_t1_self_refine_tier1_xsum_qwen2.5-7b-instruct_seed0` | one-step check and correct | D-052 |
| `20261005_002103_t1_self_refine_tier1_xsum_qwen2.5-7b-instruct_seed1` | one-step check and correct | D-052 |
| `20261005_004221_t1_self_refine_tier1_xsum_qwen2.5-7b-instruct_seed2` | one-step check and correct | D-052 |
| `20261006_131646_t1_self_refine_tier1_xsum_mistral-7b-instruct-v0.3_seed0` | D-051 loop | dirty |
| `20261006_151034_t1_self_refine_tier1_xsum_mistral-7b-instruct-v0.3_seed1` | D-051 loop | dirty |
| `20261006_170610_t1_self_refine_tier1_xsum_mistral-7b-instruct-v0.3_seed2` | D-051 loop | dirty |

The first nine may still be reported as a one-step ablation, named distinctly from T1 (D-052).
The last three record `git.dirty: true` at commit `4b2b383` in `manifest.json`: the D-051 code
was not yet committed when they ran (it was committed in `1be891f`), so under AGENTS.md §3 they
may not be cited at all.

**Reason:** none of the twelve ran the D-101 design. New T1 runs are told apart from these by
`manifest.json` → `prompt_templates`, which lists the `self_feedback` role,
`xsum_self_feedback@v2` and `xsum_self_refine@v1`, never by run-ID pattern or "latest run".

**Source:** each run's `manifest.json` and `summary.json`; D-051; D-052; AGENTS.md §3
**Approved:** Sameer, 2026-10-15
**Config:** none changed
**Supersedes:** extends D-052 to the three D-051 runs

---

### D-107 · 2026-10-15 · T1 Self-Refine: what follows Madaan et al. (2023) and what is the project's own choice

**Decision:** T1 (D-101 to D-106) separates the parts taken from Madaan et al. (2023, arXiv
2303.17651v2) from the project's own choices, so the paper's methods section can state each
departure. Every citation below was checked against the paper on 2026-10-15.

**Taken from the paper:**

| Element | T1 | Paper |
| --- | --- | --- |
| One model for every step | the draft, feedback and rewrites come from the same backbone | §2, Figure 1 |
| Loop order | feedback, then the stop check, then a rewrite; the stop check follows every feedback call | Algorithm 1, lines 2–8 |
| Feedback input | the article and the current summary only | §2, Eq. 2 |
| Refine input | the article and every earlier summary with its feedback | §2, Eq. 4 |
| Output | the last summary | §2 ("we use the last refinement y_t as the output"); Algorithm 1, line 10 |
| Stop signal from the feedback | the feedback prompt asks for `NONE` when nothing is unsupported | §2 ("the model can be prompted to generate a stopping indicator") |
| Round budget | at most 4 feedback-to-refine iterations | §3.1 ("up to a maximum of 4 iterations") |
| Few-shot prompts for both steps | feedback and refine both carry worked examples | §3.1 |
| Shape of the worked examples | (article, summary, feedback) for feedback; (article, draft, feedback, revised) for refine | §2; App. S |
| Kind of feedback | quotes the unsupported words (specific) and says what the article states (actionable) | §2; Table 2 (generic feedback scored lower on all three tasks tested) |
| Number of worked examples | 3 | App. S, Acronym Generation ("3 such examples are used for REFINE and FEEDBACK") |
| Worked examples written by the researchers | drafts, feedback and revisions written for this project | App. S (the authors write the feedback and improved outputs) |
| Baseline | T0, the same model without refinement | §3.1 |
| Prompt layout | examples separated by `###`, labelled fields | Figures 17 and 18 |

**The project's own choices:**

| Element | T1 | Paper, for comparison | Entry |
| --- | --- | --- | --- |
| Task and data | one-sentence summarization of XSum | not among the paper's seven tasks (§3) | D-102 |
| Backbones | 7–8B open instruction-tuned models | GPT-3.5, ChatGPT and GPT-4 (§3.1); a weaker model, Vicuna-13B, "was not able to consistently generate the feedback in the required format" (§4) | proposal |
| Draft prompt | zero-shot T0 instruction, so the draft is the T0 baseline | few-shot generation prompts for most tasks (App. S); §2 allows "a task-specific few-shot prompt (or instruction)" | D-101 |
| Written instruction | each feedback and refine prompt opens with an instruction before the examples | the prompt figures show examples only (Figures 16–18) | D-104 |
| Feedback scope | factual support only, no scores | several scored aspects in some tasks (App. M.1: 10; App. Q: 5) | D-104 |
| Output selection | always the last summary | in scored multi-aspect tasks, the highest-scoring output (App. M.2; §4) | D-101 |
| Stop rule | the exact word `NONE`, with one trailing full stop and case ignored | the indicator is left to each task (§2) | D-101 |
| Check at the budget | feedback also runs on the last summary | Algorithm 1's order; the paper does not state the budget case | D-101 |
| Budget across tasks | 4 for XSum | 4 in general (§3.1), but at most 3 for Dialogue Response Generation (App. M.2) | D-102 |
| `NONE` example | the middle feedback example is a correct summary with `NONE` | closest precedent: Figure 17's feedback examples include a high-scoring acronym (SCUBA, 23/25) beside a weaker one; a score, not a "nothing to fix" reply | D-103 |
| Example count source | 3, following Acronym Generation | the paper gives both 3 (App. M.2) and 6 (App. M.1) for Dialogue feedback | D-103 |
| Choosing the examples | XSum train articles of the evaluation median length (300 words), seeded shuffle | not described | D-103 |
| Errors in the drafts | two per draft: a wrong number, a wrong name or place, or a detail the article does not give | not described | D-103 |
| System message | none | not stated | D-105 |
| Decoding | each backbone's defaults (D-011), a 256-token cap per call (D-012), the same seed on every call (D-003) | "greedy decoding with a temperature of 0.7" (§3.1) | D-003, D-011, D-012 |
| Evaluation | factuality metrics on the final summary only; every intermediate summary saved in `trace.jsonl` | task metrics and human or GPT-4 preference (§3.2); per-iteration scores (Figure 4) | D-100 |

**Not checked:** the authors' released code, and the prompt figures for the paper's other six
tasks (Figures 19–35).

**Reason:** a reviewer comparing T1 with Self-Refine needs to see which parts reproduce the paper
and which are this project's adaptation to summarization with smaller open models. Recording the
split once, with citations, keeps the methods section and the code consistent.

**Source:** Madaan et al. (2023), arXiv 2303.17651v2: §2, Algorithm 1, Eq. 2, Eq. 4, Figure 1,
§3, §3.1, §3.2, §4, Table 2, Figure 4, App. M.1, App. M.2, App. Q, App. S, Figures 16–18; read
2026-10-15
**Approved:** Sameer, 2026-10-15
**Config:** none; the entries in the last column name their configs
**Supersedes:** —

---

### D-108 · 2026-10-16 · T1 XSum results: nine runs; three failed Llama starts recorded and their folders deleted

**Decision:** the nine runs below are T1's XSum results under D-101 (3 backbones × seeds 0–2).
Each finished with status `success`, 500 rows and `git.dirty: false`.

| Run ID | Backbone | Seed | Commit |
| --- | --- | --- | --- |
| `20261016_012133_t1_self_refine_tier1_xsum_qwen2.5-7b-instruct_seed0` | Qwen2.5-7B-Instruct | 0 | `55620f1` |
| `20261016_030408_t1_self_refine_tier1_xsum_qwen2.5-7b-instruct_seed1` | Qwen2.5-7B-Instruct | 1 | `55620f1` |
| `20261016_044540_t1_self_refine_tier1_xsum_qwen2.5-7b-instruct_seed2` | Qwen2.5-7B-Instruct | 2 | `55620f1` |
| `20261016_014509_t1_self_refine_tier1_xsum_mistral-7b-instruct-v0.3_seed0` | Mistral-7B-Instruct-v0.3 | 0 | `55620f1` |
| `20261016_032823_t1_self_refine_tier1_xsum_mistral-7b-instruct-v0.3_seed1` | Mistral-7B-Instruct-v0.3 | 1 | `55620f1` |
| `20261016_050951_t1_self_refine_tier1_xsum_mistral-7b-instruct-v0.3_seed2` | Mistral-7B-Instruct-v0.3 | 2 | `55620f1` |
| `20261016_162704_t1_self_refine_tier1_xsum_llama-3.1-8b-instruct_seed0` | Llama-3.1-8B-Instruct | 0 | `1b2a819` |
| `20261016_184526_t1_self_refine_tier1_xsum_llama-3.1-8b-instruct_seed1` | Llama-3.1-8B-Instruct | 1 | `1b2a819` |
| `20261016_205956_t1_self_refine_tier1_xsum_llama-3.1-8b-instruct_seed2` | Llama-3.1-8B-Instruct | 2 | `1b2a819` |

`1b2a819` adds only the Qwen and Mistral result folders to `55620f1`, so all nine runs used the
same code.

Three earlier Llama runs failed before generating anything. Their folders were deleted, not
committed, and they are recorded here only: `20261016_030109_…_seed0`, `20261016_044241_…_seed1` and `20261016_062206_…_seed2`
(`…` = `t1_self_refine_tier1_xsum_llama-3.1-8b-instruct`). Each records status `failed` with
"vLLM exited with code 1 before becoming ready", about 2.9 minutes after start.

**Reason:** the three failures each began immediately after a Mistral run in the same
back-to-back chain. The same Llama runs succeeded when relaunched one at a time, each waiting
until the GPU reported less than 500 MiB in use. A team member reports the same failure and fix
during T0. The likely cause is GPU memory not yet released by the previous run's vLLM server;
this is not verified, because vLLM's own logs (in `/tmp`) were lost when the instance restarted on
2026-10-16. Their run IDs and error are recorded here so the failures stay on record without their folders.

**Source:** each run's `summary.json`, `manifest.json` and `run.log`
**Approved:** Sameer, 2026-10-16
**Config:** none changed
**Supersedes:** the three failed Llama runs above, as T1 results

---

### D-109 · 2026-10-19 · T1 few-shot prompts leak their worked examples on Llama and Mistral; the D-108 runs are not reported as Self-Refine, and T1 is re-run on all three backbones with a revised prompt

**Finding:** in the D-108 runs, a large share of Llama and Mistral T1 outputs summarize one of the
three worked examples (D-103) instead of the article under work. An output counts as leaked when
it contains a term specific to a worked example (Baikonur, Soyuz, Olympic torch, Bold Street,
FACT centre, shell, Ledbury, brooch, Sutton) that does not occur in the article being summarized.
An exact copy is an output identical to a worked example's draft or revised summary.

| Backbone | Leaked of 500, seed 0 / 1 / 2 | Exact copies | MiniCheck mean of leaked outputs | Run MiniCheck mean (T0, 3-seed mean) |
| --- | --- | --- | --- | --- |
| Llama-3.1-8B-Instruct | 201 / 198 / 184 | 58 / 41 / 34 | .011 / .018 / .016 | .425 / .422 / .447 (.679) |
| Mistral-7B-Instruct-v0.3 | 253 / 245 / 235 | 34 / 40 / 36 | .100 / .093 / .093 | .384 / .367 / .397 (.683) |
| Qwen2.5-7B-Instruct | 1 / 0 / 1 | 0 / 0 / 0 | — | .694 / .687 / .663 (.647) |

In each run's `trace.jsonl`, the first leaked message is most often Llama's first refine call and
Mistral's first feedback call. The prompts are not truncated: refine prompts are about 1,850 tokens
against a 32,768-token context (`model_registry.csv`).

The superseded D-051 design leaked in the same way. Its three Mistral runs
(`20261006_131646`, `20261006_151034`, `20261006_170610`; dirty and not citable, D-106) contain a
D-051 demonstration term (dinghy, Great Yarmouth, Gorleston, Bridge of Dee, Dumfries, Carney,
Salford, Red Devils) absent from the article in 247 / 229 / 213 of 500 outputs. The failure
therefore comes from the prompt layout both designs share (full worked-example articles in one
user message, labelled like the item under work), not from the D-103 choice of examples alone.

Llama's self-feedback rarely returns the stop word: `converged` is true in 5 / 4 / 5 of 500
examples per seed, against 338 / 366 / 349 for Mistral and 476 / 474 / 478 for Qwen.

**Decision:**

1. The nine D-108 runs are not reported as Self-Refine results. They stay in `results/` unchanged.
   The Llama and Mistral runs are reported as a prompt-contamination failure, with the counts above.
   The Qwen runs did not leak, but are superseded so that the whole T1 column uses one prompt
   version.
2. T1 is re-run on all three backbones with a revised prompt, following Instructor Review #5
   (2026-10-19, Critique 1):
   - worked examples sent as earlier chat turns (user and assistant messages), not one text block;
   - the item under work labelled explicitly as the article to summarize;
   - an automatic leak check that flags any output sharing an 8-word sequence with a worked
     example, run on every T1 run and covered by a test.
   The exact wording, message layout and leak-check threshold are set in a later entry, after a
   pilot on a small subset has been read by hand.
3. The convergence rate is reported per backbone with every T1 result.

**Reason:** a T1 score computed on summaries of a different article measures prompt-following, not
self-refinement. Madaan et al. report that a weaker model, Vicuna-13B, "was not able to
consistently generate the feedback in the required format" (§4); these runs show a related failure
at 7–8B scale.

**Source:** the D-108 runs' `metrics.csv` and `trace.jsonl`; the D-051 runs' `metrics.csv`;
`agents/self_refine_examples.py` (D-103); Instructor Review #5 (2026-10-19), Critique 1;
Madaan et al. (2023), §4
**Approved:** Sameer, 2026-10-19
**Config:** none changed yet; the revised prompt gets its own entry and new template versions
**Supersedes:** the nine D-108 runs, as T1 results

---

### D-110 · 2026-10-19 · T1 prompts send the worked examples as chat turns and label the item under work; a worked-example overlap metric is scored on every run

**Decision:**

1. **Worked examples as chat turns.** Each worked example (D-103) is one earlier user message
   answered by one assistant message, sent before the final user message that holds the item under
   work. Feedback (`xsum_self_feedback@v3`): the user message is the instruction, the article and a
   summary; the assistant message is that summary's feedback, in D-103's order (draft, revised with
   `NONE`, draft). Refine (`xsum_self_refine@v2`): the user message is the instruction, the article,
   `Summary 1:` (the draft) and `Feedback 1:`; the assistant message is the revised summary.
2. **Instruction repeated** at the top of every user message, so each example has the same form as
   the real task. The D-104 wording is unchanged.
3. **The item under work is labelled.** After the instruction, the final user message adds one
   line: "Now check the summary of the article below." (feedback) or "Now rewrite the latest
   summary of the article below." (refine).
4. **No open label at the end.** The final user message ends with the summary (feedback) or the
   last feedback (refine). It no longer ends with an open `Feedback:` or `Summary <k+1>:` label,
   because in a chat layout the assistant reply is the answer. The worked examples no longer use
   the `###` separator.
5. **Not adopted:** repeating the article's first sentence after the feedback (Review #5). It
   changes what the model reads beyond the layout; it is considered only if the pilot still leaks.
6. **Serving:** `ChatClient.complete` takes optional earlier `turns`, as (user, assistant) pairs
   sent between the system message and the final user message. With no turns, the request is
   unchanged, so T0 and T2 calls are byte-identical to before.
7. **Worked-example overlap metric** (`worked_example_overlap`, in every run's metric suite):
   1.0 when an output shares a sequence of `metrics.worked_example_overlap.ngram` = 8 words
   (Review #5) with any worked example's article, draft, feedback or revised summary, and that
   sequence does not occur in the output's own article; otherwise 0.0. Words are lowercased runs
   of letters and digits. The run mean is the leak rate.

| Parameter | Value | Reason | Source |
| --- | --- | --- | --- |
| Example layout | one user turn + one assistant turn per example | separates examples from the item under work | Review #5, Critique 1 |
| Instruction placement | every user turn | each example has the same form as the real task | deliberate default |
| Target labels | the two sentences in item 3 | marks the item under work explicitly | Review #5 ("label the target explicitly"); wording ours |
| `metrics.worked_example_overlap.ngram` | 8 | the length Review #5 asked for | Review #5, Critique 1 |

**Checks:** on the D-108 runs, the metric flags 191 / 189 / 174 Llama outputs, 198 / 200 / 179
Mistral and 1 / 0 / 1 Qwen (seeds 0 / 1 / 2), and 0 of 500 in each of three T0 and three T2 Qwen
runs. It counts fewer than D-109's term match on Mistral, whose leaked outputs often paraphrase an
example rather than copy eight words in a row, so it is a lower bound on leakage. The new prompts
render with all three backbones' chat templates at about 1,800–2,150 prompt tokens per call.

**Source:** Instructor Review #5 (2026-10-19), Critique 1; D-103; D-104; D-109
**Approved:** Sameer, 2026-10-19
**Config:** `agents/self_feedback.py` (`XSUM_SELF_FEEDBACK`), `agents/generator.py`
(`XSUM_SELF_REFINE`), `serving/base.py`, `src/configs/base.yaml` (`metrics.suite`,
`metrics.worked_example_overlap.ngram`)
**Supersedes:** D-104's layout (one user message with `###`-separated examples and an open final
label) and D-105's "every T1 call is a single user message"; D-105's "no system prompt" stands

---

### D-111 · 2026-10-19 · T5 inference: T0's single call served with each backbone's GRPO adapter (`t5_rl_agent`)

**Decision:**

1. **Topology.** `t5_rl_agent` sends exactly T0's call: one user message with
   `xsum_one_sentence@v1` (D-016), no role preface, no system message. GRPO trained on that exact
   prompt as one user message (`rl/trainer.py` on `grpo-training-pool`), so each adapter sees at
   inference the prompt it was trained on. It is registered under its own name so that every T5
   result is labelled T5 (AGENTS.md §4.4).
2. **Adapters.** Each backbone is served with the final checkpoint (`checkpoint-625`, D-060) of
   its XSum fine-tune (D-068), named in `serving.lora_adapters` in
   `src/configs/topology/t5_rl_agent.yaml`:

   | Backbone | Fine-tune run ID |
   | --- | --- |
   | Llama-3.1-8B-Instruct | `20261011_064822_grpo_xsum_llama-3.1-8b-instruct_seed0` |
   | Mistral-7B-Instruct-v0.3 | `20261012_185905_grpo_xsum_mistral-7b-instruct-v0.3_seed0` |
   | Qwen2.5-7B-Instruct | `20261009_214506_grpo_xsum_qwen2.5-7b-instruct_seed0` |

   `checkpoint-625` and `final` hold byte-identical `adapter_model.safetensors` for all three
   (checked 2026-10-17). Every T5 run records the adapter directory and the SHA-256 of its weights
   in `manifest.json` → `lora_adapter`.
3. **Serving.** vLLM starts with `--enable-lora --max-lora-rank 16 --lora-modules
   <backbone>-lora=<adapter directory>` on the same 4-bit base it serves for T0 to T2, and every
   request addresses `<backbone>-lora`. Without an adapter entry the serve command and requests are
   unchanged. `topology.requires_adapter: true` makes the runner refuse a T5 cell whose backbone has
   no adapter, or whose adapter directory has no weights, before any model call, so T5 can never
   run as the base model and be reported as T5.
4. **Sampling and seeds** as T0: each backbone's own defaults (D-011), a 256-token cap per call
   (D-012), seeds 0, 1 and 2. The seeds vary inference only; each adapter comes from one training
   run (D-060).

| Parameter | Value | Reason | Source |
| --- | --- | --- | --- |
| Adapter checkpoint | `checkpoint-625` | T5 is the final checkpoint | D-060 |
| Prompt | `xsum_one_sentence@v1`, no preface | the prompt the adapters were trained on | `rl/trainer.py` |
| Sampling | backbone defaults, `max_tokens` 256 | identical to T0, so T5 − T0 isolates the training | D-011, D-012 |
| Seeds | 0, 1, 2 | ≥ 3 seeds for reported results | AGENTS.md §3 |
| `serving.max_lora_rank` | 16 | the adapters' rank | D-054 |

**Scope:** these are the three 7–8B fine-tunes. The instructor's 10-06 recommendation of a small
language model for T5 (Reviews #4 and #5) is put to the instructor on the Review #5 issue, with
the case for keeping the same three backbones; the instructor's ruling is pending.

**Not yet verified:** vLLM serving a LoRA adapter on these bitsandbytes 4-bit backbones has not
been run on the instance; the first T5 run is that check.

**Source:** D-011, D-012, D-016, D-054, D-060, D-068; `rl/trainer.py` (`grpo-training-pool`);
each adapter's `adapter_config.json`; Instructor Reviews #4 and #5
**Approved:** Sameer, 2026-10-19
**Config:** `src/configs/topology/t5_rl_agent.yaml` (`topology.requires_adapter`,
`serving.max_lora_rank`, `serving.lora_adapters`); `config/serving.py`; `config/topology.py`
**Supersedes:** —

---

### D-112 · 2026-10-20 · T5 serving reserves 0.85 of GPU memory; seven T5 runs that ran out of memory at startup are re-run

**Finding:** of the nine T5 XSum runs started on 2026-10-20 from `9bf9a08` (D-111), two succeeded
and seven failed before generating anything, each with "vLLM exited with code 1 before becoming
ready". The server logs show a CUDA out-of-memory error during CUDA-graph capture with the LoRA
adapter loaded ("this process has 21.95 GiB memory in use", 22.06 GiB total). In the successful
Llama seed-0 run, vLLM reserved 13.28 GiB of KV cache under its default memory share (0.92, 20.3
GiB) and graph capture then took 2.01 GiB more; in the failed Llama seed-1 run the KV-cache
reservation came out at 13.94 GiB, and capture no longer fitted.

| Run ID | Status |
| --- | --- |
| `20261020_044314_t5_rl_agent_tier1_xsum_llama-3.1-8b-instruct_seed0` | success |
| `20261020_045933_t5_rl_agent_tier1_xsum_llama-3.1-8b-instruct_seed1` | failed (out of memory at startup) |
| `20261020_050124_t5_rl_agent_tier1_xsum_llama-3.1-8b-instruct_seed2` | failed (out of memory at startup) |
| `20261020_050303_t5_rl_agent_tier1_xsum_mistral-7b-instruct-v0.3_seed0` | failed (out of memory at startup) |
| `20261020_050703_t5_rl_agent_tier1_xsum_mistral-7b-instruct-v0.3_seed1` | failed (out of memory at startup) |
| `20261020_050837_t5_rl_agent_tier1_xsum_mistral-7b-instruct-v0.3_seed2` | failed (out of memory at startup) |
| `20261020_051011_t5_rl_agent_tier1_xsum_qwen2.5-7b-instruct_seed0` | success |
| `20261020_052602_t5_rl_agent_tier1_xsum_qwen2.5-7b-instruct_seed1` | failed (out of memory at startup) |
| `20261020_052917_t5_rl_agent_tier1_xsum_qwen2.5-7b-instruct_seed2` | failed (out of memory at startup) |

**Decision:**
1. New field `serving.gpu_memory_utilization` (default None: the flag is not passed, so T0 to T2
   serve exactly as before). `src/configs/topology/t5_rl_agent.yaml` sets 0.85, an 18.75 GiB budget
   that leaves about 3.3 GiB for graph capture.
2. The seven failed runs are re-run with this setting from a clean commit. The two successful runs
   stand. The setting changes only how much memory vLLM reserves for its KV cache; requests are sent
   one at a time, so the generated text does not depend on it. The two settings within the T5
   column are recorded here and in each run's `config.resolved.yaml`.
3. The seven failed run folders stay in `results/` unchanged, recorded above.

| Parameter | Value | Reason | Source |
| --- | --- | --- | --- |
| `serving.gpu_memory_utilization` (T5 only) | 0.85 | leaves room for LoRA graph capture (2.01 GiB measured) above the KV cache | the runs' vLLM logs |

**Source:** each run's `summary.json` and its vLLM server log (`/tmp/factagent_vllm_<run_id>.log`)
**Approved:** Sameer, 2026-10-20
**Config:** `src/configs/topology/t5_rl_agent.yaml` (`serving.gpu_memory_utilization`);
`config/serving.py`; `serving/launch.py`
**Supersedes:** the seven failed runs above, as T5 results

---

### D-114 · 2026-10-20 · T5 XSum results: nine runs; the seven D-112 failures stay on record

**Decision:** the nine runs below are T5's XSum results under D-111 (3 backbones × seeds 0–2,
each backbone served with its GRPO adapter `checkpoint-625`). Each finished with status `success`,
500 rows and `git.dirty: false`. Each run's `manifest.json` records the adapter path and sha256.

| Run ID | Backbone | Seed | Commit | `gpu_memory_utilization` |
| --- | --- | --- | --- | --- |
| `20261020_044314_t5_rl_agent_tier1_xsum_llama-3.1-8b-instruct_seed0` | Llama-3.1-8B-Instruct | 0 | `9bf9a08` | default (0.92) |
| `20261020_112244_t5_rl_agent_tier1_xsum_llama-3.1-8b-instruct_seed1` | Llama-3.1-8B-Instruct | 1 | `53d1314` | 0.85 |
| `20261020_113822_t5_rl_agent_tier1_xsum_llama-3.1-8b-instruct_seed2` | Llama-3.1-8B-Instruct | 2 | `53d1314` | 0.85 |
| `20261020_115056_t5_rl_agent_tier1_xsum_mistral-7b-instruct-v0.3_seed0` | Mistral-7B-Instruct-v0.3 | 0 | `53d1314` | 0.85 |
| `20261020_121424_t5_rl_agent_tier1_xsum_mistral-7b-instruct-v0.3_seed1` | Mistral-7B-Instruct-v0.3 | 1 | `53d1314` | 0.85 |
| `20261020_123542_t5_rl_agent_tier1_xsum_mistral-7b-instruct-v0.3_seed2` | Mistral-7B-Instruct-v0.3 | 2 | `53d1314` | 0.85 |
| `20261020_051011_t5_rl_agent_tier1_xsum_qwen2.5-7b-instruct_seed0` | Qwen2.5-7B-Instruct | 0 | `9bf9a08` | default (0.92) |
| `20261020_125719_t5_rl_agent_tier1_xsum_qwen2.5-7b-instruct_seed1` | Qwen2.5-7B-Instruct | 1 | `53d1314` | 0.85 |
| `20261020_131141_t5_rl_agent_tier1_xsum_qwen2.5-7b-instruct_seed2` | Qwen2.5-7B-Instruct | 2 | `53d1314` | 0.85 |

`9bf9a08` and `53d1314` differ only by D-112's memory setting, which changes how much memory vLLM
reserves and not the generated text (D-112, decision 2). The seven failed runs listed in D-112 are
committed with the successful ones and are not T5 results.

**Reason:** D-112 called for re-running the seven runs that ran out of memory at startup; with those
re-runs every backbone has three seeds.
### D-113 · 2026-10-20 · T1 XSum results after the D-110 prompt fix: nine runs, no worked-example overlap

**Decision:** the nine runs below are T1's XSum results under D-110 (3 backbones × seeds 0–2).
Each finished with status `success`, 500 rows and `git.dirty: false`, all from the same commit.

| Run ID | Backbone | Seed | Commit |
| --- | --- | --- | --- |
| `20261019_222000_t1_self_refine_tier1_xsum_llama-3.1-8b-instruct_seed0` | Llama-3.1-8B-Instruct | 0 | `6c1892a` |
| `20261019_232219_t1_self_refine_tier1_xsum_llama-3.1-8b-instruct_seed1` | Llama-3.1-8B-Instruct | 1 | `6c1892a` |
| `20261020_001623_t1_self_refine_tier1_xsum_llama-3.1-8b-instruct_seed2` | Llama-3.1-8B-Instruct | 2 | `6c1892a` |
| `20261020_011129_t1_self_refine_tier1_xsum_mistral-7b-instruct-v0.3_seed0` | Mistral-7B-Instruct-v0.3 | 0 | `6c1892a` |
| `20261020_020741_t1_self_refine_tier1_xsum_mistral-7b-instruct-v0.3_seed1` | Mistral-7B-Instruct-v0.3 | 1 | `6c1892a` |
| `20261020_030140_t1_self_refine_tier1_xsum_mistral-7b-instruct-v0.3_seed2` | Mistral-7B-Instruct-v0.3 | 2 | `6c1892a` |
| `20261020_035418_t1_self_refine_tier1_xsum_qwen2.5-7b-instruct_seed0` | Qwen2.5-7B-Instruct | 0 | `6c1892a` |
| `20261020_041142_t1_self_refine_tier1_xsum_qwen2.5-7b-instruct_seed1` | Qwen2.5-7B-Instruct | 1 | `6c1892a` |
| `20261020_042733_t1_self_refine_tier1_xsum_qwen2.5-7b-instruct_seed2` | Qwen2.5-7B-Instruct | 2 | `6c1892a` |

`worked_example_overlap` (D-110, 8-gram) is 0.0 in every run's `summary.json`, so no final summary
copies a worked example. No run failed.

**Reason:** D-109 withdrew the D-108 runs as Self-Refine results and called for a re-run on all three
backbones with the revised prompt; these are those runs.

**Source:** each run's `summary.json` and `manifest.json`
**Approved:** Sameer, 2026-10-20
**Config:** none changed
**Supersedes:** the D-108 runs, as T1 results (D-109)
