# T2 runs with NLI on CPU (archived 2026-11-14)

Every T2 run in results/ before the switch to NLI on the GPU (D-181 pattern, vLLM 0.75).
Branch T2Scripts.v2, HEAD 86cbef5 at archive time. The Critic ran
DeBERTa-large-MNLI on CPU (D-047). Stop rule: 'prefix' = e5897f8 and later (reply starts
with the no-problems phrase), 'exact' = before it. Rows = lines in metrics.csv (500 = complete).

| run_id | code sha | dirty | stop rule | rows |
| --- | --- | --- | --- | --- |
| 20261026_110025_t2_critique_revise_tier1_cnndm_qwen2.5-7b-instruct_seed0 | 9d6f7be | False | exact | 500 |
| 20261026_185420_t2_critique_revise_tier1_cnndm_qwen2.5-7b-instruct_seed1 | 9d6f7be | False | exact | 500 |
| 20261027_024758_t2_critique_revise_tier1_cnndm_qwen2.5-7b-instruct_seed2 | 9d6f7be | False | exact | 500 |
| 20261027_105106_t2_critique_revise_tier1_cnndm_mistral-7b-instruct-v0.3_seed0 | 9d6f7be | False | exact | 500 |
| 20261029_015132_t2_critique_revise_tier1_cnndm_mistral-7b-instruct-v0.3_seed1 | 9d6f7be | False | exact | 500 |
| 20261030_160929_t2_critique_revise_tier1_cnndm_mistral-7b-instruct-v0.3_seed2 | 9d6f7be | False | exact | 500 |
| 20261101_083211_t2_critique_revise_tier1_cnndm_llama-3.1-8b-instruct_seed0 | 9d6f7be | False | exact | 0 |
| 20261103_015311_t2_critique_revise_tier1_xsum_mistral-7b-instruct-v0.3_seed0 | 12d587e | False | prefix | 500 |
| 20261103_105747_t2_critique_revise_tier1_xsum_mistral-7b-instruct-v0.3_seed1 | 12d587e | False | prefix | 500 |
| 20261103_200603_t2_critique_revise_tier1_xsum_mistral-7b-instruct-v0.3_seed2 | 12d587e | False | prefix | 500 |
| 20261104_045737_t2_critique_revise_tier1_xsum_llama-3.1-8b-instruct_seed0 | 12d587e | False | prefix | 500 |
| 20261104_100153_t2_critique_revise_tier1_xsum_llama-3.1-8b-instruct_seed1 | 12d587e | False | prefix | 500 |
| 20261104_150028_t2_critique_revise_tier1_xsum_llama-3.1-8b-instruct_seed2 | 12d587e | False | prefix | 500 |
| 20261104_200130_t2_critique_revise_tier1_xsum_qwen2.5-7b-instruct_seed0 | 12d587e | False | prefix | 500 |
| 20261104_211737_t2_critique_revise_tier1_xsum_qwen2.5-7b-instruct_seed1 | 12d587e | False | prefix | 500 |
| 20261104_223247_t2_critique_revise_tier1_xsum_qwen2.5-7b-instruct_seed2 | 12d587e | False | prefix | 500 |
| 20261106_050852_t2_critique_revise_tier1_samsum_qwen2.5-7b-instruct_seed0 | 86cbef5 | False | prefix | 500 |
| 20261106_063434_t2_critique_revise_tier1_samsum_qwen2.5-7b-instruct_seed1 | 86cbef5 | False | prefix | 500 |
| 20261106_080419_t2_critique_revise_tier1_samsum_qwen2.5-7b-instruct_seed2 | 86cbef5 | False | prefix | 500 |
| 20261106_092714_t2_critique_revise_tier1_samsum_llama-3.1-8b-instruct_seed0 | 86cbef5 | False | prefix | 500 |
| 20261106_132948_t2_critique_revise_tier1_samsum_llama-3.1-8b-instruct_seed1 | 86cbef5 | False | prefix | 500 |
| 20261106_172944_t2_critique_revise_tier1_samsum_llama-3.1-8b-instruct_seed2 | 86cbef5 | False | prefix | 500 |
| 20261106_211651_t2_critique_revise_tier1_samsum_mistral-7b-instruct-v0.3_seed0 | 86cbef5 | False | prefix | 0 |
