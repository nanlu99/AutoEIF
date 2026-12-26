# Evaluation tables

Tables of the evaluation experiments in `experiments/`: system timing, the effect of switching off projection, recorded model versions, eligibility for candidate verification, literature formula comparisons and the outcome partitions of derivative and projection proposals. The tables rebuild from the shipped per-attempt data (`python experiments/module_replacement/analysis/regenerate_tables.py` for the module-replacement partitions; the other experiments have their own `rebuild_tables.py` or `compare.py`, see the experiment READMEs). Case identifiers (for example A15, F05) are those of the 40 cases in [`benchmarks/llm_alone_lit40/cases.v1.yaml`](../../benchmarks/llm_alone_lit40/cases.v1.yaml).

## Benchmark timing

The per-problem system runs (`experiments/module_replacement/data/E_per_case.csv`) record elapsed time for all 35 certified cases. The median is 155.45 seconds and the range is 100.10 to 388.96 seconds. The five cases without certificates lack timings. The records give total elapsed time per case without a breakdown by module.

## Projection with and without M3

The projection module (M3) is switched off on its own in the projection-off experiment (`experiments/projection_ablation/`; `python experiments/projection_ablation/compare.py` rebuilds the table). Each of the 35 problems uses its reference specification, without calling an LLM. The individual records (`experiments/projection_ablation/data/M3_off_per_case.csv`) give the certification decision for each problem.

| Tangent space and initial candidate | Problems | With projection | Without projection |
|---|---:|---:|---:|
| Full mean-zero space, including unrestricted histories (F05) | 29 | 29 | 29 |
| Restricted, already in the space (A15, C02, F04) | 3 | 3 | 3 |
| Restricted, projection needed (A16, F02, F03) | 3 | 3 | 0 |
| Total | 35 | 35 | 32 |

The LLM projection experiment uses five of the six restricted cases. The Cox score operator (C02) has no separate derivative representer to include in the prompt.

## Model identifiers and revisions

These settings apply to module replacement, translation and candidate judgments. The provers of the [proof records](proof-records.md) are configured separately.

| Requested ID | Returned ID | Client/server | Weight revision |
|---|---|---|---|
| `claude-haiku-5-5` | `claude-haiku-5-5` | Claude Code 2.1.311 | Hosted; unavailable |
| `claude-sonnet-5-5` | `claude-sonnet-5-5` | Claude Code 2.1.311 | Hosted; unavailable |
| `gpt-6-luna` | Not recorded in projection replies | Codex CLI 0.166.0 recorded for specification validation and candidate judging; not recorded for translation, differentiation or projection | Hosted; unavailable |
| `deepseek-flash` | `deepseek-flash` | Chat-completions API | Hosted; unavailable |
| `Qwen3.8-27B` | `Qwen3.8-27B` | vLLM 0.34.0, bf16 | `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` |
| `Llama-3.1-70B-Instruct` | `Llama-3.1-70B-Instruct` | vLLM 0.34.0, bf16 | `1605565b47bb9346c5515c34102e054115b4f98b` |
| `Llama-3.1-8B-Instruct` | `Llama-3.1-8B-Instruct` | vLLM 0.34.0, bf16 | `0e9e39f249a16976918f6564b8830bc894c89659` |

The Claude Code version is that of the client that ran the experiment; its reply records store the invocation arguments. Model IDs do not pin hosted weights. For `gpt-6-luna`, the table lists only the client versions recorded in the reply metadata.

## Eligibility for candidate verification

Of 160 constructed incorrect controls, 141 are converted to internal expressions and included in both system and LLM comparisons. Ten controls are not expressible in the internal format; nine lack a supported conversion (six Cox score-root controls and three average-density controls). These 19 are excluded, not scored as system rejections. The reported erroneous-acceptance denominator is 141.

## Literature formula comparisons

Formula comparison is distinct from certificate acceptance (35 of the 40 cases are certified). Exact matches allow notation alignment; equivalent forms additionally use declared identities. Refusal records the expected behavior of the formula-comparison implementation. Both Cox references use the coefficient scale. Of 35 matching formulas, 33 also pass numerical comparison; the continuous reference-population mean and continuous shift have symbolic evidence only.

| Literature family | Exact match | Equivalent | Refusal |
|---|---:|---:|---:|
| Moments, missing data, causal means, restricted models | 15 | 0 | 0 |
| Deductive-derivation examples and counterexamples | 4 | 0 | 3 |
| Cox score root and score operator | 2 | 0 | 0 |
| Incremental propensity interventions | 2 | 1 | 0 |
| Modified policies, mediation, continuous treatment | 3 | 3 | 2 |
| Bandit and sequential off-policy values | 5 | 0 | 0 |
| Total | 31 | 4 | 5 |

## Derivative replacement: full outcome partition

Each model has 165 attempts. Each attempt is assigned the first applicable outcome in the scoring order, so a category does not assert that all earlier checks succeeded. "Template equality not established" means that the equality check did not succeed; it does not decide mathematical equivalence. A positive verdict without a certificate is not a certified output. The 19 truncated DeepSeek replies reached the 32,000-token output limit; their finish reasons and token counts are in `experiments/module_replacement/data/deepseek_finish_reasons_C2.csv`.

| Outcome | Haiku | Sonnet | Luna | DeepSeek | Qwen | Llama 70B | Llama 8B |
|---|---:|---:|---:|---:|---:|---:|---:|
| Certified | 60 | 70 | 53 | 54 | 50 | 24 | 4 |
| Expression parse failed | 5 | 15 | 12 | 2 | 5 | 20 | 19 |
| Template equality not established | 61 | 49 | 64 | 53 | 63 | 52 | 10 |
| Numerical check failed | 5 | 5 | 5 | 5 | 5 | 7 | 1 |
| Lean proof failed | 19 | 18 | 10 | 24 | 31 | 4 | 0 |
| Code generation failed | 5 | 4 | 2 | 0 | 4 | 0 | 0 |
| Positive verdict without certificate | 5 | 4 | 3 | 2 | 2 | 0 | 0 |
| Invalid response | 1 | 0 | 12 | 1 | 1 | 55 | 131 |
| Truncated response | 0 | 0 | 0 | 19 | 0 | 0 | 0 |
| Required checks incomplete | 4 | 0 | 4 | 5 | 4 | 3 | 0 |
| Total | 165 | 165 | 165 | 165 | 165 | 165 | 165 |

## Projection replacement: full outcome partition

Each model has 25 attempts: five problems with five repetitions. A Lean or decoding failure does not decide mathematical correctness. All ten truncated DeepSeek replies concern the two Markov tasks, including one with partial visible content. All ten reached the 32,000-token output limit (`experiments/module_replacement/data/deepseek_finish_reasons_C3.csv`). The system's own candidates, submitted through the same interface, certify on all five problems (controls (`experiments/module_replacement/c3/controls/controls_summary.csv`)).

| Outcome | Haiku | Sonnet | Luna | DeepSeek | Qwen | Llama 70B | Llama 8B |
|---|---:|---:|---:|---:|---:|---:|---:|
| Certified | 10 | 10 | 6 | 10 | 10 | 0 | 0 |
| Tangent-space check failed | 9 | 4 | 0 | 0 | 0 | 0 | 0 |
| Lean check failed | 6 | 8 | 7 | 5 | 13 | 0 | 0 |
| Numerical check failed | 0 | 1 | 6 | 0 | 0 | 7 | 1 |
| Response-format failure | 0 | 2 | 1 | 0 | 0 | 10 | 24 |
| Expression decoding failed | 0 | 0 | 5 | 0 | 2 | 8 | 0 |
| Truncated at output limit | 0 | 0 | 0 | 10 | 0 | 0 | 0 |
| Total | 25 | 25 | 25 | 25 | 25 | 25 | 25 |
