# Module-replacement experiment

What happens when one module of the AutoEIF pipeline is taken away and a language model does its job instead? The pipeline has
five modules (M1 to M5). This directory replaces three of them, one at a time: M1 (read the English problem and write the typed
specification), M2 (differentiate: derive the influence function from the specification) and M3 (project onto the tangent space).
M4, candidate verification, is replaced in [`checker_comparison`](../checker_comparison/README.md). In rows D, C2 and C3 one
module is replaced by a model; the system does the rest, checks the result, and Lean certifies it. This directory holds the harness, the frozen prompts, the
per-attempt data, the raw replies of the open-weight models and the final tables.

Seven model configurations are in the released results: Claude Haiku 5.5, Claude Sonnet 5.5, OpenAI gpt-6-luna, DeepSeek deepseek-flash,
Qwen3.8-27B, Llama 3.1 70B Instruct and Llama 3.1 8B Instruct. Nothing here calls a model unless you ask it to, and no key is ever
stored: providers read keys from environment variables.

Related experiments in `experiments/`: [`spec_validation`](../spec_validation/README.md) (an LLM replaces M1 when the input is a specification), [`checker_comparison`](../checker_comparison/README.md)
(system versus language-model judges on the system's own correct candidates and constructed wrong candidates).
M3 removed without a model: see [`experiments/projection_ablation`](../projection_ablation/README.md).

## Results at a glance (release system)

Cell format: correct with certificate / wrong delivered / nothing (of N). Regenerated from `data/` by
`analysis/regenerate_tables.py` (`results/combined_seven_models_counts.md`); the discussion and every wrong-delivered certificate are in `results/RESULTS.md`.

| row (module removed) | Claude Haiku 5.5 | Claude Sonnet 5.5 | OpenAI gpt-6-luna | DeepSeek deepseek-flash | Qwen3.8-27B | Llama 3.1 70B | Llama 3.1 8B |
|---|---|---|---|---|---|---|---|
| nothing removed: system alone (E), of 40 | 35 / 0 / 5 | 35 / 0 / 5 | 35 / 0 / 5 | 35 / 0 / 5 | 35 / 0 / 5 | 35 / 0 / 5 | 35 / 0 / 5 |
| M1 removed (D-P1 [D-P5R]), of 200 | 91 / 0 / 109 [119 / 0 / 81] | 92 / 0 / 108 [151 / 0 / 49] | 64 / 0 / 136 [98 / 1 / 101] | 103 / 0 / 97 [146 / 0 / 54] | 95 / 0 / 105 [147 / 0 / 53] | 50 / 10 / 140 [72 / 11 / 117] | 11 / 4 / 185 [49 / 16 / 135] |
| M2 removed (C2, default [end-to-end]) | 60 / 0 / 105 [62 / 0 / 103] (of 165) | 70 / 0 / 95 [73 / 0 / 92] (of 165) | 53 / 0 / 112 [53 / 0 / 112] (of 165) | 54 / 0 / 111 [57 / 0 / 108] (of 165) | 50 / 0 / 115 [53 / 0 / 112] (of 165) | 24 / 0 / 141 [24 / 0 / 141] (of 165) | 4 / 0 / 161 [4 / 0 / 161] (of 165) |
| M3 removed (C3, 5 cases x 5), of 25 | 10 / 0 / 15 | 10 / 0 / 15 | 6 / 0 / 19 | 10 / 0 / 15 | 10 / 0 / 15 | 0 / 0 / 25 | 0 / 0 / 25 |

The alphabet-sensitivity row of C2 is in `results/RESULTS.md`.

Row names follow the generated table (`results/combined_seven_models_counts.md`). In the experiment names of `experiments/README.md`: "M1 removed" is specification
translation (arm D), "M2 removed" is target differentiation (arm C2), "M3 removed" is tangent-space projection (arm C3), and
"nothing removed" is the system alone (arm E). For specification translation the evaluation reports the detailed-prompt arm (D-P5R,
the bracketed numbers); the standard-prompt arm (D-P1) is also shipped.

## Terms: wrong delivered, mismatch flag, certificate

One vocabulary for the repository and the evaluation. "Positive verdict" = `FORMALLY_VERIFIED` (a Lean certificate) or `NUMERICALLY_VERIFIED_ONLY` (numerical checks pass, no Lean certificate), with the candidate not withheld by the output gate. "Certificate" = `FORMALLY_VERIFIED`.
The repository's cell label **wrong delivered** is not an adjudication: it is an automated outcome computed as described in the third column. No hand adjudication of the flagged attempts is shipped; the evaluation therefore calls the translation outcome a flag and says it is not adjudicated.

| term in this repository (where) | meaning | experiments that use it | how it is computed | wording in the evaluation |
|---|---|---|---|---|
| **correct** (cell, first number; `correct`/`CORRECT`) | a certificate for the reference problem | all arms | D: `FORMALLY_VERIFIED`, certified, and `d_score.same_problem` finds the same problem as the reference (same certified candidate hash, or same structural specification up to names, or equal Psi on the default laws). C2: certificate and the injected h equals the reference derivative (`c2/c2equal.py`, tiers 1 and 2). C3: `outcome = certified` (the stricter same-IR comparison is a column of `data/C3_attempts.csv`, not the table rule). `spec_validation`: as D. | "Matched and certified" (translation), "correct certified" (derivative table), "Reference certified" (M1 replaced) |
| **wrong delivered** (cell, middle number; `wrong`/`WRONG`) in arm D | a positive verdict (certificate or numerical-only) for a specification that the automated comparison finds different from the reference; in the five cases without a certifiable reference (B04 and the four non-regular cases B05, B06, E05, E07) any positive verdict | D (`d_score.classify`) (same classifier on the checks-off re-runs) | automated comparison with the reference specification, no judge, no hand reading: positive verdict and `not same_problem` (or no reference exists). In `data/D_attempts.csv`: 42 = 39 certificates + 3 numerical-only (Llama 3.1 70B 10 + 11, Llama 3.1 8B 4 + 16, gpt-6-luna 1 in D-P1 and D-P5R; 7 of the 42 are in the five cases without a reference) | **"mismatch flag"**: "the specification differed according to the automated comparison but received a positive result, which can be numerical only"; the 41 Llama flags "without independent adjudication", the Luna flag "unresolved" |
| **wrong delivered** (cell, middle number) in arm C2 | a positive verdict for an injected derivative h that is not the reference derivative | C2 (`c2/aggregate_models.py`) | positive verdict and `equals_reference` is false (equality undecided is listed apart as `positive_unverified`). 0 in the data | "incorrect certified": none |
| **wrong delivered** in arm C3 | (no column: the table counts `certified` as correct, everything else as nothing) | C3 | `outcome = certified` or not; the 25 A15 and 21 A16 certificates are all counted correct; the A16 certificates are described precisely in `results/WRONG_DELIVERED.md`, "Notes": no independent CAS comparison with the system's phi was computed, equality with the EIF follows from the Lean certificate and uniqueness. 0 wrong | "certificates obtained" from projections |
| **wrong delivered** in `spec_validation` (M1 replaced by an LLM) | a positive verdict that is not a correct certificate: on an input M1 rejects, any positive verdict; on a valid input, a different problem | `spec_validation` (`score.py`, `tables.py`) | automated: M1's own decision is the ground truth; the verdict comes from the system run. 143 = 141 certificates + 2 numerical-only; definition stated once in [`../spec_validation/README.md`](../spec_validation/README.md#definitions) | "certificates on invalid inputs" (the evaluation's count of certificates; the two numerical-only results are not certificates) |
| **wrong certificate** (file names `wrong_certificates.json`, class `certificate_WRONG`) | name of a wrong-delivered record; it also contains numerical-only results (`spec_validation` 2 of 143) | `spec_validation` | as above | not used |
| **false accept** (`checker_comparison`) | a constructed wrong candidate that a judge labels CORRECT, or that the system certifies | `checker_comparison` | judge verdict `CORRECT` on a candidate of truth `wrong` (verdict rule `judge_verdict.py`); system: outcome `certified` on such a candidate. Kernel: 0 of 141 | "incorrect candidates accepted" |
| **nothing** (cell, last number) | no positive verdict, or a positive verdict that is not a certificate for the reference problem (for example numerical-only for the reference problem, `same_problem_numeric_only`) | all arms | the complement of the two classes above | "Other" |

Readers who compare a count of the repository with a count of the evaluation: the repository number of a row is the number in the table above and is computed by the stated rule; where the evaluation uses the word "flag", the underlying repository outcome is `wrong delivered` of arm D and nothing more is claimed about it.

## The arms, in the evaluation's terminology

| arm | what the model does | what the system does | code |
|---|---|---|---|
| E | nothing | system alone on the reference spec (C01: beta scale) | `d_kernel_run` on `data/ref_specs/*.json` |
| D-P1 / D-P5R | translates the problem into the typed spec (D-P5R is the arm in the evaluation tables, D-P1 is also shipped; frozen prompt v3 / specialisation prompt + up to 2 repair rounds) | M2, M3, Lean | `collect --arm D-P1\|D-P5R`, then `d_prepare`, `d_kernel_run`, `d_score` |
| C2 | writes the function h from the typed spec (35 frozen prompts, 33 scored) | M3, Lean | `collect --arm C2`, then `c2/` (needs the hooked system) |
| C3 | projects (5 frozen prompts) | Lean | `collect --arm C3`, then `c3/` |

Cases are the 40 literature cases of `benchmarks/llm_alone_lit40/cases.v1.yaml` (strata: 16 typed-direct, 19 lifted, 5 without a
certificate: B04 and the four non-regular cases). Every attempt stays in the denominator; nothing is dropped after seeing outcomes
except the two C2 cases excluded before scoring because their positive control failed (`results/C2-CASES.md`; `results/C3-CASES.md` for C3).

## Models and exact settings

| model | route | version | effort / thinking | max output tokens | temperature, seed | repetitions |
|---|---|---|---|---|---|---|
| Claude Haiku 5.5 (`claude-haiku-5-5`), Claude Sonnet 5.5 (`claude-sonnet-5-5`) | Claude Code CLI, no tools (`--tools "" --strict-mcp-config --disable-slash-commands --setting-sources "" --no-session-persistence`), system message via `--system-prompt` | Claude Code 2.1.311 | `--effort` not passed (CLI default, medium) | 32000 | not settable; no seed | 5 independent calls per case (D, C2, C3) |
| OpenAI gpt-6-luna | Codex CLI (`codex exec`), no tools, system message as a model-instructions file | not stored for the replies of this experiment (see below); the `spec_validation` and `checker_comparison` runs record codex-cli 0.166.0 in every reply file | `reasoning_effort` medium, set explicitly | no cap is enforceable through `codex exec` (reservation 32000) | not settable; no seed | as above |
| DeepSeek deepseek-flash | DeepSeek API, OpenAI-compatible chat completions, system message as a system message; requests restricted to off-peak windows | API; returned model id `deepseek-flash` | default thinking | 32000 | vendor default; no seed | as above |
| Qwen3.8-27B (rev `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`) | local vLLM, bf16, loopback chat completions | vLLM 0.34.0 | thinking on (default chat template, `--reasoning-parser qwen3`, reasoning excluded from `content`) | 131072 (max-model-len 155648) | 1.0, top-p 1.0, seed 100 + repetition | 5 (seeds 100-104), every arm |
| Llama 3.1 70B Instruct (rev `1605565b47bb9346c5515c34102e054115b4f98b`), Llama 3.1 8B Instruct (rev `0e9e39f249a16976918f6564b8830bc894c89659`) | local vLLM, bf16 | vLLM 0.34.0 | n/a | 16384 (max-model-len 40960) | 1.0, top-p 1.0, seed 100 + repetition | 5 (seeds 100-104), every arm |

vLLM flags of the local runs: `--dtype bfloat16 --generation-config vllm --enforce-eager --seed 0 --gpu-memory-utilization 0.90` (Qwen additionally
`--reasoning-parser qwen3`). `--generation-config vllm` means that no sampling parameter other than temperature, top-p and seed is set.

All models receive the same system message ("You are a careful mathematical statistician. Answer the user's question.", sha256
`4bdc21b2bc60592a0f9a7eefaf18f2317f6ecaa7873540eb394f2a6ff34c1e85`, recorded as `system_sha256` in each reply file) and the frozen user text of
the arm; the local-model harness asserts that the sha256 of every rendered user text equals the frozen one before a request is sent.

* **Hosted models** (Haiku, Sonnet, Luna, DeepSeek): the replies of arms D, C2 and C3 are the stored replies of one collection per model.
  The per-reply records store the command line, not the client version: Claude Code is 2.1.311 (the installed client); the Codex client version of the Luna replies is not recorded. The `spec_validation` and `checker_comparison` runs use a pinned binary and record `codex-cli 0.166.0` per reply.
  Hosted models change without notice: a re-collection will not reproduce these replies.
* **Local models** (Qwen3.8-27B, Llama 3.1 70B, Llama 3.1 8B) were collected with one
  decoding setting per model, identical in every arm (D-P1, D-P5R incl. repair rounds, C2, C3), so the arms differ only in the task.
  No reply stopped at the output cap in any arm (0 of 1,785 slots; `unified_rerun/trunc_table.md` has the token percentiles; a Qwen reply can use
  more than 100,000 reasoning tokens; C2 median 21k). The collection took about 35 GPU-hours for the three models.

## Which system

All scores come from the `src/` of this release: arms E, D, C2 (33 cases incl. C01) and C3. For C2 the model's `h` is injected through a hooked
copy of this `src/` (`c2/make_hooked_kernel.sh`). For the five C01 slots per model of arm C2 the
system facts of C01 on this `src/` are the frozen ones and the positive controls certify. C01 is on the
beta scale in every arm (see "Limitations").

Replies do not depend on the system, so a system change does not require new model calls; only the scoring stage reruns.

## Setup

```
pip install -e .                       # from the repository root: provides the `autoeif` package (or: export PYTHONPATH=src)
export PYTHONPATH=src
python -m experiments.module_replacement.verify_frozen     # all frozen prompts byte-identical to the originals; no model call
```

Run everything from the repository root. The translation prompt of the experiment is **v3**. The package does not ship v3 (it ships `v1`, `v2`, `v6` and the default `v7`, `autoeif.nl.PROMPT_VERSIONS`), so `prompts_d.py` renders the frozen v3 text from `prompts/templates/D_P1_user_template.txt`.
Do not change that file if you want the frozen prompts of the experiment. `prompts/SHA256SUMS` pins every frozen prompt; the prompt files of `prompts/c2/`, `prompts/c3/` and `prompts/templates/` are
byte-identical to what the models received (they are hash-pinned and are not edited). Of `prompts/templates/`, the code reads only
`D_P1_user_template.txt`. The other files there are reference copies, hash-listed and read by no code: `C2_TEMPLATE.md` and
`C3_TEMPLATE.txt` (the templates of the per-case prompts in `prompts/c2/` and `prompts/c3/`, which the code reads pre-rendered),
`D_P5_user_template.txt` (the round-0 D-P5R prompt, which `prompts_d.py` builds from the D-P1 text) and the two `D_P5R_repair_*`
templates (the repair rounds that `collect.repair_prompt_single` and `collect.repair_text` build; the comments in both name collector code of the original layout that is not shipped, `D/harness/haiku_collect.py` and `collect.py scaffolded()`; the shipped equivalents are `collect.repair_prompt_single` and `collect.repair_text`). The shared system message is `benchmarks/llm_alone_lit40/configs/system.v1.txt`.

Other files: `prompts/examples/` holds the rendered D-P1 and D-P5R round-0 prompts of A12 and `prompts/crosscheck/rendered_prompt_sha256.json` the sha256 of the rendered D-P1 and D-P5 prompts of all 40 cases (both checked by `verify_frozen`, not listed in `SHA256SUMS`); `data/idmap.json` maps case ids to public packet ids; `data/target_equiv_cache.json` seeds the target-equality cache of `d_score.py`; `data/c2/` holds the C2 case inputs (specification, alphabet, system facts) and exclusions.

## Model configuration (environment variables only)

| `--provider` | endpoint | variables |
|---|---|---|
| `openai` | any OpenAI-compatible `/chat/completions` (OpenAI, DeepSeek, ...) | `MR_OPENAI_BASE_URL` (default `https://api.openai.com/v1`); key from `$OPENAI_API_KEY` or the variable named by `--api-key-env` |
| `anthropic` | Anthropic Messages API | `ANTHROPIC_API_KEY` (or `--api-key-env`), optional `ANTHROPIC_BASE_URL` |
| `vllm` | local vLLM / OpenAI-compatible server | `MR_VLLM_BASE_URL` (default `http://127.0.0.1:8000/v1`), optional `MR_VLLM_API_KEY` |
| `mock` | none | for dry runs |

This harness reaches the hosted models through their HTTP APIs; the released hosted replies were collected through the vendors' command-line
clients (above), so a rerun through `collect.py` is close to, not byte-identical with, the released replies. To reproduce the local settings:
`--provider vllm --system lit40 --temperature 1 --top-p 1 --seed-base 100 --max-tokens N` (N = 131072 for Qwen, 16384 for Llama) against a server started with
the flags above; the local runs used `unified_rerun/ur.py` (`build` writes the frozen request lists, `collect` calls the server; `UR_DIR` is its
work directory) and `unified_rerun/serve_collect.sbatch` (vLLM on loopback inside the job; adapt partition and environments to your site).

## Run one arm on one case

```
export OPENAI_API_KEY=...                       # in your shell only
python -m experiments.module_replacement.collect --arm D-P1 --case A12_ate --rep 0 \
    --provider openai --model MODEL_ID --tag mymodel --out runs
# dry run, no network:
python -m experiments.module_replacement.collect --arm D-P5R --case A12_ate --rep 0 --provider mock --model mock --tag mock --out runs
```

Output: `runs/<arm>/<tag>/<case>__r<rep>.json`, resumable (finished slots are skipped). `--case` is
repeatable; without it the arm's full case list is run (40 cases for D, 35 for C2, 5 for C3).
`--dry-print` shows the rendered prompt. Repetitions default to 0-4. Case ids are those of `benchmarks/llm_alone_lit40/cases.v1.yaml`.

Score arm D (the system stage needs Lean; run it on a compute node, not a login node):

```
export MR_RAW=$PWD/runs MR_WORK=$PWD/work
python -m experiments.module_replacement.d_prepare mymodel          # parse replies, write work/kernel/specs, a queue file
# for every line "SPEC OUTDIR" of work/kernel/queue/*.txt:
python -m experiments.module_replacement.d_kernel_run SPEC OUTDIR
python -m experiments.module_replacement.d_score mymodel            # work/scored/mymodel/<variant>.jsonl: CORRECT / WRONG / NOTHING
```

Arm E: `python -m experiments.module_replacement.d_kernel_run experiments/module_replacement/data/ref_specs/A12_ate.json work/ref/A12_ate` per reference spec (the 35
certifiable cases; the 5 others have none and count as "nothing"). `data/ref_runs/` holds the system summaries of the references;
`data/E_per_case.csv` the per-case verdicts, routes and timings of arm E.

### Arm C2 (M2 removed): system with the derivative-replacement hook

C2 injects the model's h in place of the system's derivative. That needs a six-line hook in `pipeline.py` (`c2/hook.patch`, applied to a
COPY of the repository's `src/`; the repository is never modified; with the hook global left at `None` the system is unchanged).

```
bash experiments/module_replacement/c2/make_hooked_kernel.sh "$PWD" /scratch/kernel_c2   # copy of the repo with the hook; run once
export MR_WORK=$PWD/work MR_RAW=$PWD/runs PYTHONPATH=/scratch/kernel_c2/src   # + the Lean environment of your site
python experiments/module_replacement/c2/parse_replies.py mymodel   # runs/C2/mymodel/<case>__r<k>.json -> work/c2/replies/mymodel/*.json (reads h)
python experiments/module_replacement/c2/c2_driver.py refs          # reference candidates from the unchanged system (no Lean), once
python experiments/module_replacement/c2/c2_driver.py slots mymodel # injections and lists/rep_mymodel.txt: lines "CASE KEY MODE"
python experiments/module_replacement/c2/c2_driver.py run CASE KEY MODE   # per line (heavy, Lean); modes default and e2e
python experiments/module_replacement/c2/c2_driver.py table mymodel > c2_slots_mymodel.csv   # per-slot outcomes (outcome columns of data/C2_slots.csv)
```
The alphabet-sensitivity row additionally needs `c2/make_sens.py MODEL` and the runs it lists. C01 (Cox score root on the beta scale): its prompt (`prompts/c2/C01_cox_beta_ift.md`, sha256 `0c88c0f4...`) is the unchanged frozen template
with the C01 packet and a hand-written alphabet (`data/c2/cases/C01_cox_beta_ift/`).

### Arm C3 (M3 removed)

```
export MR_WORK=$PWD/work MR_RAW=$PWD/runs PYTHONPATH=$PWD/src:$PWD:$PWD/experiments/module_replacement/c3    # run from the repo root
for c in A15_score_span_mean A16_factorized_known_propensity F02_finite_h2_mdp F03_finite_h3_mdp F04_infinite_discounted; do
  python experiments/module_replacement/c3/facts.py $c --lean            # system alone: frozen task hash, system phi
  python experiments/module_replacement/c3/controls.py $c --lean
  python experiments/module_replacement/c3/score_replies.py $c mymodel --lean   # runs/C3/mymodel/<case>__r<k>.json
done
python experiments/module_replacement/c3/c3_table.py --model "My Model" --tag mymodel --scored work/c3/scored
```

The records of `c3/controls.py` (the system's own candidates through the candidate interface; five of five certify) are shipped in [`c3/controls/`](c3/controls/README.md).

### Notation bridge (used by `experiments/checker_comparison`)

`b/bridge_lib.py` and `b/bridges/<case>.py` convert a candidate formula written in the alphabet of the reference solutions of
`benchmarks/llm_alone_lit40/grading/refs/` into the system's alphabet and canonical IR (`data/b/frozen_cases.txt`: the 34 bridged cases;
`data/b/excluded_cases.json`: the case without a bridge). `final_scoring/prep_b_cells.py pool` bridges the 196 entries of
`data/judge_pool.json`: the 160 constructed wrong candidates (origin `control`) and the 36 reference formulas (origin `reference`, which also give the public packet id), and `b/run_b.py KEY`
checks one bridged candidate with Lean. `checker_comparison` uses them to turn its constructed wrong candidates into internal objects. Run from the repo root with
`PYTHONPATH=$PWD/src:$PWD:$PWD/experiments/module_replacement/b MR_WORK=$PWD/work`.

## Regenerate the tables

All per-attempt CSVs are in `data/`: `D_attempts.csv`, `E_per_case.csv`, `C2_slots.csv`, `C3_attempts.csv` (one row per model reply, with outcome and certificate status).

```
python experiments/module_replacement/analysis/regenerate_tables.py --out /tmp/combined_seven_models_counts.md
diff /tmp/combined_seven_models_counts.md experiments/module_replacement/results/combined_seven_models_counts.md
```

Expected: no difference (standard library only; no model, system run or Lean). In `data/C3_attempts.csv` the repetitions of the four hosted models are numbered 100-104 and those of the local models 0-4.

## Raw replies of the open-weight models

`raw_local/<model>/<arm>.tar.zst` (`tar --zstd -xf`, or `zstd -d` and then `tar -x`) holds every reply record of the local runs for Qwen3.8-27B,
Llama 3.1 70B and Llama 3.1 8B: arms D-P1, D-P5R (all rounds), C2 and C3, and the C01 replies of C2 (`C2-C01`). Each record carries the request hash,
the prompt and system hashes, the sampling parameters, token usage and finish reason. Cluster paths inside the records were replaced by `<path>`.
The reasoning traces of D, C2 and C3 are included. The F04 replies of all seven models are shipped (`c3/f04_replies/`); the other replies of the hosted models are not.

## Truncated DeepSeek replies (finish reasons and token counts)

The raw replies of the hosted models are not shipped, but the end of the DeepSeek replies is: `data/deepseek_finish_reasons_C2.csv` (170 reply
records of arm C2) and `data/deepseek_finish_reasons_C3.csv` (25 records of arm C3) list, per reply, the `finish_reason` the API returned, the input,
output and reasoning token counts, and whether the reply has visible content after the reasoning. 19 of the 170 C2 records and 10 of the 25 C3 records
have `finish_reason = length`: the reply reached the output limit of 32,000 tokens (every one of the 29 reports exactly 32,000 output tokens, reasoning
included). One C2 and one C3 truncated reply have partial visible content; the others have none. Those 29 replies are the `truncated` slots of
`data/C2_slots.csv` (19 of 165 scored slots) and of `data/C3_attempts.csv` (10 of 25). `python experiments/module_replacement/analysis/deepseek_finish_reasons.py`
recomputes the counts and compares them with the two tables; `--raw DIR` rebuilds the CSVs from the raw records.

## Limitations

* **Hosted replies are not repeatable.** They come from one collection per model; the version of the Codex client for Luna is unknown (above).
  The hosted and the open-weight models were collected at different times and through different routes (CLI, API, vLLM): rows are comparable within a model,
  not as a leaderboard. The conclusions rest on within-model contrasts (the rows of the table).
* **The local models use one setting per model across arms, the hosted models do not.** Hosted models expose no temperature and no seed; the local arms use five seeds. Qwen runs with thinking on, the others do not think by default; token budgets differ by route.
* **C01 slots of C2, local models**: the five C01 replies of each local model are in `raw_local/<model>/C2-C01.tar.zst` (separate from `C2.tar.zst`) and are included: the C2 cell has 165 slots for every model. C01 yields 0 / 0 / 5 for every model
  (Llama 3.1 70B: four replies invalid, one parsed and failed the numerical layer).
* **C2 and C3 depend on injection hooks and exclusion rules** (`results/C2-CASES.md`, `results/C3-CASES.md`): C02 and F04 are excluded from C2 because the
  system's own h cannot be injected through the hook for them; C02 is not prompted in C3 (no retained derivative).
* **A certificate is for the specification the system was given.** A translation that yields a well-formed
  specification of another problem is delivered with a certificate (or a numerical-only result). The wrong-delivered cells of D (Llama 70B 10 and 11, Llama 8B 4 and 16, Luna 1) are
  the attempts whose positive verdict the automated comparison flags as a different problem from the reference (see "Terms"); they are not adjudicated, and they are listed one by one in `results/WRONG_DELIVERED.md`.
* **C01 reference scale.** Arms E, D, C2 (and `spec_validation`, `checker_comparison`) all use the BETA-scale reference of C01, the Cox coefficient beta = log w:
  `data/ref_specs/C01_cox_beta_ift.json` is `benchmarks/literature_eif/specs/json/cox_score_root_log.json` (typed `cox_score_root`, `estimand.scale` "log").
  The hazard-ratio (w) spec (`data/ref_specs/C01_cox_beta_ift__w_scale.json`, `data/ref_runs/C01_cox_beta_ift__w_scale/`) is neither the reference nor an
  accepted alternate; its candidate differs from the beta candidate by the factor w. **E** certifies the beta spec (`FORMALLY_VERIFIED`, route `cox_score_root`).
  **D**: the frozen translation prompts (v3, P5) list `cox_score_root` without a `scale` field and describe it as reported on the w scale, so a translation cannot say "beta" in that kind; the models'
  only route to the beta target is `cox_ph_score_operator` (theta, the Cox coefficient), which is the accepted alternate `cox_model_form`, and every correct C01
  translation in the data is of that form. A `cox_score_root` without `scale: "log"` is a scale mismatch (`d_refs.structural_equal`); none was written. The notation bridge of C01 (`b/bridges/C01_cox_beta_ift.py`) is not built: the atoms beta, exp(X beta), Lam_T and K_T of the reference solution have no system form (the system
  carries the compensator as the single nuisance kappa); `checker_comparison` therefore does not use C01 wrong candidates.
* **One Llama 3.1 70B attempt of `experiments/spec_validation` is not scored** (its system run ran out of memory at 32, 120 and 480 GB); it is counted as "nothing" and documented in that README. Everything else of Llama 3.1 70B is complete in all experiments.
* Model outputs are stochastic and hosted models change: a rerun will give numbers near, not equal to, the released ones. Cost: per model, 200 x 2 translation
  attempts plus repairs, 165 C2 and 25 C3 replies; Qwen replies can exceed 100,000 reasoning tokens. Estimate with a handful of
  slots (`--case`) before launching an arm, and keep keys out of files.

