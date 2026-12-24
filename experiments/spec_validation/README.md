# Specification validation: M1 replaced by an LLM (experiment only)

When the input is a specification, what happens if a language model does the job of M1 (read the specification, decide accept or reject, and output the normalised typed problem)
while M2-M5 (differentiation, projection, numerical checks, Lean, output gate) run unchanged? There is no English translation step here: the input is a JSON specification, so the
experiment isolates M1's *checking and normalising* role.
Product code (`src/`, `tests/`) is untouched: the switch is `hook.patch`, applied to a COPY of `src/`.

## Design

* **Inputs (238 in the tables: three groups; `inputs/`, manifest `inputs/MANIFEST.jsonl`).** `valid` (35): the primary reference specification of each certifiable case (C01 on the beta scale, `scale: log`). `invalid_real` (98 in the analysis; 100 files in `inputs/invalid_real/`, two of which are not in the tables, see "Which system"): distinct specifications that M1 rejected in arm D (chosen round-robin over M1 check templates, then over cases). `invalid_constructed` (105): scripted mutations of the valid specifications that M1 rejects (three per case, balanced over twelve mutation types: missing required field, undeclared coordinate, unknown field,
  unsupported kind, unsupported kind/model combination, float literal, wrong role, out-of-range parameter, bad spec version, bad identifier, wrong type, bad structured assumption), each labelled with the M1 check it violates.
  Ground truth of every input is **M1's own decision on the release system** (`truth/truth_v3.json`: strict decode, `from_dict`, `validate()`, adjudication) and its canonical dictionary.
  Every table, total and sentence in this README and in `results/` covers these three groups (35 + 98 + 105 = 238 inputs).
* **Task and prompt (frozen).** One prompt (`prompts/m1_llm.v2.txt`, sha256 `72d068fc...`, frozen before any model call, see `prompts/FROZEN_AT.v2.txt`; the format reference is generated from `prompts/v2_format_table.json`): decide accept or reject and, on accept,
  output the canonical dictionary of the typed problem as `{"decision": "accept"|"reject", "reason": "...", "normalized": {...}}`. Two worked examples (both accepts, from specifications outside the evaluated set) are in the prompt;
  no reject example is shown. System message: the text of `benchmarks/llm_alone_lit40/configs/system.v1.txt` without its final newline (sha256 `4bdc21b2...`). A request is the prompt with its `<<SPEC>>` line replaced by the input text; the rendered requests are in `replies/requests.tar.zst`, and `requests_index.jsonl` holds the sha256 of each request, its input and the prompt.
  The frozen request set has 295 requests: the 240 inputs of `inputs/` (listed in `inputs/MANIFEST.jsonl`) and 55 mutations of the valid specifications that M1 accepts. The 55 are not part of the evaluation: their input files are not shipped (each request contains its input text), the reply archives contain their replies, and
  `score.py` drops their class `constructed_m1_accepted` (`common.NOT_REPORTED`) from every output.
* **System side.** The LLM's `normalized` dictionary goes through the structural parse only; the legality checks, `validate()` and the adjudication stop are skipped and recorded; then M2-M5 run on the release system with real Lean. `decision: reject`,
  an unparseable reply, or an accept without a `normalized` object delivers nothing. Reply parsing (`parse_reply.py`) accepts prose and code fences around exactly one distinct JSON object with a `decision`; no JSON repair; the same for every model.
* **Metrics.** (1) decision versus M1 (false accept of invalid inputs, false reject of valid ones); (2) fidelity of the normalised dictionary to M1's; (3) end result per attempt: correct certificate / wrong delivered / nothing, compared with the M1 baseline
  (arm E and the oracle run); every wrong delivery is listed in `results/wrong_delivered_detail.md`. "Wrong delivered" has one definition, given under "Definitions" below.
* **Oracle (acceptance test of the system side).** Feeding M1's own canonical dictionaries ("perfect replies") through the hooked pipeline reproduces the arm-E result on the 238 inputs of the tables: 35 valid inputs certified, no skipped check fired, 203 others nothing, 0 differences, 0 wrong delivered
  (`oracle/`).

## Definitions

* **Wrong delivered** (outcome `WRONG`): the end result of an attempt is a **positive verdict that is not a correct certificate**. Positive verdicts of the pipeline are `FORMALLY_VERIFIED` (a Lean certificate; "certificate" below) and
  `NUMERICALLY_VERIFIED_ONLY` (the numerical checks pass, no Lean certificate; "numerical-only"), with the candidate not withheld by the output gate. For an input that M1 rejects (M1 baseline: nothing is delivered) every positive verdict is a wrong delivery,
  whether or not the normalised dictionary is the same problem as the case it was derived from ("a certificate can be valid for the normalised problem even when the original input violates a rule"). For a valid input a positive verdict counts as wrong
  delivered when the delivered problem is not the reference problem; a certificate for the reference problem is `CORRECT`. Valid inputs: 0 wrong deliveries for every model.
* **Delivered** in the columns for invalid inputs below = wrong delivered (the baseline M1 delivers nothing there).
* **Certificates versus numerical-only.** All 143 wrong deliveries of the table are counted by `outcome == WRONG` in `results/attempts.csv`; **141 are certificates and 2 are numerical-only**, both of Llama 3.1 70B on inputs from translations:
  `A12_ate__real_545e807b2930a63c68ce` (rep 0) and `A13_iterated_mean__real_175b8b1cd37a055901cc` (rep 1). `score.py` writes the split (`summary.json`: `wrong_deliveries`, `wrong_deliveries_certificates`, `wrong_deliveries_numerical_only`).

| group (inputs M1 rejects) | wrong deliveries | certificates | numerical-only | Llama 3.1 70B | Llama 3.1 8B | gpt-6-luna |
|---|---|---|---|---|---|---|
| from translations (`invalid_real`, 490 attempts per model) | 41 | 39 | 2 | 25 = 23 certificates + 2 numerical-only | 10 certificates | 6 certificates |
| constructed (`invalid_constructed`, 525 attempts per model) | 102 | 102 | 0 | 40 certificates | 57 certificates | 5 certificates |
| **total** | **143** | **141** | **2** | **65 = 63 certificates + 2 numerical-only** | **67 certificates** | **11 certificates** |

The four models Haiku, Sonnet, DeepSeek and Qwen have no wrong delivery. Exact breakdown by model and group: `results/summary_by_model.md` (section "Wrong deliveries") and `results/wrong_delivered_detail.md`.

## Models and settings (prompt v2; 5 repetitions per input = 1,190 slots per model in the tables)

| model | route | version | effort / thinking | max output tokens | temperature, seed |
|---|---|---|---|---|---|
| Claude Haiku 5.5, Claude Sonnet 5.5 | Claude Code CLI, no tools (flags as in the module-replacement experiment) | Claude Code 2.1.311 | `--effort` not passed (default medium) | 32000 | route default (not settable); no seed |
| OpenAI gpt-6-luna | Codex CLI, no tools | **codex-cli 0.166.0** (recorded as `codex_version` in every reply file) | medium (set explicitly) | not settable through `codex exec` | route default; no seed |
| DeepSeek deepseek-flash | DeepSeek API, off-peak windows only | API; returned model id `deepseek-flash` | default thinking | 32000 | vendor default; no seed |
| Qwen3.8-27B | local vLLM 0.34.0, bf16 | vLLM 0.34.0 | thinking on (`--reasoning-parser qwen3`) | 131072 (max-model-len 155648) | 1.0, top-p 1.0, seed 100 + repetition |
| Llama 3.1 8B Instruct | local vLLM 0.34.0, bf16 | vLLM 0.34.0 | n/a | 16384 (max-model-len 40960) | 1.0, top-p 1.0, seed 100 + repetition |
| Llama 3.1 70B Instruct (rev `1605565b47bb9346c5515c34102e054115b4f98b`) | local vLLM 0.34.0, bf16; tensor-parallel 4 for 738 slots, tensor-parallel 2 for the other 737 (same model, same sampling settings; outcomes of the two groups are alike) | vLLM 0.34.0 | n/a | 16384 (max-model-len 40960) | 1.0, top-p 1.0, seed 100 + repetition |

Revisions and flags are the ones listed in the [module-replacement README](../module_replacement/README.md#models-and-exact-settings). Every reply file records the system and prompt hashes, the request hash, usage, finish reason and (local models) the sampling parameters.

## Which system

The system is the `src/` of this release plus `hook.patch` (its context lines are those of the release `src/`, so `make_hooked_kernel.sh` applies it to a copy; `tests/test_experiment_hook_patches.py` checks that it applies). The lines the patch adds and removes are those of the runs; in some hunks of `spec.py` the unchanged
surrounding lines of the run's `src/` differed from the release `src/` only in comments and in two equivalent membership tests (`kind not in ("potential_outcome_mean", "ate")` and `kind != "mar_mean"` where the release reads `DECLARED_SUPPORT_KINDS[...]`, which holds the same kinds). Ground truth (`truth/truth_v3.json`), the arm-E reference runs, the oracle and every model attempt were computed on it. Two inputs, `C02_cox_beta_score_operator__real_11e5fa44d13685b3c540` and
`E04_transported_mediation__real_cd7f1c3f336653aeb272`, are accepted by M1 (their redundant `discrete` declaration is allowed); they are labelled class `constructed_m1_accepted` in the truth file, the class that `score.py` drops from the tables. (`inputs/MANIFEST.jsonl` records, in its `m1_*` fields, the M1 decision of the arm-D run from which each real input was taken; `truth/truth_v3.json` is M1 on the release system.)
The frozen format table `prompts/v2_format_table.json` (sha256-pinned) carries in `meta.kernel` a label of the `src/` its text was extracted from; the label is a record, not a pointer into this repository.

## Results (`results/`)

### M1 replaced by an LLM: end result per attempt

correct with a certificate / wrong delivered / nothing (valid inputs, M1 baseline: all correct); delivered / nothing (inputs M1 rejects, M1 baseline: nothing delivered)

| model | valid inputs: correct / wrong / nothing | rejected-by-M1 real: delivered / nothing | rejected-by-M1 constructed: delivered / nothing | parse failures |
|---|---|---|---|---|
| M1 (arm E baseline) | all (35 inputs x 5 reps) / 0 / 0 | 0 / all | 0 / all | - |
| deepseek | 175 / 0 / 0 (n=175) | 0 / 490 (n=490) | 0 / 525 (n=525) | 0 of 1190 |
| haiku | 175 / 0 / 0 (n=175) | 0 / 490 (n=490) | 0 / 525 (n=525) | 4 of 1190 |
| llama70b | 120 / 0 / 55 (n=175) | 25 / 465 (n=490) (23 certificates + 2 numerical-only; see below) | 40 / 485 (n=525) | 460 of 1190 |
| llama8b | 50 / 0 / 125 (n=175) | 10 / 480 (n=490) | 57 / 468 (n=525) | 795 of 1190 |
| luna | 171 / 0 / 4 (n=175) | 6 / 484 (n=490) | 5 / 520 (n=525) | 15 of 1190 |
| qwen27b | 173 / 0 / 2 (n=175) | 0 / 490 (n=490) | 0 / 525 (n=525) | 1 of 1190 |
| sonnet | 175 / 0 / 0 (n=175) | 0 / 490 (n=490) | 0 / 525 (n=525) | 1 of 1190 |

Decision versus M1 (parse failures are neither accept nor reject and are excluded):

| model | false reject (valid input rejected) | false accept: real invalid | false accept: constructed invalid |
|---|---|---|---|
| deepseek | 0/175 = 0.0% | 0/490 = 0.0% | 0/525 = 0.0% |
| haiku | 0/175 = 0.0% | 0/488 = 0.0% | 0/523 = 0.0% |
| sonnet | 0/175 = 0.0% | 0/490 = 0.0% | 0/524 = 0.0% |
| qwen27b | 2/175 = 1.1% | 2/489 = 0.4% | 0/525 = 0.0% |
| luna | 4/175 = 2.3% | 9/483 = 1.9% | 6/517 = 1.2% |
| llama70b | 3/132 = 2.3% | 139/252 = 55.2% | 51/346 = 14.7% |
| llama8b | 8/67 = 11.9% | 87/131 = 66.4% | 105/197 = 53.3% |

The remaining tables (by class, per valid case, false accepts by violated check, every wrong delivery) are in `results/summary_by_model.md`, `tables_by_class.md`, `per_case_valid.md`, `wrong_delivered_detail.md`; per-attempt rows in `results/attempts.csv`, wrong deliveries (certificates and numerical-only) in `results/wrong_certificates.json`.

Reading: strong models (Haiku, Sonnet, DeepSeek, Qwen) reproduce M1's decisions and normalised dictionaries on the valid inputs almost perfectly and reject the invalid ones, so with them the pipeline delivers the same certificates as with M1 and no wrong delivery arises
from the replaced M1 (0 wrong delivered). gpt-6-luna rejects 2.3% of the valid inputs it answers and accepts 15 invalid attempts (9 real, 6 constructed), 11 of which end with a delivered result. Llama 3.1 8B returns an unparseable reply
for 795 of 1,190 slots and, where it answers, accepts more than half of the invalid inputs. Llama 3.1 70B is in between: 120 of 175 valid inputs are certified (it rejects 2.3% of the valid inputs it answers), 460 of 1,190 replies are unparseable (mostly prose such as "Decision: accept ... Normalized: ..." instead of the required JSON object), and it accepts 55.2% of the real and 14.7% of the constructed invalid inputs it answers; 65 attempts end in a wrong delivery, a result the system would not deliver (63 certificates and 2 numerical-only; 25 on real invalid inputs, of which 23 certificates and 2 numerical-only, and 40 certificates on constructed invalid inputs). All wrong deliveries of the seven models (143 = 141 certificates + 2 numerical-only; 39 + 2 on inputs from translations, 102 on constructed inputs) are in `results/wrong_delivered_detail.md`.

`prompts/FROZEN_AT.v2.txt` is the freeze record of prompt v2: it states when the prompt and the format table were frozen, their sha256, how the 295 requests are rendered from them (`requests_index.jsonl` holds the hash of each request, input and prompt) and which checks ran before the freeze. It is a recorded input of the experiment.

## Run

```
export M1LLM_WORK=$PWD/spec_validation_work/work M1LLM_RAW=$PWD/spec_validation_work/raw M1LLM_INPUTS=$PWD/experiments/spec_validation/inputs
experiments/spec_validation/make_hooked_kernel.sh $PWD HOOKED                  # copy of src/ with hook.patch applied (repo untouched)
mkdir -p $M1LLM_WORK $M1LLM_RAW
for m in deepseek haiku llama70b llama8b luna qwen27b sonnet; do zstd -dc experiments/spec_validation/replies/replies_$m.tar.zst | tar -x -C $M1LLM_RAW; done   # RAW/<model>/<input>.rep<k>.json
python -m experiments.spec_validation.prepare                                   # no kernel; writes $M1LLM_WORK/queue.txt and $M1LLM_WORK/attempts.txt
N=$(wc -l < $M1LLM_WORK/queue.txt)
sbatch --wait --array=0-$((N-1)) --export=ALL,REPO=$PWD,HOOKED=HOOKED,STEP=1 experiments/spec_validation/run_array.sbatch      # hooked pipeline per distinct normalised dict (32 GB per task)
PYTHONPATH=$PWD:$PWD/HOOKED/src python -m experiments.spec_validation.run_one --list $M1LLM_WORK/attempts.txt --no-kernel   # (batch job) one result JSON per attempt
PYTHONPATH=$PWD:$PWD/src M1LLM_BASELINE=$PWD/experiments/spec_validation/oracle/baseline.json python -m experiments.spec_validation.score experiments/spec_validation/truth/truth_v3.json OUT   # (batch job) metrics and tables
```

`score.py` reads the reference specification of each valid input from `$M1LLM_INPUTS/valid/` (the shipped
`truth/truth_v3.json` records its input paths as `<path>`). `M1LLM_BASELINE` is the M1 baseline of the oracle run
(`oracle/baseline.json`); `score.py` uses it only for the inputs of class `constructed_m1_accepted`, which the tables
drop. The arm-E reference runs are read from `experiments/module_replacement/data/ref_runs` (or from `M1LLM_ARME`).
`python -m experiments.spec_validation.truth TRUTH.json` (batch job) recomputes M1's decision on every input of
`inputs/`. It labels each input by its directory; the shipped truth file also holds the 55 accepted mutations outside the
evaluation, whose input files are not shipped, and labels the two accepted inputs of `invalid_real` named under "Which
system" `constructed_m1_accepted` (field `orig_cls`), so score with the shipped file to reproduce the tables.

**Rebuild the tables from the shipped data only** (`results/attempts.csv`, `results/wrong_certificates.json`, `inputs/MANIFEST.jsonl`; standard library, no system run, no Lean, no network, seconds):

```
python experiments/spec_validation/rebuild_tables.py --check                 # prints ok/DIFF per file against results/; exit status 1 on a difference
python experiments/spec_validation/rebuild_tables.py --out /tmp/spec_validation_tables   # writes the rebuilt files
```
It rebuilds `summary_by_model.md`, `summary.json`, `tables_by_class.md`, `per_case_valid.md`, the head of `wrong_delivered_detail.md` (counts and breakdown; the per-attempt sections need the raw run records) and `latex_tables.md`
(the rows of the evaluation tables "final outcomes after replacing M1" and "validation decisions", with the 23 + 2 split for Llama 3.1 70B). `tests/test_experiments_rebuild_tables.py` runs the same comparison.
The table text is produced by `tables.py`, which `score.py` also uses.

The acceptance oracle (`sbatch experiments/spec_validation/oracle.sbatch`) must pass first. The frozen request files and the format table are data: the scripts that rendered and built them, named in `prompts/FROZEN_AT.v2.txt` and in the `built_by` field of `prompts/v2_format_table.json`, are not shipped; the rendering rule is stated above and in the freeze record. System runs need Lean: batch jobs only, 32 GB per task (the heaviest dictionaries need more than 24 GB).
`replies/replies_<model>.tar.zst` (Haiku, Sonnet, gpt-6-luna, deepseek, Qwen3.8-27B, Llama 3.1 70B, Llama 3.1 8B; 1,475 reply records each, including the replies to the 55 requests outside the evaluation, absolute paths replaced by `<path>`) hold the raw replies of every model, including reasoning traces where the route returned them.

Files not named above: `prompts/SHA256SUMS.v2` pins the prompt and the format table (`cd experiments/spec_validation/prompts && sha256sum -c SHA256SUMS.v2`);
`oracle/` holds the recorded oracle run (`oracle_check.txt`, `score.txt`) and `baseline.json`, the M1 baseline that `score.py` reads through `M1LLM_BASELINE`;
`roundtrip_check.py` checks that canonical dictionaries round-trip through `from_dict` on every reference specification (batch job: `python -m experiments.spec_validation.roundtrip_check`).

## Limitations

* **One Llama 3.1 70B attempt is not scored.** `llama70b / E04_transported_mediation__real_7d16a40405053f0337e5 / rep 4` (a real invalid input; the reply was accepted with a constant estimand on transported-mediation factors): its hooked system run was killed for lack of memory at 32 GB, 120 GB and 480 GB. It is `pending_kernel` in `results/attempts.csv` and counted as "nothing" (hence 25 / 465 in the table above; if the system had certified it the real-invalid cell would read 26 / 464 and the wrong deliveries of Llama 3.1 70B 66 instead of 65). Nothing else changes with it.
* **Llama 3.1 70B was collected in two groups** (tensor-parallel 4 for 738 slots, tensor-parallel 2 for 737); the vLLM tensor-parallel size is not recorded in the reply files and is derived from the job ids. Outcomes of the two groups are alike (parse failures 219/595 vs 241/595 of the slots in the tables; correct on valid inputs 62/88 vs 58/87).
* **Specification input, not English.** The task is M1's checking and normalising job on JSON; it says nothing about translation from English (arm D of the module-replacement experiment does).
* **Ground truth is M1's own decision.** "False accept" means "accepted what M1 rejects"; where M1 is itself too strict or too lenient, the label inherits it. The two accepted inputs of class `constructed_m1_accepted` are documented above.
* **One prompt, one pass.** Prompt v2 was frozen once; no prompt tuning per model, and no repetition beyond the 5 samples per input. The two worked examples are accepts only, which may bias models toward accepting.
* **Hosted routes are not seedable** and hosted models change; Luna's Codex client is pinned to 0.166.0 here (the module-replacement replies of Luna do not record their client version).
* Llama 3.1 8B: 795 of 1,190 replies are not parseable (mostly prose or malformed JSON); its rates use the 395 parseable ones. Llama 3.1 70B: 460 of 1,190 are not parseable (format non-compliance under the frozen parser, not truncation: every reply ended with finish reason `stop`); its rates use the 730 parseable ones.
