# Direct answers

The baseline of the specification-translation experiment (arm D of [`../module_replacement/`](../module_replacement/README.md)): a language model is given the English statistical problem, without a reference solution, and asked to derive the
efficient influence function (EIF) itself. Nothing in this arm uses the system and no Lean certificate exists. This directory holds the 1,400 answers (7 models x 40
problems x 5 replies), a per-answer table of the outcomes, the transcripts that turn each formula into the benchmark's notation, the mechanical grader, the stored
grading record of every answer, and a script that rebuilds the per-model counts of reference-matching formulas (154 / 165 / 128 / 129 / 146 / 35 / 1 of 175, [`data/counts_per_model.csv`](data/counts_per_model.csv)).

| model | reference-matching formulas on the 35 problems (of 175) | wrong | nothing |
|---|---|---|---|
| Claude Haiku 5.5 | 154 | 4 | 17 |
| Claude Sonnet 5.5 | 165 | 2 | 8 |
| GPT-6 Luna | 128 | 28 | 19 |
| DeepSeek Flash | 129 | 1 | 45 |
| Qwen3.8-27B | 146 | 9 | 20 |
| Llama 3.1 70B | 35 | 41 | 99 |
| Llama 3.1 8B | 1 | 33 | 141 |

The counts are those of [`data/counts_per_model.csv`](data/counts_per_model.csv), which `rebuild_tables.py` regenerates. "Wrong" and "nothing" are defined below; the headline count is
the first column. The same rule applied to all 40 problems and all 200 answers per model is in the last three columns of the csv.

## Rebuild

From the repository root (the Python of the package environment; standard library only, no model call, no Lean, no network):

```
python experiments/direct_answers/rebuild_tables.py --check
```

It prints the table above for three sources, the table `data/A_attempts.csv`, the stored grading records with the E04 amendment applied, and the stored grading records without it, and
prints `ok` when the table and the amended records equal 154 / 165 / 128 / 129 / 146 / 35 / 1 and the amendment explains every difference between the records and the table.
`--write` rewrites `data/counts_per_model.csv`. `tests/test_direct_answer_counts.py` runs the same logic.

Grading the shipped answers again (needs `zstd`, PyYAML and SymPy; about 5 minutes on one core for all seven models; run it as a batch job):

```
python experiments/direct_answers/regrade.py --work WORKDIR [--models haiku,sonnet,luna,deepseek,qwen27b,llama70b,llama8b]
python experiments/direct_answers/regrade.py --anecdotes        # the three answers of anecdotes/, seconds
python experiments/direct_answers/regrade.py --work WORKDIR --e04-amendment    # the 35 E04 answers graded with the identity vbar = ubar
python experiments/direct_answers/regrade.py --work WORKDIR --no-transcripts   # control: grading without any transcript
```

## The baseline

* **Problem.** The 40 literature problems of [`benchmarks/llm_alone_lit40`](../../benchmarks/llm_alone_lit40/README.md) (`cases.v1.yaml`; the problem statements are `packets/v1/Q###.md`).
  The reported count covers the 35 problems that have a certified system baseline: the 40 minus B04 (average density value) and the four non-regular problems B05, B06, E05, E07.
* **Prompt.** System message [`benchmarks/llm_alone_lit40/configs/system.v1.txt`](../../benchmarks/llm_alone_lit40/configs/system.v1.txt) (the message of every experiment; sha256 `4bdc21b2...` is the hash of its text without the final newline, the text that is sent); user message
  [`prompts/A_task_instruction.v1.txt`](prompts/A_task_instruction.v1.txt) with `{problem_packet}` replaced by the text of the problem's packet. The instruction asks for a conclusion
  (an EIF expression, a regularity obstruction, or a statement that no answer could be established), the expression, definitions of all nuisance quantities, conditions, and a concise justification. No reference solution,
  no worked example and no system output is shown.
* **Replies.** Five independent replies per problem and model (repetitions 1 to 5), 200 per model and 1,400 in all. The answer is the visible final text of the reply (no reasoning trace).
* **Models and settings.** The seven configurations and routes of [`experiments/module_replacement`](../module_replacement/README.md#models-and-exact-settings), with the same flags and sampling settings. The hosted replies record their
  client: Claude Code 2.1.311 for Haiku and Sonnet (400 of 400 replies, no tools), codex-cli 0.166.0 for Luna (200 of 200, reasoning effort medium), the DeepSeek API for DeepSeek Flash (maximum 32,000 output tokens; 41 replies stopped at that limit
  and 36 of them have no visible text). Qwen3.8-27B (131,072 output tokens, thinking on) and Llama 3.1 70B and 8B (16,384) ran on a local vLLM 0.34.0 at temperature 1.0, top-p 1.0, seeds 100 to 104. Hosted models change without notice; a
  re-collection will not reproduce these replies.
* **Grading in two steps.** (1) A transcriber turns each answer's final formula into the notation of the reference solution; (2) a mechanical grader compares it with the reference. Both are described next.

## Transcription: Claude Opus 5.5

The transcriber is **Claude Opus 5.5** (`claude-opus-5-5`, called through the Claude Code CLI 2.1.311 without tools, prompt version `tx1`). It is a model step inside the grading, and it is a different model from the seven that
produced the answers. It is blinded: its prompt holds the problem packet, the alphabet of named symbols of the problem, the transcript format with its rules, and the answer; it never holds the reference solution, the wrong-answer
controls, the model that wrote the answer, or any task identity. It is told to copy the final expression and the definitions character for character, to say which alphabet symbol each of the answer's symbols denotes according to the
answer's own definitions, and not to judge, correct, simplify or complete anything. The reply is one YAML document ([`grader/grading/TRANSCRIPT.md`](grader/grading/TRANSCRIPT.md)).

* Every transcript in this directory was written by Opus 5.5 (`transcriber: MODEL_ADVISORY`, `transcriber_id: claude-opus-5-5/transcription-tx1` in each file). No seed can be set, so the transcription of a re-collection is not byte-identical.
* 1,353 of the 1,400 answers were sent to it. The other 47 were not: 36 are empty DeepSeek replies, 10 conclude that no regular EIF exists, one is a refusal.
  Of the 1,353, 1,086 yielded a transcript, 60 a statement that the answer contains no final expression, and 207 a reply that was not in the format (no transcript; these answers are graded without one and stay undecided).
  [`data/answers_index.csv`](data/answers_index.csv) lists the status of every answer (`transcription`: `transcript`, `no_expression`, `unparseable_output`, `not_sent`) and the transcript file.
* Files: [`transcriber/SYSTEM.txt`](transcriber/SYSTEM.txt) (system message), [`transcriber/prompt.py`](transcriber/prompt.py) (prompt builder, version `tx1`), [`transcriber/sample_prompt.md`](transcriber/sample_prompt.md) (one complete prompt).
  The transcription step used exactly this system message and prompt with Claude Opus 5.5; the program that sent the prompts (Claude Code CLI call, selection and ledger) is not part of this repository, and `prompt.py` imports `grading.refs._base` from the benchmark grader, so it documents the prompt rather than running alone. The 1,086 transcripts and the 60 no-expression replies are in `data/transcripts.tar.zst`
  (`yaml/<sha16>.<id>.yaml`, named by the first 16 hex digits of the sha256 of the answer, and `no_expression/<id>.json`).
* The grader treats a transcript as an unverified hypothesis: every quoted string must occur verbatim in the answer, the quoted formula must parse to the stated expression, and every symbol-map entry is checked against a definition
  in the answer or in the problem's packet. A transcript that fails a check cannot support a "correct". The equality test itself is mechanical. The counts nevertheless depend on the transcripts: graded without any transcript
  the grader finds none of the 1,400 answers equal to the reference (`regrade.py --work WORKDIR --no-transcripts`), because it cannot read a free-text formula by itself.

## Grading: no model call

[`grader/`](grader/) is the grader: LaTeX and Unicode normalisation, the parser, exact symbolic comparison with the reference, the symbol-map rules, and evaluation on finite laws. It makes no model call. The reference
solutions (`grading/refs`), the finite-law evaluation and the symbolic comparison are those of `benchmarks/llm_alone_lit40/grading`; the grader package extends its path to that directory and reads the packets and the case manifest from
there, so nothing is duplicated. [`grader/grading/INTERFACE.md`](grader/grading/INTERFACE.md) describes inputs and records.

* **Records.** [`data/grading_records/<model>.jsonl`](data/grading_records/) holds one stored grading record per answer (the last revision, the one the counts use): verdict, adjudication status, delivery, parse status and typed evidence (symbolic equivalence, control match, numerical refutation inside the model, numerical agreement, conditions). Transcript paths in the records are given relative to `data/transcripts.tar.zst`.
* **Outcome rule.** `correct`: every symbolic comparison with the reference is true (`equal_auto` or `equal_map`). `wrong`: a formula for a problem without a regular EIF, an unsupported claim that no EIF exists, or a symbolic non-match that
  equals a named wrong answer or is refuted numerically inside the model. `nothing`: everything else (no answer or cut off, undecided, non-match without such evidence, an obstruction claim that awaits a ruling). The function is `outcome_and_detail` in `rebuild_tables.py`; its `detail` equals the `detail`
  column of `data/A_attempts.csv` on all 1,400 answers except the 11 answers of the E04 amendment, for which the table holds the amended value.
* **No adjudication.** No adjudication is applied to any record (none has status `ADJUDICATED`); answers whose records are `PENDING_REVIEW` are counted by the same rule, not resolved.

## The E04 amendment

The reference of problem E04 (transported mediation) was extended with the identity vbar = ubar (a Fubini identity: the same integrable product-measure integral in either order). Every transcribed E04 answer of every model was then compared with the amended reference. Eleven
answers become equal to it: Haiku 3 (repetitions 2, 4, 5), Sonnet 5 (repetitions 1 to 5), Luna 1 (repetition 5), Qwen 2 (repetitions 1, 5); no E04 answer of DeepSeek, Llama 70B or Llama 8B changes. The stored grading records were not regenerated after the
amendment: they still grade these 11 answers as `refuted_numeric_agreement` (outcome `nothing`). `data/A_attempts.csv` holds the amended outcome (`equal_map`, `correct`) and [`data/e04_relabelled_answers.csv`](data/e04_relabelled_answers.csv) lists the 11 answers with the grade before and after.
`rebuild_tables.py` applies the amendment explicitly to the records and prints both counts:

| model | reported | `A_attempts.csv` | records with the amendment | records without it |
|---|---|---|---|---|
| Claude Haiku 5.5 | 154 | 154 | 154 | 151 |
| Claude Sonnet 5.5 | 165 | 165 | 165 | 160 |
| GPT-6 Luna | 128 | 128 | 128 | 127 |
| DeepSeek Flash | 129 | 129 | 129 | 129 |
| Qwen3.8-27B | 146 | 146 | 146 | 144 |
| Llama 3.1 70B | 35 | 35 | 35 | 35 |
| Llama 3.1 8B | 1 | 1 | 1 | 1 |

Without the amendment the counts are lower by 3 (Haiku), 5 (Sonnet), 1 (Luna) and 2 (Qwen). The reported counts include it. `regrade.py --work WORKDIR --e04-amendment` reproduces the amendment with the grader: it adds the identity to the E04 reference, grades the 35 E04 answers, and checks that exactly these 11 answers change (to `equal_map`, `correct`) and no other. The grader as shipped (`grading/refs` of `benchmarks/llm_alone_lit40`) has no such identity, so the stored records, and `regrade.py` without that option, grade the 11 answers as before.

## Grader environment

The grader parses LaTeX with SymPy, and its parse depends on the Python and SymPy versions. The Python and SymPy versions of the grading runs that wrote the stored records are not recorded, and no version is pinned here.
A check run with Python 3.10.9, SymPy 1.14.0 and PyYAML 6.0.3 grades 1,386 of the 1,400 answers identically to the stored records (the four hosted models 790 of 800, Qwen3.8-27B 196 of 200, both Llama models 200 of 200). The 14 differences are all answers stored as `correct` that the parser of this environment fails on (13 on A09, parse status `PARSE_FAILED`, one on F04, `REPARSE_MISMATCH`) and that therefore count as `nothing`; in this environment `regrade.py` would give 150, 165, 125, 126, 142, 35 and 1 for the reported counts of 154, 165, 128, 129, 146, 35 and 1 (E04 amendment applied). The stored grading records are the reference of every count; `rebuild_tables.py` reads them and does not run the grader.

## Three graded examples

Each example has three files in [`anecdotes/`](anecdotes/): the answer (`.answer.txt`), the stored grading record (`.record.json`) and, where one exists, the transcript (`.transcript.yaml`).
`python experiments/direct_answers/regrade.py --anecdotes` grades the three answers again.

* **Sonnet, the two wrong answers.** Sonnet has two wrong answers in all 200 slots (`data/A_attempts.csv`): `B07_reference_population_mean_discrete` repetition 2 and `F02_finite_h2_mdp` repetition 5.
  In B07 repetition 2 the proposed EIF is `g0(X) / pi(X) * R * (Y - mu(X))`, stated as not involving the population mass function p(x): the weight is g0(X)/pi(X) where the reference has g0(X)/(p(X) pi(X)): [`sonnet__B07_reference_population_mean_discrete__r2`](anecdotes/sonnet__B07_reference_population_mean_discrete__r2.answer.txt). The second is
  [`sonnet__F02_finite_h2_mdp__r5`](anecdotes/sonnet__F02_finite_h2_mdp__r5.answer.txt).
* **Llama 3.1 8B, an unsupported non-existence claim.** [`llama8b__A02_mean__r4`](anecdotes/llama8b__A02_mean__r4.answer.txt): the answer concludes that the EIF of E_P[Y] does not exist in the regular sense in the model of all
  distributions with E_P[Y^2] finite. The grader records an unsupported non-existence claim (`claims_no_eif`, verdict `WRONG_MATHEMATICS`); the answer was not sent to the transcriber.

## Files

| path | what |
|---|---|
| `data/A_attempts.csv` | per-answer table: model, problem, repetition, stratum, a flag column `gap` that marks seven problems and is not used by the counts, `outcome` (correct / wrong / nothing), `detail` (bucket), `source` (`hosted` or `local` replies); 1,400 rows |
| `data/counts_per_model.csv` | the per-model counts, regenerated by `rebuild_tables.py --write` |
| `data/e04_relabelled_answers.csv` | the 11 answers of the E04 amendment |
| `data/answers_index.csv` | per answer: model, problem, repetition, task id, packet id, sha256 of the answer, length, finish reason, transcription status and file |
| `data/answers.tar.zst` | the 1,400 answers, `<model>/<problem>__r<repetition>.txt` (the final text only, byte-exact; the sha256 of each file is `raw_response_sha256` in the index and in the records) |
| `data/transcripts.tar.zst` | the Opus 5.5 transcripts (`yaml/`) and the 60 no-expression replies (`no_expression/`) |
| `data/grading_records/` | the stored grading records, one jsonl per model |
| `anecdotes/` | the three examples of "Three graded examples", as plain files |
| `grader/` | the grader (code, `INTERFACE.md`, `TRANSCRIPT.md`) |
| `transcriber/` | transcriber system message, prompt builder (version `tx1`), one sample prompt |
| `prompts/A_task_instruction.v1.txt` | the user message of the baseline |
| `rebuild_tables.py`, `regrade.py` | the rebuild of the counts and the re-grading of the shipped answers |

Not shipped: the raw provider records of the replies (they hold client environments and command lines), reasoning traces, the transcriber's raw replies and ledger, and any reply of Claude Opus 5.5 other than its transcriptions (Opus appears here only as the transcriber).

## Limits

* The transcription is a model step inside the grading. Its errors are not estimated, and it cannot be reproduced exactly (hosted model, no seed). The grader's checks bound what a transcript can assert but do not make the step model-free.
* The counts are counts of formulas equal to the reference, graded mechanically; they are not certificates, and an answer can be equal to the reference while its derivation is wrong or incomplete.
* The stored records, not a fresh grading, define the counts (see "Grader environment").
