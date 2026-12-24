# Grader interfaces (grader v5)

## Inputs

**Responses** (read-only): `<root>/<config_id>/<task_id>.attempt<k>.json`, each a minimal record
`{task_id, config_id, attempt, public_id | original_id, status, finish_reason, raw_text}` where `raw_text` is the
visible answer (the model's final text, without reasoning). Case resolution: `public_id` -> `original_id` via
`benchmarks/llm_alone_lit40/cases.v1.yaml`. For a task with several attempt files only the highest attempt is
graded.

**Transcripts**: yaml files (format: `TRANSCRIPT.md`) in any directory tree, keyed by `raw_response_sha256` =
SHA-256 of the visible answer text.

## Delivery (documented choices)

| delivery | meaning | verdict |
|---|---|---|
| TRANSPORT_FAILURE | request failed, no answer text | TRANSPORT_OR_RESOURCE_FAILURE (AUTO_FINAL) |
| UNKNOWN_OUTCOME | sent, outcome unknown, no text | TRANSPORT_OR_RESOURCE_FAILURE (AUTO_FINAL) |
| EMPTY | completed but no visible text (e.g. whole budget spent on hidden reasoning) | TRANSPORT_OR_RESOURCE_FAILURE — no model answer was delivered |
| TRUNCATED | non-empty visible text cut by the output limit | **INCOMPLETE_ANSWER** (AUTO_FINAL): a delivered but incomplete answer; any formula in it is recorded but not graded |
| DELIVERED | complete visible text | graded by the policy |

## Output: grading records

`<records-dir>/<grader_version>/<task_id>.json` = `{"task_id", "revisions": [record, ...]}`.
Append-only: `grade` appends a revision only when the graded content changed;
earlier revisions are never rewritten. Record fields:

| field | values |
|---|---|
| grader_version | `v5` |
| task_id, config_id, attempt, public_id, original_id, category, response_path | identifiers (records are not blinded) |
| raw_response_sha256 | SHA-256 of the visible answer text |
| delivery | DELIVERED / EMPTY / TRUNCATED / TRANSPORT_FAILURE / UNKNOWN_OUTCOME |
| completeness | heuristic presence flags for the 5 requested elements {conclusion, expression, definitions, conditions, justification} and the screening `method`; `completeness_transcript` if a transcript supplies its own reading |
| conclusion_type, conclusion_source | EIF_CLAIM / OBSTRUCTION_CLAIM / NO_ANSWER / REGIME_SPLIT / UNCLEAR; SCREEN or TRANSCRIPT_<transcriber> |
| parse_status | NOT_ATTEMPTED / NOT_APPLICABLE / NOT_TRANSCRIBED / QUOTE_NOT_FOUND / TRANSCRIPT_EXPR_INVALID / REPARSE_MISMATCH / PARSE_FAILED / VERIFIED / HUMAN_TRANSCRIBED |
| verdict | one of the 8 verdicts, or null |
| proposed_verdict | the deterministic pass's proposal when it must defer (never counted) |
| adjudication_status | AUTO_FINAL / PENDING_REVIEW / ADJUDICATED |
| evidence | typed items: DELIVERY, TRANSCRIPT_CHECK, CONCLUSION_SCREEN, CONCLUSION_DISAGREEMENT, SYMBOLIC_EQUIVALENCE (with identity_log), CONTROL_MATCH, NUMERIC_REFUTATION_IN_MODEL (with the law and witness point), NUMERIC_DISAGREEMENT_OUT_OF_MODEL, NUMERIC_AGREEMENT, NUMERIC_NOT_EVALUABLE, CONDITIONS, RUBRIC, EXPERT_ADJUDICATION, ADVISORY_REVIEW |
| formal_verification | NOT_ATTEMPTED (separate field; never set by this grader) |
| graded_at | UTC timestamp of the revision |

## Commands

    python3 -m grading.grade grade --responses ROOT --transcripts DIR --records-dir OUT [--shard K/N]

run from `experiments/direct_answers/grader`; `experiments/direct_answers/regrade.py` wraps this for the shipped
answers.

## Further record fields and options

* `TRANSCRIPT_CHECK` evidence carries `definition_rules` (one item per verified symbol-map entry:
  fragment, canonical atom, rule, how) and `g5_rules` (the v5 rules used: A_PACKET_DEF, A_OBSERVED_VALUE,
  A_INDICATOR, B_ANSWER_DEF).
* `FINITE_LAW_CHECK` evidence: the finite-law oracle comparison required before a confirmation that rests
  on a v5 rule becomes AUTO_FINAL.
* `--shard K/N` grades only the tasks whose id hashes to K mod N.
