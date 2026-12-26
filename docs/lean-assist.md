# A model writes the Lean statement and proof (`lean-assist`)

`autoeif lean-assist` is for a problem on which the system has a candidate efficient influence function (EIF) that it
checked numerically and has **no Lean certificate for**, because it has no proof route. A language model writes the Lean
theorem *statement* ("this candidate is the EIF of this functional") and then its *proof*. You confirm the statement
before any proof is attempted. The Lean kernel checks the proof.

> **The result is an LLM-assisted result of AutoEIF.** AutoEIF runs the system pipeline, orchestrates the model, checks the
> proof with the Lean kernel and bundles the evidence. The statement is written by a model, not by AutoEIF's deterministic
> derivation, and AutoEIF cannot tell you that it is the right one: how faithful it is rests on your confirmation. Every
> report, record and bundle of this command says so in its first lines, the result is never reported as `FORMALLY_VERIFIED`, and
> the system's own verdict for the candidate is carried unchanged beside it. The command is slot 7 of
> [LLM assistance](llm-assistance.md) and level (c) of the [trust levels](trust-model.md#trust-levels-of-a-positive-result); it
> adds a result next to the system's, and it never replaces or upgrades the system's.

## What it does, stage by stage

| # | Stage | Who | Automatic or confirmed by you |
|---|---|---|---|
| 1 | The normal pipeline derives the candidate and checks it (the same run as `derive-report`) | the system | automatic. The command goes on only if the verdict is `NUMERICALLY_VERIFIED_ONLY` or `FORMAL_VERIFICATION_UNSUPPORTED` **with a candidate**, and the model is nonparametric; otherwise it says why and stops (exit 3) |
| 2 | A Lean file is written: the frozen prelude (byte-identical to the repository's `lean/proofs/PsiDeriv.lean` as the certificates inline it), the frozen library block ([below](#the-frozen-library-block)) and the model's part, with one `sorry` in the headline theorem | the model writes; the system checks the layout, the forbidden constructs, the headline's form and that Lean compiles it with exactly one `sorry` (up to 3 repairs) | automatic |
| 2b | A counterexample check ("is the statement false as written?": missing moment or integrability hypotheses, vacuous hypotheses), with a repair on a defect; a plain-language reading of the statement; a fidelity review by a second call that also answers whether the hypotheses are sufficient | the model (three kinds of call) | automatic; **model output, advisory, never evidence** |
| 3 | The statement, its hypotheses, the reading, the definitions of the frozen prelude and library block that the headline names (their first lines, so you need not open the prelude) and the SHA-256 are shown; the run stops (exit 20) | you | **you confirm** with `--confirm-statement SHA256` (or `--yes`, which confirms nothing and is recorded as such) |
| 4 | The proof loop: the model returns lemmas, planned lemma statements (`sorry` placeholders) and the main proof; the system splices them into the frozen file, compiles, keeps the lemmas that compiled and rest on no open lemma, and returns Lean's errors for the rest. The lemmas of the file are ordered by what they mention: a lemma comes after every lemma it uses and before every lemma that uses it, so a lemma that proves a planned placeholder can use helpers accepted later; lemmas that use each other in a cycle make the round refused (nothing is compiled; the model is told). Lemmas are shown to the model with their fully qualified names and the namespace and `open` commands they are compiled in | the model proposes; Lean and the system check | automatic |
| 5 | Acceptance: the file equals the confirmed statement outside the two regions; the runner's audit (restricted language, containment, kernel replay of every declaration, axioms only `propext`, `Classical.choice`, `Quot.sound`, no `sorryAx`); a fresh compile in a clean directory whose headline type equals the one printed for the confirmed statement | the system, no model | automatic |

### The statement form

The headline theorem `eif_certificate` says, for the candidate `phi` written as an explicit function of the law `P`:
`MemLp phi 2 P`, `∫ phi dP = 0`, and, for every bounded measurable mean-zero score `s`, the path `P_t = (1 + t·s) P` is a
probability measure absolutely continuous with respect to `P` for small `|t|`, and `t ↦ psiFun(P_t)` has the two-sided
derivative `∫ phi · s dP` at 0, where `psiFun` is the target as a function of the measure with every nuisance
recomputed under it. For a nonparametric model the tangent space is all of L²₀(P) and bounded scores are dense in it,
so this is the elementary form of "phi is the efficient influence function". For a restricted, factorized, score-span,
Cox, Gaussian or MDP model, or a declared full-data model, the form does not cover the tangent space: **the command
refuses** (exit 3, reason code `MODEL_NOT_SUPPORTED`).

It does not say anything about estimators, asymptotics or paths other than the bounded affine ones.

### What the system checks and what it cannot

The system checks, mechanically: the prelude is untouched; the markers, the headline name and the single `sorry`; no forbidden
construct (the runner's restricted-language scan, plus `instance`, `variable`, `namespace` ... in what a prover adds); the
imports; the form of the headline; that Lean compiles the statement; and, for the proof, everything in stage 5.

It cannot check that the statement is faithful: that `psiFun` is your target, that `phi` is the candidate, that no hypothesis is
too strong. A model can write a statement that is false as written (typically a missing moment hypothesis, such as a product term
`X·Y` that needs `X·Y ∈ L²`), a statement that is true and says less than it should, or one with a free nuisance that was never tied
to `P`. The counterexample check and the fidelity review catch some of these and miss others; they are model output. Read the Lean
text printed at the confirmation step.

## Running it

```bash
autoeif lean-assist --spec spec.json --provider-config provider.json --out-dir out
# ... prints the statement, its hypotheses, the model's reading and SHA-256; exit 20
autoeif lean-assist --spec spec.json --provider-config provider.json --out-dir out --confirm-statement <SHA256>
# ... the proof loop; exit 0 when a proof was accepted
```

| option | meaning |
|---|---|
| `--spec`, `--spec-json` | the input, as for `derive-report` |
| `--provider-config FILE` | the provider file ([LLM assistance](llm-assistance.md#providers)): the model, `max_calls`, `max_prompt_bytes`, `max_output_tokens`, `wall_s` and the ledger. The prompts are large: set `max_prompt_bytes` to at least 200000 and `max_calls` to at least `--max-rounds` × `--attempts` + 8 (a provider file allows at most 100, so `--max-rounds` × `--attempts` ≤ 92 to use every round) |
| `--out-dir DIR` | where everything is written; run the same command again with the same directory to continue (replies and compiles already made are reused; the statement is not asked for again) |
| `--confirm-statement SHA256` | confirm the statement with this hash (the one printed with it) and start the proof |
| `--yes` | unattended: attempt the proof without a confirmation. Nothing is confirmed; the report records "statement NOT confirmed by a person"; a proved run exits 12, not 0; a statement the counterexample check still flags is not proved |
| `--max-rounds N` | proof rounds (a model call and a Lean compile each), 1 to 100, default 20 |
| `--max-output-tokens N` | output tokens per call, 1 to 32768, or to 64000 when the provider file says `"allow_large_output": true` (default: the provider file's value) |
| `--statement-effort E`, `--proof-effort E` | reasoning effort (`low`, `medium`, `high`) of the statement-stage calls and of the proof rounds; for the `anthropic_messages_api` provider kind only. Default: the file's `reasoning_effort`, else `medium` for the statement stage and `low` for the proof rounds |
| `--proof-wall-s S` | wall-clock budget of the proof loop, at least 60, default 7200; no round starts once it is spent |
| `--timeout S` | seconds for one Lean compile or audit, at least 60, default 3600 |
| `--bundle` | also write `out/bundle` (below) |
| `--statement-only` | write, check and show the statement, then stop (exit 20); no proof stage and no proof prompt. Excludes `--confirm-statement` and `--yes` ([below](#statement-only-and-several-candidates)) |
| `--statement-candidates N` | produce up to N (1 to 4, default 1) independent statements that pass the system's checks and show them side by side; you confirm one by its hash |
| `--attempts N` | up to N (1 to 8, default 1) independent proof attempts of the confirmed statement, one after the other; the first one the system accepts ends the run ([below](#attempts-and-more-than-one-model)) |
| `--stall-rounds N`, `--deferral-rounds N`, `--false-rounds N` | the stall guards, 0 to 100 each (defaults 3, 8, 3; 0 switches a guard off) ([below](#stall-guards)) |
| `--max-cost-usd USD` | stop with `COST_LIMIT` once the run directory has spent this much; needs a price table in the provider file ([below](#cost)) |

Every compile runs inside the same containment boundary the certificates use, and compiling takes minutes and several GB:
run the command where the pinned Lean environment and enough memory are available. The model needs no file access and no compiler: it sees the frozen file,
the accepted lemmas, the signatures of reusable lemmas (generated by `#check` from a curated list, no proofs), the signatures and a usage note of the frozen library block, and
Lean's errors, truncated.

### A provider file for the Anthropic Messages API

Claude 5.5 models at their default reasoning effort can spend a whole 32768-token output budget on hidden reasoning and return an empty
reply. The provider kind `anthropic_messages_api` sends the effort (`output_config.effort`) and accepts a 64000-token output ceiling
(`allow_large_output`). The key file, ledger, budgets and redaction are those of the other API provider; its temperature, seed and
byte-limit rules differ (it sends a temperature only when the file sets one, refuses `seed`, and its byte limits follow
`max_output_tokens`, below; see [LLM assistance](llm-assistance.md#provider-file-for-anthropic_messages_api)):

```json
{
  "config": {
    "provider": "anthropic_messages_api",
    "requested_model": "claude-sonnet-5-5",
    "api_base_url": "https://api.anthropic.com/v1",
    "api_key_file": "/home/you/.config/autoeif/anthropic.key",
    "allow_large_output": true,
    "max_output_tokens": 64000,
    "max_prompt_bytes": 300000,
    "max_calls": 60,
    "wall_s": 1500
  },
  "paths": {"scratch_root": "autoeif-out/provider-scratch"},
  "ledger": "autoeif-out/provider-ledger.jsonl"
}
```

The limits of the provider file are checked when it is read; a value outside them is refused (exit 2) with the key and the maximum.
`wall_s` is the time limit of one model call (1 to 1800); the time budget of the proof stage is `--proof-wall-s`. The other maxima are
`max_calls` 100, `max_prompt_bytes` 1048576, `max_output_bytes` 1048576, `max_total_output_bytes` 10485760, `max_output_tokens` 32768
(64000 with `allow_large_output`) and `max_retries` 2.

**Byte limits of this provider kind.** `max_output_bytes` bounds the raw response body of one call, which carries the model's hidden
reasoning besides its visible text (a proof reply of 30000 or more tokens is several hundred kilobytes). A file that sets neither
`max_output_bytes` nor `max_total_output_bytes` gets limits that follow `max_output_tokens`: `max_output_bytes` = 12 bytes per output
token + 65536 (for 64000 tokens, 833536), and `max_total_output_bytes` = 12 times that, at most 10485760 (the total is checked
against the per-reply limit before each call). A key the file sets keeps its value. `max_output_bytes` bounds the raw body of one reply,
and the text of the reply that the system keeps (its `text` blocks only; the reasoning is never stored) is bounded by the same value;
`max_total_output_bytes` bounds the reply text kept over the ledger (a call is made only if the text kept so far plus `max_output_bytes`
fits).
When a reply is over the limit the call fails with `api_reply_byte_limit`, the reply is discarded, and the run stops after that first
failure with `PROVIDER_FAILURES` and a message that gives the limit, the size received and the keys to raise
(`max_output_bytes`, `max_total_output_bytes`, or a smaller `max_output_tokens` when the reply is above the maximum of the file).

`lean-assist` asks the statement, counterexample-check, reading and review calls at effort `medium` and every proof round at `low`;
`--statement-effort` and `--proof-effort` override that, and a `reasoning_effort` in the file is used where a flag is absent. With a
provider of another kind the flags are a usage error and nothing about the effort is sent. The options are documented with the provider
files in [LLM assistance](llm-assistance.md#provider-file-for-anthropic_messages_api).

### Stall guards

The proof loop stops before it uses all its rounds when it is not getting anywhere, and says why. Each guard is an option; `0` switches it
off. The stop is exit 10 with the reason code below in `report.json` (`llm_lean.reason_code`), a one-line `hint`, and the guard settings
(`llm_lean.guards`); running the same command again continues from the recorded rounds.
Raising `--max-rounds` or `--max-output-tokens` changes every request, so the proof starts again at round 1. Set both high enough before
the first run.

| reason code | what triggers it | what to do |
|---|---|---|
| `ROUNDS_EXHAUSTED` | `--max-rounds` rounds were used without an accepted proof | read `proof/accepted-lemmas.lean` and `proof/open-lemmas.lean`; raise `--max-rounds` or use `--attempts` |
| `WALL_BUDGET` | `--proof-wall-s` was spent (shared by all attempts) | raise `--proof-wall-s` |
| `PROVIDER_UNAVAILABLE` | the provider file's budget (`max_calls`, `wall_s`, a refusal) ended the run | raise the limit in the provider file |
| `PROVIDER_FAILURES` | 3 model requests in a row failed (other than a reply lost at the output limit), or a reply was discarded at the provider file's byte limit (`api_reply_byte_limit`: the message gives the limit, the size received and the keys to raise) | check the provider, the key and the network; for the byte limit, raise `max_output_bytes` and `max_total_output_bytes` as the message says |
| `VERIFIER_UNAVAILABLE` | Lean or the acceptance stage could not decide | check the Lean installation (`--timeout`) |
| `COST_LIMIT` | the run directory has spent `--max-cost-usd` | raise the ceiling, or use another provider file |
| `OUTPUT_LIMIT_LOOP` | the model's reply was lost at the output limit (cut off, or empty after its hidden reasoning used the output budget) in `--stall-rounds` consecutive rounds | raise `--max-output-tokens` (up to 64000 with `"allow_large_output": true`) or change `--proof-effort` |
| `DEFERRED_CORE_LEMMA` | a planned lemma (a placeholder with `sorry`) was not attempted in `--deferral-rounds` rounds in which other lemmas were accepted; the report names it (`proof.stalled_item`) | the lemma is the core of the proof and the model keeps working around it: read the rounds, raise `--deferral-rounds` to continue, or confirm a statement that does not need it |
| `STATEMENT_CLAIMED_FALSE` | the model reported the statement false in `--false-rounds` consecutive rounds and the counterexample check, run once more with those reports, found no defect, agreed but could not repair it, or could not be made (a provider or cost limit); `prover_report.result` says which | read the reports (`prover_report` in `report.json`) and the statement; if they are right, change the statement; to let the loop continue past the reports, run the same command with `--false-rounds 0` |
| `STATEMENT_CHANGED` (exit 20, not 10) | as above, and the counterexample check found a defect and wrote a changed statement | read the new statement and confirm it with the new hash |

A model reports a false statement only through a structured block: the proof prompt asks for a fourth fenced block ```verdict whose first
line is `STATEMENT_FALSE: <counterexample or reason>`, and only when the model believes the statement is false; no free text is read for it.
After `--false-rounds` consecutive rounds that carry it (the round that carries the last one is still compiled, and a proof in it is still checked), the statement goes back once to the counterexample check, with the model's
reports as input (a model call; advisory, like the first check). `prover_report.result` in the report is `STATEMENT_CHANGED`, `NO_DEFECT_FOUND`, `DEFECT_NOT_REPAIRED` (the check agrees the statement is false or vacuous and could not repair it) or `CHECK_NOT_OBTAINED` (a provider or cost limit). If the check finds a defect it repairs the statement, reviews the
repaired one, and the run stops with exit 20 and the new hash: **a confirmed statement is never changed without you**. The statement
you confirmed stays under `lean-assist/superseded/<first 12 hex digits of its hash>/` (with `-2`, `-3`, ... appended when that
directory exists) with its proof work; the check's own calls are under `lean-assist/recheck/<first 12 hex digits>/`. When you confirm the new statement, the lemmas accepted so far are
offered to it first: those that still compile are kept (no model call), the others are dropped, and the report lists both.

### Cost

The system ships no prices. A price table in the provider file, beside `config`, `paths` and `ledger`, turns token counts into USD:

```json
"prices_usd_per_million_tokens": {"prompt": 1.0, "completion": 5.0}
```

(the numbers are yours: look them up for your model). A provider that charges more for a long prompt takes an optional tier:

```json
"prices_usd_per_million_tokens": {"prompt": 3.0, "completion": 15.0,
                                  "long_prompt": {"threshold_tokens": 200000, "prompt": 6.0, "completion": 22.5}}
```

A call whose prompt has more than `threshold_tokens` tokens is priced entirely at the tier's prices; every other call at the base
prices. The estimate and the cost ledger price each call on its own. Only `lean-assist` reads this key; the other commands refuse a provider file that has it.
Tokens and calls are always reported (`llm_lean.usage`, per attempt, per call
in `records.jsonl`). The price table adds USD:

* before the statement stage the command prints an **estimate**: calls, prompt and completion tokens and, with the price table, USD,
  typical and worst case, for the statement stage and the proof stage; after the statement is written the proof stage is estimated again from the exact prompt of that
  statement. In a run that starts the proof (`--confirm-statement`) that estimate is printed right after the line that says the
  statement is confirmed, before the first proof call. The worst case has every call return the full `--max-output-tokens`, uses all rounds of all attempts and grows the prompt
  by 2000 tokens per round; the typical case is 8 rounds of one attempt with completions of at most 8000 tokens. The prompt sizes are
  measured, with 3 characters per token. It is a planning aid, not a prediction, and is recorded as `llm_lean.cost_estimate`;
* every model call is priced and appended to `lean-assist/cost-ledger.jsonl` with the running total of the run directory; the report
  has the total (`usage.run_total.cost_usd`). Replies reused from an earlier invocation are not billed again and are not counted twice;
* a call that was made but whose reply carried no usage block (a reply discarded at the byte limit whose end could not be read, a
  timeout after the request was sent) is booked with `usage_unknown: true` in `cost-ledger.jsonl` and in the call's record. Its tokens
  and cost count as zero in the totals, which then say **lower bound (N calls with unknown usage)**; the cost ceiling counts such a call
  at its worst case (its prompt, and every output token it could return, at the prices of the table). When the end of a discarded reply
  can be read, its `usage` block is used and the call is not unknown;
* at the end of every invocation that reaches the run (not for a usage error found before it, and not for exit 15) one line on
  stderr gives the status, the exit code and the calls, prompt and completion tokens and cost
  of the invocation (and of the run directory, when earlier invocations made calls), or `cost unknown: no price table`, followed by the
  lower-bound note when it applies;
* `--max-cost-usd USD` stops the run with `COST_LIMIT` (exit 10; exit 21 in the statement stage) before the first model call that would
  start once the total has reached the ceiling, so the ceiling can be exceeded by at most one call. Continuing a stopped run with a
  higher ceiling keeps the total.

Without a price table the report has tokens and calls only, and `--max-cost-usd` is refused (exit 2) with a message saying so.

### Attempts and more than one model

`--attempts N` runs up to N independent proof attempts of the same confirmed statement, one after the other, in `out/attempts/a1`,
`a2`, ... (each has its own `proof/`, `calls/`, `record.json` and, when accepted, `Proof.lean`). The attempts share the provider file's
ledger and budgets, `--proof-wall-s` and the cost ceiling. The first attempt that the system's acceptance stage accepts ends the run, and
the attempts after it are not started. An attempt that stops for its own reason (`ROUNDS_EXHAUSTED`, `OUTPUT_LIMIT_LOOP`,
`DEFERRED_CORE_LEMMA`) is followed by the next one; a stop that concerns the whole run (`PROVIDER_UNAVAILABLE`, `PROVIDER_FAILURES`, `COST_LIMIT`,
`VERIFIER_UNAVAILABLE`, `WALL_BUDGET`, `STATEMENT_CLAIMED_FALSE`) ends it. `report.json` lists every attempt (`llm_lean.proof_attempts`:
status, stop, rounds, calls, tokens, cost) and `llm_lean.proof` describes the deciding one (an attempt that stopped before its first round has the status `NOT_STARTED`; its directory holds only the prompt it sent); the reason code of an unproved run is that of the
last attempt. Each attempt's prompt says it is independent of the others, which it cannot see. Continue a run with the `--attempts` it was started with (the attempts have their own directories). When the statement is changed after a prover's report, the lemmas accepted in any attempt are offered to the new statement.

The same `--out-dir` can be used with more than one provider file, for example two files that differ in `requested_model`
only. A reply stored for one model is never reused for another, and proof work made by another model is kept under
`lean-assist/earlier-proof-runs/`.

```json
{"config": {"provider": "anthropic_messages_api", "requested_model": "claude-sonnet-5-5", "api_base_url": "https://api.anthropic.com/v1",
            "api_key_file": "/home/you/.config/autoeif/anthropic.key", "allow_large_output": true, "max_output_tokens": 64000,
            "max_prompt_bytes": 300000, "max_calls": 80, "wall_s": 1800},
 "paths": {"scratch_root": "autoeif-out/provider-scratch"}, "ledger": "autoeif-out/ledger.jsonl"}
```

`wall_s` is the time limit of ONE model call, and the provider file accepts at most 1800. The time budget of a proof stage is
`--proof-wall-s` (default 7200, shared by all attempts), which the commands below set explicitly.

```bash
# the statement, and nothing else
autoeif lean-assist --spec spec.json --provider-config provider.json --out-dir out --statement-only
# three attempts at the statement you confirmed
autoeif lean-assist --spec spec.json --provider-config provider.json --out-dir out --confirm-statement <SHA256> --attempts 3 --proof-wall-s 3600
# only if exit 10: more attempts, with this or another provider file, on the same statement
autoeif lean-assist --spec spec.json --provider-config other-provider.json --out-dir out --confirm-statement <SHA256> --attempts 2 --proof-wall-s 7200
```

Add a price table to each file to see what each step costs and to bound it with `--max-cost-usd`.

### Statement only and several candidates

`--statement-only` writes the statement, runs the system's checks and the counterexample check, the reading and the review, shows the
statement and stops with exit 20 and reason code `STATEMENT_ONLY`; no proof stage is started and no proof prompt is sent. It excludes
`--confirm-statement` and `--yes`. Run the command again without it, with `--confirm-statement`, to prove the statement it showed.

`--statement-candidates N` (1 to 4) asks for up to N statements, each an independent run of the statement stage (the prompt tells the model that
the user will compare several formulations) in `lean-assist/candidates/cK/`. The candidates that pass the system's checks are shown side by
side: hash, file, the hypotheses as written, the conclusion, and the advisory reviews (counterexample check, fidelity verdict, whether the
hypotheses are sufficient). A candidate that repeats another's text is marked as a duplicate. Nothing is confirmed: exit 20, and one command
per candidate. `--confirm-statement HASH` with the hash of one candidate makes it the statement of the run and starts the proof; the
others stay in `lean-assist/candidates/`. `--yes` cannot choose between candidates and is refused with them. If no candidate passes, the
exit is 21. The statement stage is paid N times: the estimate takes that into account.

### The run record

`report.json` (`llm_lean.run_record`), `lean-assist/statement.json` and the bundle's `manifest.json` record, for the run: the prompt version
(`lean_assist_v4`), the library block (name, version, SHA-256, or none), the provider kind, the requested model and the models the provider
reported, the reasoning effort of each stage, the flags of the invocation, the price table when one was given, and the Lean toolchain, mathlib
and StatLean revisions. A run directory is continued only with the prompts and the library it was created with: a `--out-dir` made with another
prompt version or another library hash is refused (exit 2, with both versions in the message); use a new `--out-dir`.

### The frozen library block

Besides the prelude, the statement file carries a second frozen block of proved lemmas: the **affine-path chain library**
(`lean/proofs/AffinePathChain.lean`, 77 proved lemmas and one definition, `expectileScore`, in the namespace `AffChain`; `lean/README.md` lists its layers). It
differentiates functionals of integrals along the affine path of the prelude: a ratio of integrals
(`hasDerivAt_cellMean_ite_affinePath`), sums, products and squares of such terms, finite sums over the cells of a discrete covariate
(one `HasDerivAt` per cell, combined with `HasDerivAt.fun_sum`, `.sub`, `.mul`, and `integral_eq_sum_fiber`), and the expectile
root at any level `0 < α < 1` (`hasDerivAt_expectile_sInf_affinePath`, stated with the library's `expectileScore α`; its obligations
include a root `τ₀` inside the search interval and `P(Y = τ₀) = 0`; a statement that writes its own score proves first that it equals
`expectileScore α`).

It is configured in `src/autoeif/lean_assist/data/library_block.json`:

| field | value |
|---|---|
| `name`, `version` | `AffinePathChain`, `1` |
| `lean_proofs_file`, `transform` | `AffinePathChain.lean`, `affine_path_chain_library` (the lines between its `BEGIN AFFINE PATH CHAIN LIBRARY` and `END AFFINE PATH CHAIN LIBRARY` marker lines) |
| `block_sha256` | `e592e88383580a58b1b513830eb983099a18f1bf34034640ef796c147a2a384c`, the SHA-256 of the pasted text (header comment, block, closing marker `-- END LIBRARY BLOCK`) |
| `signatures_file`, `usage_file` | `AffinePathChain.signatures.txt` (from `lean/proofs`) and `library_usage.txt` (the usage note of the prompts, from the package data) |

The block is pasted after the prelude in `Statement.lean`, pinned by its SHA-256 (a file that no longer makes that text is refused: exit
13), recorded in the report and the manifest, and shipped as `bundle/Library.lean`. `verify_bundle.sh` checks that `Statement.lean`
contains it and that it equals `Library.lean`. The acceptance stage compares everything outside the two regions with the confirmed
statement, so the block is covered byte for byte. The model neither writes nor changes it, and Lean refuses a second declaration of any of its names.

The prompts list the 78 signatures and the usage note, and show the block itself as one comment line (name, version, length, SHA-256), not
as text; a signature that the general list of Mathlib and prelude signatures also holds is shown once. The statement prompt is about 60 KB and the proof prompt of
round 1 about 100 KB (both lists, the prelude and the statement), below the `max_prompt_bytes` of 200000 that this command needs; later rounds add the accepted lemmas.

Compiling the library takes about 70 s on top of the import of Mathlib and StatLean, in every compile (statement check, each proof round,
the runner audit and the fresh compile of the acceptance stage). `--timeout` (default 3600 s per compile or audit) and `--proof-wall-s`
(default 7200 s for the rounds) cover it; for a run with many rounds raise `--proof-wall-s`.

### Exit codes

A table of its own; no other command uses it, and none of the tables of the other commands changes.

| exit | `llm_lean.status` | meaning |
|---|---|---|
| `0` | `PROVED` | a proof was accepted for the statement you confirmed with `--confirm-statement` |
| `2` | | usage error or unreadable input; also a `--confirm-statement` with no saved statement, or an out-dir that holds a statement for another input |
| `3` | `NOT_RUN` | already certified by the system (`ALREADY_CERTIFIED`), refuted (`CANDIDATE_REFUTED`), no candidate (`NO_CANDIDATE`), a model outside the statement form (`MODEL_NOT_SUPPORTED`), another verdict (`VERDICT_NOT_ELIGIBLE`). No model was asked |
| `10` | `NOT_PROVED` | no proof was accepted: `ROUNDS_EXHAUSTED`, `WALL_BUDGET`, `PROVIDER_UNAVAILABLE` (a provider limit), `PROVIDER_FAILURES`, `VERIFIER_UNAVAILABLE`, `COST_LIMIT`, or a stall guard: `OUTPUT_LIMIT_LOOP`, `DEFERRED_CORE_LEMMA`, `STATEMENT_CLAIMED_FALSE` ([table](#stall-guards)) |
| `12` | `PROVED` | accepted, but the statement was confirmed only by `--yes` |
| `13` | | a resource the package ships (the frozen library block) is missing or is not its pinned text |
| `15` | | Lean (the pinned toolchain and StatLean) was not found |
| `20` | `STATEMENT_NOT_CONFIRMED` | the statement is written and shown; no proof was attempted (also: the hash given did not match; `--statement-only`; several candidates wait for your choice; a statement changed after a prover reported it false waits for your confirmation, reason code `STATEMENT_CHANGED`) |
| `21` | `STATEMENT_FAILED` | no statement reached the confirmation step; the reason code says why: `STATEMENT_FAILED` (no statement passed the checks in 4 attempts), `PROVIDER_UNAVAILABLE` (the provider could not be asked, or a provider limit), `PROVIDER_FAILURES`, `COST_LIMIT` (the cost ceiling ended the statement stage), `LEAN_UNAVAILABLE`, `SANITY_DEFECT_UNRESOLVED` (`--yes` met a statement the counterexample check flags). With `--statement-candidates N` > 1, a stop after at least one candidate passed gives exit 20 with the candidates that passed |

### The first paragraph of a report

Every report begins with the paragraph below that fits its status; `report.json` carries it as `notice`. Each starts with
"This is an LLM-assisted result of AutoEIF." and none says that the result is a deterministic certificate.

| Status | What the paragraph says after the first sentence |
|---|---|
| `PROVED`, confirmed by you | A language model wrote the Lean theorem and its proof; AutoEIF ran the system pipeline, checked the proof with the Lean kernel and bundled the evidence. The statement was not produced by AutoEIF's deterministic derivation: it is the statement you confirmed (SHA-256 of `Statement.lean`), so how faithful it is rests on your confirmation. |
| `PROVED`, with `--yes` (exit 12) | The same, except that the statement is the one `--yes` let through without a person's confirmation, so nobody has judged how faithful it is. |
| `NOT_PROVED` | A model wrote the statement (SHA-256) and AutoEIF ran the system pipeline and the proof loop; its fidelity rests on your confirmation. No proof of it has been accepted by the Lean kernel. |
| `NOT_PROVED`, with `--yes` | The same, except that `--yes` let the statement through without a person's confirmation. |
| `STATEMENT_NOT_CONFIRMED` | A model wrote the statement (SHA-256), which has NOT been confirmed by you, so no proof has been attempted. |
| `STATEMENT_FAILED` | No statement reached the confirmation step, and no proof was attempted. By `reason_code`: none passed the system's checks (`STATEMENT_FAILED`: no statement was produced); the statement stage was stopped (`COST_LIMIT`, `PROVIDER_UNAVAILABLE`, `PROVIDER_FAILURES`, `LEAN_UNAVAILABLE`: the paragraph says whether a statement had passed the system's checks before the stop); or `--yes` met a statement (SHA-256) that the counterexample check flags as false or vacuous as written (`SANITY_DEFECT_UNRESOLVED`). |
| `NOT_RUN` | No model was asked and no statement was written. |

## What is written

```text
out/report.md, out/report.json          the report (the first lines state who wrote what)
out/system/report.md, report.json       the system's own report for the candidate (as derive-report writes it)
out/lean-assist/Statement.lean          the confirmed statement (its SHA-256 is the confirmation)
out/lean-assist/statement.json          the record: hypotheses, sanity check, review verdict, attempts, usage
out/lean-assist/reading.txt, fidelity.txt   the model's reading and the second review (model output)
out/lean-assist/proof/round-NN/         per round: the lemmas and proof returned, the compiled file, Lean's output
out/lean-assist/cost-ledger.jsonl       one row per model call: tokens, cost and running total (with a price table)
out/attempts/aK/                        with --attempts N > 1: the proof/, calls/ and record.json of each attempt
out/lean-assist/candidates/cK/          with --statement-candidates N > 1: each candidate (candidates.json lists them)
out/lean-assist/superseded/HASH12/      a confirmed statement that a prover reported false and that was changed, with its proof work
                                        (HASH12: the first 12 hex digits of its SHA-256, with -2, -3, ... on a repeat)
out/lean-assist/recheck/HASH12/         the counterexample check run with the prover's reports
out/lean-assist/earlier-proof-runs/NN/  proof work of another model, set aside when the provider file's model changed
out/lean-assist/Proof.lean              the accepted file (when a proof was accepted)
out/lean-assist/calls/                  every prompt and reply (the reply texts are in these files)
```

`report.json` has `system` (the system's own verdict, exit code `derive-report` gives the input, and candidate; unchanged) and,
separately, `llm_lean` with `status`, `reason_code`, the statement block (SHA-256, binders, hypotheses by name, conclusion, the
counterexample check, the review verdict), the `confirmation` record (`mode` `person` or `unattended`, `confirmed_by_person`),
the proof rounds (outcomes, accepted lemmas, repeated lemmas dropped), the acceptance stages, the token and call counts and
the exit code. Three keys at the top describe the kind of result: `result_kind` is `"llm_assisted"`, `statement_authorship` is
`"language_model"` and `statement_confirmed_by` is `"person"` (`--confirm-statement`), `"yes_flag"` (`--yes`) or `null` (not
confirmed). The words `FORMALLY_VERIFIED`, `proof_scope` and `certification_basis` do not appear in `llm_lean`; the `system` block
carries the system's own verdict unchanged (`FORMALLY_VERIFIED` only in a run refused as `ALREADY_CERTIFIED`).

### Bundle

With `--bundle`, `out/bundle` holds `Statement.lean`, `Library.lean` (the frozen library block), `Proof.lean` (when proved), `verification.out`, `headline-type.txt`,
`reading.txt`, `fidelity.txt`, `ledger.jsonl` (the provider ledger without configuration details), `records.jsonl` (one row per
model call: hashes, counts, no texts), `report.md`, `report.json`, `spec.json`, `candidate.json`, `AuditDriver.lean`,
`manifest.json` (`bundle_kind` is `llm_lean_assist`), `REPRODUCE.md`, `SHA256SUMS` and `verify_bundle.sh`. Re-check it with only
`lean` and StatLean:

```bash
cd out/bundle && bash verify_bundle.sh .
```

The script checks the hashes; that `Proof.lean` equals `Statement.lean` outside the lemma block and the proof region; a lint of
the added text; the compile; the kernel's axioms of the headline; and that the headline's elaborated type equals the recorded one.
It prints that this is an LLM-assisted result (the Lean kernel re-accepted the proof of the statement in `Statement.lean`, which a
model wrote and a person confirmed, or, for a `--yes` run, that no person confirmed) and that it cannot judge the statement. Exit codes are those of
[proof bundles](proof-bundles.md#re-checking).

## A worked example

The files of this example are in `examples/lean_assist/difference_of_conditional_means/`. The target is the difference of two
conditional means over a binary coordinate, `Ψ(P) = E_P[Y | G = 1] − E_P[Y | G = 0]`, in a nonparametric model, given as a typed
expression target (`spec.json`). The system derives a candidate, passes it through the numerical checks and has no proof route for
the expression: its verdict is `NUMERICALLY_VERIFIED_ONLY`.

The model's statement, its reading and the proof below are **recorded model outputs** (statement and proof by `claude-sonnet-5-5`;
the second review is the recorded fidelity review). The run needed one statement call and three proof rounds.

**First run.** `autoeif lean-assist --spec spec.json --provider-config provider.json --out-dir out` ends with the statement and
exit 20. The system reads the variables and hypotheses out of the theorem (a classification by name; the whole binder list is shown):

```text
Variables and hypotheses as written in Lean (read from the theorem by the system; those marked * are hypotheses by name):
   1.   {Ω : Type*}
   2.   [MeasurableSpace Ω]
   3.   (P : Measure Ω)
   4.   [IsProbabilityMeasure P]
   5.   (Y G : Ω → ℝ)
   6. * (hY : Measurable Y)
   7. * (hG : Measurable G)
   8. * (hYL2 : MemLp Y 2 P)
   9. * (hGbin : ∀ ω, G ω = 0 ∨ G ω = 1)
  10. * (hpos1 : 0 < P.real {ω | G ω = 1})
  11. * (hpos2 : P.real {ω | G ω = 1} < 1)
```

and prints the model's own definitions, which are what you confirm: `condMean01` (the ratio `∫ Y·1{G = k} dQ / Q(G = k)`),
`psiFun` (the difference of the two, recomputed under any measure `Q`) and `phiCand` (the candidate written with `P`'s cell probabilities
and conditional means). The recorded fidelity review answered `VERDICT: faithful` with the remark that the derivative needs `Y`
integrable along the paths, which `hYL2` provides; it is a model's opinion, not a check. The command ends with:

```text
The statement is NOT confirmed. No proof was attempted. To confirm exactly this statement and continue, run the same command with --confirm-statement:
  autoeif lean-assist --spec spec.json --provider-config provider.json --out-dir out --confirm-statement <SHA256>
```

`<SHA256>` stands for the 64-hex-digit hash printed in that line: the SHA-256 of `out/lean-assist/Statement.lean`, which holds the frozen
prelude, the library block, a header comment with the candidate's SHA-256 and the prompt version, and the model's part
(`statement-part.lean` of the example). It depends on every byte of that file, so it is read from the run, not from this page.

**Second run.** With `--confirm-statement` and the printed hash, the statement is not asked for again. The recorded proof arrives in
three rounds. The lemma block of the accepted file has 15 declarations, 13 lemmas and 2 definitions (the indicator forms of the two cell means, their integrability and
`L²` membership, a bounded-multiplier lemma, a linearity lemma, the algebraic form of `phiCand`, and the derivative of a conditional
mean along the affine path built from `AutoEIF.PsiDeriv.psiMean_hasDerivAt_affine` and `HasDerivAt.div`); the main proof assembles them.
Lean accepts it with the axioms `propext`, `Classical.choice`, `Quot.sound`. The report begins:

```text
# AutoEIF lean-assist report

This is an LLM-assisted result of AutoEIF. A language model wrote the Lean theorem and its proof; AutoEIF ran the system pipeline, checked the proof with the Lean kernel and bundled the evidence. The statement was not produced by AutoEIF's deterministic derivation: it is the statement you confirmed (SHA-256 <SHA256>), so how faithful it is rests on your confirmation.
```

and records `system.verdict: NUMERICALLY_VERIFIED_ONLY` (unchanged), `llm_lean.status: PROVED`, the confirmation
(`confirmed_by_person: true`), the three rounds and the acceptance stages. The exit code is 0.

## Where it fails

The model, not the system, is the weak part, and the failures are of a few kinds:

* **A statement that is false as written.** A moment hypothesis is missing (a product term in `phi` needs the product in `L²`; a squared
  residual needs a fourth moment). The counterexample check is there to catch this before any proof is tried; a prover that
  keeps finding the same obstruction in every round is a symptom of it. The proof prompt asks the model to say so in a structured block
  when it believes the statement is false; consecutive reports send the statement back to the counterexample check
  (`STATEMENT_CLAIMED_FALSE`, [stall guards](#stall-guards)). Treat a repeated report of an unprovable step as a reason to read the
  statement again.
* **A proof too long for one reply.** Functionals with several nuisances, conditional means given a continuous covariate, or a
  root of an estimating equation need many lemmas. The accumulation is there for this (lemmas that compiled are kept and
  are not asked for again), but a budget of rounds can still run out: exit 10.
* **Functionals outside the library.** The library covers ratios, products, squares and finite sums of integrals, discrete covariates and the
  expectile root along the affine path. A functional whose nuisances are conditional means given a continuous covariate, or another
  implicit root, needs lemmas the model has to write.
* **Implicit targets.** A root of an estimating equation needs an implicit-function argument that the statement has to set up; expect
  exit 10 or a statement that does not say what you mean.

None of this changes the system's own result: if the run ends with exit 10, 20 or 21, the verdict the system gave the candidate stands.
