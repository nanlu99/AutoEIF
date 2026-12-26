# LLM assistance

*Language-model assistance runs only if the user turns it on. A model can propose
a typed request, a candidate formula or a proof body; a proposal never determines
acceptance, and a result that depends on one is kept only if Lean certifies it.
One separate command, `autoeif lean-assist`, lets a model write a Lean statement and its
proof for a problem without a system proof route; its result is an LLM-assisted result of
AutoEIF: the Lean kernel checks the proof of a statement that a model wrote and you confirmed,
and it is never reported as `FORMALLY_VERIFIED` (slot 7).*

This page records the design and the state of each part. Every
item is tagged with one of two statuses:

* **exists**: implemented; the file and function that implement it are named.
* **experimental**: implemented but not part of the stable interface.

AutoEIF is a **certifying system**, not an agent. A language model (or a user)
can take part in a run only as an optional **proposer**. This page explains
where a proposer may act, what it may produce, and the one rule that decides
whether its contribution is kept.

## The principle

AutoEIF is deterministic by default. Where the deterministic path cannot finish, you can opt into LLM
assistance; the result is labelled with what the model contributed, and no model decides acceptance.

AutoEIF has five modules. Each module receives a typed
item and passes a typed item to the next one. A proposer may act only as an
**alternative producer of one of those items**:

* It preserves the interface formats and the acceptance rules; it never decides
  acceptance.
* It never takes part in checking.
* Its output is an alternative item of the same type, from the same closed set
  as the system's own item. It is read by the same parser and checked by the
  same checks.

"No LLM in the trusted path" stays an invariant (see
[architecture](architecture.md), invariant 4). In this design:

* every item records its producer: the system or a proposal;
* every result that depends on a proposal is labelled as such;
* assisted and unassisted results are always counted separately.

The per-attempt rows and a top-level label on the execution record carry this
information (see [Labelling](#labelling)).

**The one separate command.** `autoeif lean-assist` (slot 7) lets a model write the Lean
theorem *statement* too, for a problem on which the system has a candidate and no Lean
certificate. Its result is an LLM-assisted result of AutoEIF (level (c) of the
[trust levels](trust-model.md#trust-levels-of-a-positive-result)). It adopts nothing and does not use the vocabulary of the certificate
path: the system's own verdict is carried unchanged beside the model-written result, the
user confirms the statement before any proof is attempted, the Lean kernel and the system
check the proof, and every report, record and bundle says in its first lines that the
result is an LLM-assisted result, that a model wrote the statement and the proof, and that
how faithful the statement is rests on the user's confirmation. The model never decides
acceptance there either.

| Trust level of a positive result | Statement | Proof | Reported as |
|---|---|---|---|
| (a) deterministic | AutoEIF | AutoEIF | `FORMALLY_VERIFIED` |
| (b) assisted candidate or proof (a model's candidate formula, slots 3-4, or proof body, slots 5-6) | AutoEIF (for slots 3-4, about the model's candidate formula) | AutoEIF, or a proof body written by a model (slots 5-6); the same runner checks it | `FORMALLY_VERIFIED` for the system's statement; `report.json` has `assisted: true` and `provenance` (for slot 4, in `simplified.shorter_form`) |
| (c) `lean-assist` (slot 7) | a model; confirmed by you | a model | an LLM-assisted result, never `FORMALLY_VERIFIED` |

No model decides acceptance in any level: the Lean kernel and the runner audit do; in level (c) the person confirms what is
being proved.

## The acceptance rule

**A result that depends on a proposal is kept only if it ends in a Lean
certificate.** Concretely, the result must be `FORMALLY_VERIFIED` under the
certification contract that applies without `--assist`: `execution._certified` requires that verdict
and a proof scope whose `certification_basis` is `COMPILED_DERIVATIVE` or
`ESTIMAND_TEMPLATE`.

Without a certificate, a proposal is never adopted. It is recorded as
"proposal, not certified", and the system's own result (or refusal) stands.
Numerical agreement alone never adopts a proposal.

There is one exception, and the report must state it: **Rewrite** (slot 2
below). There the certificate covers the rewritten problem. It does not cover
the claim that the rewritten problem is the user's problem. The user confirms
that claim.

The separate command of slot 7, `lean-assist`, is not an exception to this rule: it adopts
nothing. Its result is a kernel-checked proof of a statement a model wrote and the user
confirmed. The report states that the fidelity of the statement rests on the
user's confirmation, and the system's own result for the problem is unchanged.

**Consequence.** The certificate is the only gate, so a proposal can help only
where a Lean proof route exists for the problem, or for the rewritten problem.
A proposal changes nothing in two cases:

* the system has no proof route for the problem and the user does not opt in
  to Rewrite (Rewrite is offered for `NUMERICALLY_VERIFIED_ONLY` without a
  route and for `FORMAL_VERIFICATION_UNSUPPORTED`; without `--rewrite` nothing
  changes);
* the system cannot differentiate the problem and no rewrite is offered.

## The five modules

The modules M1-M5 map to the code as follows. "Closed set" means the set that a
module's output must belong to, whether the system or a proposer produced it.
The numbers are those of the release.

| Module | Plain name | Input → output | Closed set of the output | How it says "cannot handle" |
|---|---|---|---|---|
| **M1** Statistical specification | read the problem | JSON or DSL → problem **S** (target, observed data, model, assumptions), plus "is it supported? is it identified?" | `ProblemSpec` (`spec.py`): 30 estimand kinds (`SUPPORTED_ESTIMANDS`), 7 model kinds (`SUPPORTED_MODELS`), expression targets in the target-program grammar (`target.py`) | `SpecError` from `ProblemSpec.from_dict` / `validate` (CLI: `INVALID_INPUT`, exit 2). Adjudication (`adjudication.adjudicate`, at the start of `pipeline.run`): `NOT_IDENTIFIED` (exit 40) or `WITNESS_REPLAY_FAILED` (exit 44). A declared full-data model whose observed-data functional is not constructed gives `DERIVATION_FAILED` with a free-text `error` (`adjudication.candidate_route_limitation`). |
| **M2** Symbolic differentiation and refolding | differentiate | S → derivative **DΨ** (retained separately) and first candidate **φ₀** | Canonical IR (`ir.py`): 22 node types, one deterministic serialisation, SHA-256 | `DERIVATION_FAILED` with a free-text `error` (`pipeline._run_checked`): the derivation raised, or the candidate or the compiled derivative contains a construct outside the canonical IR. |
| **M3** Model-aware EIF construction | use the model | S, φ₀ → tangent space **T** and candidate **φ** (projection onto T; the identity for unrestricted models) | Tangent kinds `full`, `spanned`, `factorized`, `cox_proportional_hazards` (`tangent_space.py`); φ in canonical IR | The projection cannot be computed: the candidate stays withheld (`candidate_withheld` with `TANGENT_*` reason codes), or the verdict is `CANDIDATE_NOT_EFFICIENT_FOR_MODEL` (`pipeline._project_if_needed`, `_gate_reasons`). |
| **M4** Numerical and formal verification | check | S, φ, T (numerics); DΨ, φ, T (Lean) → evidence **E** | Numerical status `PASS` / `FAIL` / `ERROR` / `UNSUPPORTED`. Membership `IN_TANGENT` / `NOT_IN_TANGENT` / `ERROR` / `NOT_CHECKED` / `NOT_APPLICABLE`. Lean status `VERIFIED` / `PROOF_FAILED` / `UNAVAILABLE` / `REJECTED`. Proof routes: 24 in `formal.routes.ALL_ROUTES`, plus 4 conditional ones (`retained_chain_projection_geometry` and `dag_block_projection` for factorised models, `selected_composition_core`, and `expression_target_derivative_full_tangent`, requested by default in the CLI). | No route applies: free-text `formal_unsupported_reason` in the report (refusal `M4` / `NO_PROOF_ROUTE`); the verdict is `NUMERICALLY_VERIFIED_ONLY` when the numerical checks passed and `FORMAL_VERIFICATION_UNSUPPORTED` otherwise. A route applies but cannot render THIS candidate (a submitted candidate in a form the route has no Lean rendering for): the same outcome, with the specific code in `formal_unsupported_code` (and as the refusal's `reason_code`); see below. A check did not finish: `incomplete_check`, or `FORMAL_VERIFICATION_NOT_COMPLETED`. |
| **M5** Result reporting and export | decide and report | E → verdict, report, bundle (fail-closed gate) | 12 verdicts (`pipeline.Verdict`); `certification_basis` `COMPILED_DERIVATIVE` / `ESTIMAND_TEMPLATE` / `NONE`; exit codes (`cli._EXIT`, `_EXIT_GUARDED`, `_EXIT_ADJUDICATED`) | `REQUIRED_CHECKS_INCOMPLETE` (exit 24) with `candidate_withheld.reason_codes` (`pipeline._apply_output_gates`, `_withhold_candidate`). |

Two notes on M4:

* Numerical falsification reads only the problem and the candidate, never the
  derivation (`numeric.psi_evaluator` is written against the typed spec).
* The Lean theorem is fixed by the system from DΨ, φ and T. A proposer never
  writes or changes a theorem statement, with one exception that is not part of
  the certificate path: in the separate command of slot 7 (`lean-assist`) the model
  writes the statement, the user confirms it, and the result is an LLM-assisted result,
  never `FORMALLY_VERIFIED`.

The ways of saying "cannot handle" in the last column are not uniform: verdict
strings, reason codes, exception types and free text. The uniform refusal
record maps each of them to one small record (see [Records](#records)).

## The three kinds of proposal

A language model can propose exactly one of three items. Each is checked by the
same acceptance checks as the system's own item:

* **Typed request.** The problem itself: an English description translated into a
  typed request, or an equivalent request the system can handle. The user confirms
  it before anything runs (slots 1 and 2 below).
* **Candidate formula.** A proposed or shorter influence function. The target,
  model and derivative stay fixed while the formula is checked (slots 3 and 4).
* **Proof body.** The theorem is fixed by the system and only its proof changes:
  either core proof repair or the original-target proof tasks (slots 5 and 6).

A fourth item exists only in the separate command `lean-assist` (slot 7): a Lean
**statement together with its proof**. It is not a proposal in the sense above, because
nothing is adopted: the result is reported beside the system's and labelled as an
LLM-assisted result with a model-written statement.

## Proposal slots

The first six slots are the concrete ways in which these three items can be proposed. Slot 7 is the separate command described above.

| # | Slot | Item it produces | Asked when | Proposer receives | Extra obligation | Best result kept | Status |
|---|---|---|---|---|---|---|---|
| 1 | **Translate** | problem S | the user describes the problem in English | the text and the input grammar | the user confirms the displayed typed problem | the system's own result for the confirmed problem | **exists** |
| 2 | **Rewrite** | another problem S′ the system can handle | the system cannot differentiate S (`DERIVATION_FAILED`), or has no proof route: no numerical pass (`FORMAL_VERIFICATION_UNSUPPORTED`) or numerical pass only (`NUMERICALLY_VERIFIED_ONLY` with refusal `M4` / `NO_PROOF_ROUTE`; not for `--no-formal`, Lean unavailable, or a route that exists) | S, the refusal's module and reason code, and the input grammar | the user confirms S′; the report says equivalence is **not proved** | `FORMALLY_VERIFIED` **for S′** (exit 12) | **exists** |
| 3 | **Candidate** | candidate φ | DΨ is retained and the result is not certified | S, DΨ and the system's φ (closed JSON IR) | none: the same checks, and Lean, decide | `FORMALLY_VERIFIED` | **exists**; registered-functions format **exists** |
| 4 | **Simplify** | a shorter candidate φ′ | the result is certified and the user passes `--simplify` | S, DΨ and the system's φ | none: φ′ is another candidate, and Lean decides | `FORMALLY_VERIFIED` for φ′, reported second | **exists** (`--simplify`) |
| 5 | **Proof** | Lean proof body | a generated theorem failed to prove | the fixed theorem and its bindings | none: the kernel and the axiom audit decide | `FORMALLY_VERIFIED` | **exists** |
| 6 | **Target-derivative proof** | Lean proof of a theorem the SYSTEM wrote: "Ψ has the derivative the core certificate is about" | the user supplies a proof (`proof-task emit`, then `--target-derivative-proof`), or turns on the automated loop (`--assist --target-derivative-proof-assist`); for four typed kinds only | the frozen statement file and a brief; in the loop also the exact signatures of the reusable lemmas and, after a failed round, a bounded summary of the Lean errors | none: byte identity outside the proof region, then the same runner audit as an ordinary certificate | the end-to-end scope value of the kind (`proof_body: proposal`) | **exists** for four typed kinds; the loop is **experimental** |
| 7 | **Statement and proof for problems without a route** | a Lean statement that the system's candidate is the EIF of a nonparametric problem, and its proof (model-written; reported as an **LLM-assisted result**, never `FORMALLY_VERIFIED`) | the system has a candidate that the numerical layers did not refute and no Lean certificate (`NUMERICALLY_VERIFIED_ONLY`, or `FORMAL_VERIFICATION_UNSUPPORTED` with a candidate), the model is nonparametric, and the user runs `autoeif lean-assist` | S, the system's candidate, the frozen prelude, one format example, library signatures; in the proof loop the accepted lemmas and Lean's errors | the user confirms the statement by its SHA-256 (`--yes` confirms nothing and is recorded as such); the system re-checks the file, the headline and the axioms | a kernel-checked proof of the confirmed statement, reported beside the system's unchanged verdict | **exists** |

**Not accepted as a proposal: the derivative DΨ.** Ψ → DΨ is the compiler's
symbolic step ([trust model](trust-model.md)); where the end-to-end
target-derivative certificate is obtained, Lean proves it. A proposal never
produces or replaces it; an LLM may
only supply the PROOF of the system-stated end-to-end theorem (row 6).

How assistance is turned on: `autoeif execute` / `execute-request`
(`--mode deterministic-first --provider-config FILE`, plus `--simplify` for a
shorter form of a certified result), `derive-report --assist` (see
[Assisted derive-report](#assisted-derive-report); `--simplify` works there
too), `autoeif translate`, `interpret` and `derive-report --ask` for
translation, `autoeif execute --rewrite` for Rewrite, and `autoeif lean-assist` for
slot 7.

### 1. Translate (exists)

* `autoeif translate` and `derive-report --ask` (`nl.translation_prompt`,
  `nl.parse_response`, `nl.spec_from_translation`).
* `autoeif interpret` (`execution.translate_and_execute`).

The reply is parsed by the same parser as a hand-written spec. It is shown to
the user and is not run as an answer until the user confirms it: with `--yes` (the
semantic-audit gate of `translate`; `interpret` has no audit options, so its audit is
never a match and `--yes` there also needs `--accept-semantic-risk`), or, for `interpret`
only, with `--confirmed-spec`, which compares the translated record with the user's
confirmed spec exactly and reports `TRANSLATION_MISMATCH` otherwise. When the parser refuses
a reply, one bounded repair round (`--max-repairs`, default 1, at most 3) asks again with the
refused reply and the parser's message. For `interpret` each request is a ledger attempt and
counts toward `max_calls`; `translate` and `derive-report --ask` have no ledger, and each
repair is one more call to `--provider`. `--api-key-file PATH` reads the key from a file in
`translate` and `derive-report --ask`, and in `interpret` for an `openai_compatible_api` or
`anthropic_messages_api` provider file. Details: [Asking in English](natural-language-input.md).

### 2. Rewrite (exists)

`autoeif execute --spec S.json --rewrite --mode deterministic-first
--provider-config FILE --out-dir out`, then
`autoeif execute --spec S.json --rewrite --confirmed-spec
out/rewrite-proposals/<sha256>.json --out-dir out`
(`rewrite.rewrite_and_execute`, prompt `runtime_rewrite_v1`).

**Scope.** The unchanged system first runs on the user's problem S
(deterministic-only). A proposer is asked only when that result is
`DERIVATION_FAILED` (including the full-data limitation,
`FULL_DATA_FUNCTIONAL_NOT_CONSTRUCTED`) or `FORMAL_VERIFICATION_UNSUPPORTED`
(no proof route, and the numerical checks did not pass), or
`NUMERICALLY_VERIFIED_ONLY` **because no Lean proof route exists** (refusal
`M4` / `NO_PROOF_ROUTE`, no route attached, Lean never invoked; for example a
Huber location estimating equation). The other causes of
`NUMERICALLY_VERIFIED_ONLY` are not offered: a run with `--no-formal`
(`FORMAL_CHECKING_DISABLED`), a host without Lean (`LEAN_UNAVAILABLE`), and a
route that exists but whose Lean run failed (that is `FORMAL_PROOF_FAILED` or
`FORMAL_VERIFICATION_NOT_COMPLETED`). The refusal record already separates
these causes, and the trigger also requires that no route is attached and Lean
was not run. In that missing-route case the original
`NUMERICALLY_VERIFIED_ONLY` result (exit 10) is reported first and unchanged,
whatever the rewrite does. It is never asked
for `NOT_IDENTIFIED`,
`WITNESS_REPLAY_FAILED`, `REQUIRED_CHECKS_INCOMPLETE`, any other uncertified
verdict, an invalid input, a certified result, or a run whose formal layer was
disabled or unavailable. It is asked once, and it receives S (its exact
record), the hash of S, the refusal's module and reason code, and the input
grammar; never a candidate and never the refusal's free text. It returns
`{"problem_sha256", "rewritten_spec"}`.

Rewrite is handled exactly like Translate:

* S′ is read by the same parser (`ProblemSpec.from_dict`, `validate`), under
  every normal input bound. A reply bound to another problem, a malformed or
  over-bound S′, or an S′ equal to S is rejected (`REWRITE_REJECTED`) and
  recorded; the original result stands.
* **Confirmation.** Without `--confirmed-spec`, the run stops with S and S′
  shown side by side (`REWRITE_UNCONFIRMED`, exit 11). The system is not run
  on S′. The run records the proposal in the output directory: the file
  `rewrite-proposals/<sha256 of S′>.json` (the typed request S′ was parsed from,
  so it parses back to the same S′ and the same hash; its path is
  `rewritten_spec_file` in the record and is printed in the report) and one
  row of `rewrite-proposals.jsonl` (hashes of S, S′, the prompt and the reply;
  never the reply text).
* The confirmed run (`--confirmed-spec FILE`, the same `--out-dir`) does
  **not** ask the proposer again, so it needs no provider configuration. It
  runs S′ only if the confirmed file's record (`spec_record`, so `_comment`
  is ignored) hashes to a proposal recorded there for the same S and the
  same prompt version. Pass the recorded file back unchanged. Anything else
  is `REWRITE_MISMATCH` (exit 11) and nothing is run on it. (A model is
  usually not deterministic: re-asking it can give a different S′, which is
  why the confirmation is tied to the recorded proposal.)
* After confirmation, the system runs unchanged on S′ (provenance
  `problem: "rewrite"`, `assisted: true`). Any certificate is a certificate
  for S′.
* **Only a Lean certificate adopts a rewrite** (`execution._certified`). A
  certified S′ is `REWRITE_CONFIRMED_CERTIFIED` and exits **12, never 0**.
  Exit 12 means that one link is not discharged; here the undischarged link
  is S ≡ S′.
* An uncertified S′ (numerically verified only, unsupported, failed,
  withheld) is not adopted. It is recorded as "proposal, not certified"
  (`REWRITE_NOT_CERTIFIED`), it is not presented as an answer, and the
  original result for S stands with its own exit code.

This is stricter than Translate. A confirmed translation reports whatever the
system decides for the confirmed problem, including an uncertified verdict,
because the translated problem is the user's own question. A rewrite is a
fallback after the system refused the user's own problem, so it counts only
with a certificate.

**Report.** The JSON record and `<out-dir>/rewrite-report.md` start with this
line for a certified rewrite:

> Certified for the rewritten problem shown below; that it is equivalent to
> your original problem is NOT proved — you confirmed it.

Every other record that shows S′ starts with: "The rewritten problem shown
below was proposed by a model; that it is equivalent to your original problem
is NOT proved. Confirm it yourself." S and S′ follow side by side, with their
SHA-256 hashes and a diff. One `rewrite` row per proposal, and one
`rewrite_confirmed` row when a recorded S′ is run, are appended to
`<out-dir>/assist-records.jsonl`. The `REWRITE_*` statuses belong to this
record only; they are not pipeline verdicts.

**This is the one place where a Lean certificate does not cover a proposal's
contribution.** The equivalence of S and S′ is a claim that only the user
confirms.

Example (`tests/fixtures/rewrite/`): E[Y] for an outcome missing at random
given Z, declared as a full-data model, is refused
(`FULL_DATA_FUNCTIONAL_NOT_CONSTRUCTED`); its observed-data form `mar_mean`
is certified in Lean once the user confirms it.

### 3. Candidate (exists where DΨ is retained)

`autoeif execute --mode deterministic-first` (`execution.execute`, prompt
`runtime_proposal_v1`) works as follows:

1. The deterministic pipeline runs first.
2. Only if its result is not certified does `execution.candidate_task` freeze
   the source and the retained derivative. The task hash covers both.
3. The proposer returns `{"task_sha256", "candidate_ir"}`.
4. `execution._decode_candidate_proposal` decodes the reply with the closed
   parser `ir.raw_from_json_recomputing`.
5. `pipeline.run(..., candidate_override=node)` runs every ordinary check,
   Lean included. A candidate that the selected proof route cannot state or
   render (it is raised as `formal.lean_codegen.RouteRefusal` while the
   artifact is built, before Lean runs) is not an error: the run returns the
   ordinary no-proof-route outcome. The numerical layers and the output gate
   decide the verdict as for any candidate without a route (never
   `FORMALLY_VERIFIED`), `formal_unsupported_reason` says so without quoting
   the candidate, and `formal_unsupported_code` carries the reason:

   | code | the candidate |
   |---|---|
   | `LEAN_RENDER_UNSUPPORTED_MARGINAL_DENSITY_AT_POINT` | contains a marginal density at a point, which no route renders |
   | `LEAN_RENDER_UNSUPPORTED_EVENTCONDEXP` (`LEAN_RENDER_UNSUPPORTED_<NODE>` for another node type) | contains a node the route has no Lean rendering for, here a conditional expectation given an event, instead of the route's nuisance |
   | `IPSI_DENOMINATOR_NOT_D_POWER` | divides by something that is not a constant multiple of D or D² (D = δπ + 1 − π); the incremental-propensity route assumes no positivity of π; it proves candidates dividing by powers of D or by π and 1 − π (almost surely), and refuses any other denominator |
   | `IPSI_LONGITUDINAL_DENOMINATOR_NOT_D_PRODUCT` | has, on a treatment-history cell, a denominator that is not a constant multiple of a product of powers of D₁ and D₂ |
   A correct candidate written in an arrangement other than the system's own is
   proved equal to the route's canonical candidate in Lean (a cell case split, or an
   almost-sure conditional-expectation identity) and certified; the certificate is
   still about the submitted term. See "A candidate proposal in another arrangement"
   in `docs/formal-verification.md` for what is proved this way and what is still
   refused.
6. A checked proposal replaces the baseline only if it is certified
   (`execution._certified`, in `execute.record`).

The budget is `max_proposals` 0..4, default 2, shared with proof proposals. A
user-supplied candidate (`--candidate-proposal`) takes the same path.

Limits of this slot:

* **No retained derivative, no candidate slot.** If differentiation fails
  (`DERIVATION_FAILED`) or no derivative was retained, no candidate task is
  offered (`NOT_ELIGIBLE` / `NO_RETAINED_DERIVATIVE`). A user-supplied
  candidate cannot be checked either, because `candidate_override` is applied
  after derivation in `pipeline._run_checked`. This is a limitation, and the
  design keeps it: without DΨ the system cannot write the theorem, so such a
  proposal could never be certified and never kept. The route for such
  problems is Rewrite.
* **Withheld baseline, no candidate slot.** If the baseline candidate was
  withheld by the output gate, no task is offered (`CANDIDATE_WITHHELD`).
* **Proposal format.** The raw-replay IR (`ir._raw_data`) plus, when the
  retained derivative names them, a **registered-functions table** (task schema
  `autoeif_candidate_task_v2`, record version 3). The system builds the table
  from the retained derivative and its own registrations for the problem; a
  proposal can only refer to a row by name, the row's `definition_sha256` and
  one of its exact argument lists, and decodes to the ordinary `Nuisance` /
  `Density` node. Unknown names, hash or argument mismatches are
  `MODEL_BINDING_ERROR`; there is no field to define a function (see
  [security and trust](security-and-trust.md#input-safety)). Tasks without
  such nodes keep schema v1 byte for byte.
  * *Can be proposed:* a candidate task is built for all 19 specs in
    `examples/specs/`, including the nuisance-named `ate_aipw`,
    `mar_mean_aipw`, `potential_outcome_mean`,
    `fixed_reference_selected_mean_discrete` and the density-named
    `quantile_estimating_equation`).
  * *Still excluded* (`NO_CLOSED_RAW_REPLAY_ENCODING`): parameterised nuisance
    families (e.g. the Cox risk sets `S0(t)`), references inside compact
    `E[...]` bodies, raw integrals or raw-density arguments, and the node types
    `EventCondExp`, `ModifiedMeasureIntegral`, `BoundVar` and
    `StieltjesIntegral`. Simplify reuses this task, so the same scope applies
    to it.
* **Scalar requests only.** Native matrix and predictable request families
  (`request_execution.execute_request`) accept proof-body proposals only. A
  candidate proposal there is `UNSUPPORTED`.
* **A measurement-only variant exists.** `--mode candidate-proposal-track`
  (`execution._candidate_track`) asks one *blind* candidate proposal: the
  deterministic candidate is withheld from the proposer. It records the
  outcome and never changes the selected result, the status or the exit code.
  `deterministic-first`, by contrast, shows the proposer the system's
  candidate.

### 4. Simplify (exists)

`autoeif execute --mode deterministic-first --provider-config FILE --simplify`,
`autoeif execute-request ... --simplify` and `autoeif derive-report --assist
--assist-provider-config FILE --simplify` (`execution._simplify`, prompt
`runtime_simplify_v1`). Some certified results are correct but long: the
system's φ for the variance has 25 IR nodes. Simplify asks the proposer for a
shorter form φ′ of the system's certified φ.

There is no separate check. φ′ is simply another candidate:

* the proposer receives the frozen `execution.candidate_task` (source, DΨ and
  the system's φ), the same task as the Candidate slot;
* the reply goes through the same path (`_decode_candidate_proposal`, then
  `pipeline.run(..., candidate_override=φ′)`): the system writes the same
  theorem from DΨ, φ′ and T, and the same Lean kernel and axiom audit decide
  (`execution._certified`);
* the system's φ and its certificate stay the result.

When it is asked:

* only when the user passes `--simplify`; there is no automatic threshold;
* only when the selected result is certified and its candidate is the
  system's (a fixed proof retry counts; a user's or a proposer's candidate
  does not). If the result is not certified, Simplify is not asked and the
  Candidate and Proof slots apply;
* only when `candidate_task` freezes a task: a withheld baseline, a missing
  derivative or a φ outside the proposal format is never put into a prompt
  (`simplified.status: NOT_ELIGIBLE`, with the reason code);
* at most `--max-proposals` requests; it stops at the first certified shorter
  form.

**Scope.** Scalar results whose φ fits the candidate proposal format
(above, including registered nuisance and density functions). Measured with
the pinned Lean toolchain: Simplify is asked for
**all 19** `examples/specs/` (each system result is certified, and each
freezes a task, including the nuisance- and density-named `ate_aipw`,
`mar_mean_aipw`, `potential_outcome_mean`,
`fixed_reference_selected_mean_discrete` and `quantile_estimating_equation`). The system's φ ranges from
1 to 124 IR nodes. Native request families are
not eligible.

What the `execute` record shows (`simplified`, also on the `execute-request`
envelope; the key is absent without `--simplify`, and the output is then
byte-identical):

* `result`, `status`, `assisted` and the exit code are those of the run
  without `--simplify`. The system's φ stays the headline.
* A certified φ′ whose IR node count is strictly smaller is reported
  **second**, as `simplified.shorter_form` ("shorter form, also certified"),
  with its own `candidate_sha256`, node counts, formula, certificate path and
  hash, and `provenance` (`candidate: proposal:simplify`). A stderr line names
  both hashes.
* A φ′ that is not certified (wrong, malformed, bound to another task,
  refuted, unproved, or not shorter) is recorded only: a `simplify_<i>` attempt
  row and an assist-record row (`slot: simplify`, `accepted: false`). It is
  never shown as a result.

Example (variance; run with the pinned Lean toolchain). The system's φ has 25
nodes. `(Y − E Y)² − E[Y²] + (E Y)²` has 16 nodes, and Lean certifies it. The
equal form `(Y − E Y)² − E[(Y − E Y)²]` has 18 nodes, but its proof fails, so
it is recorded only.

```bash
autoeif execute --spec examples/specs/variance.json \
  --mode deterministic-first --provider-config provider.json --simplify
```

```json
"simplified": {
  "status": "SHORTER_FORM_CERTIFIED", "prompt_version": "runtime_simplify_v1",
  "kernel": {"candidate_sha256": "…", "node_count": 25, "result_stage": "deterministic"},
  "attempt_stages": ["simplify_0"], "provider_calls": 1, "reason_code": null,
  "shorter_form": {"label": "shorter form, also certified", "result_stage": "simplify_0",
                   "candidate_sha256": "…", "node_count": 16, "kernel_node_count": 25,
                   "verdict": "FORMALLY_VERIFIED", "certified": true,
                   "certification_basis": "COMPILED_DERIVATIVE", "sympy": "…", "latex": "…",
                   "certificate": {"artifact_path": "…", "certificate_sha256": "…", "theorem": "…"},
                   "provenance": {"problem": "user", "candidate": "proposal:simplify",
                                  "proof_body": "kernel"},
                   "assisted": true}}
```

### 5. Proof (exists)

When a generated theorem fails to prove, the runtime does two things:

1. It retries two fixed tactic bodies
   (`formal.proof_proposals.DETERMINISTIC_PROOF_BODIES`).
2. In `deterministic-first` mode, it offers the frozen proof task
   (`formal.proof_proposals.ProofTask`, schema `autoeif_fixed_proof_task_v1`)
   to the proposer.

Only the headline proof body may change (`ProofTask.apply`). The statement,
candidate, derivative bindings, expected type and runner inputs are fixed.
The Lean kernel and the axiom audit decide. This slot is available for scalar
and native request families (`request_execution`).

### 6. Target-derivative proof (exists for four typed kinds)

**What it is.** The core certificate proves that the candidate φ represents,
on the tangent space, the functional `s ↦ ⟨h, s⟩` produced by the symbolic
differentiation step. It does not prove that this functional is the
derivative of the target Ψ ([trust model](trust-model.md)). For the fifteen
basic cases of `--prove-target-derivative` and for further `expression` programs the system proves that itself. For
four other typed kinds it cannot, and this option lets a user (or an LLM, or
any external prover) supply the missing Lean proof:

* **the system writes the theorem and freezes it.** The statement is generated
  from the typed spec and the system's own core certificate: the core
  certificate verbatim, `psiFun` (Ψ as a functional of the measure, with every
  nuisance recomputed under the measure), the theorem with `sorry`, the joined
  theorem, and, where the model is nonparametric, the bridge to the
  bounded-score affine paths of `lean/proofs/BoundedScorePath.lean`;
* **the prover writes the proof,** and only the proof: everything outside the
  proof region must be byte-identical to the emitted statement;
* **the Lean kernel is the only gate.** The file is checked by the same
  machinery as an ordinary certificate (`formal.runner.check_artifact`): the
  restricted certificate language, the pinned preludes compared with a
  reference rebuilt from the repository, one compile under the pinned
  toolchain, a replay of every declaration through the Lean kernel, the joined
  theorem's declared type re-elaborated outside the file, and an axiom
  allow-list of `propext`, `Classical.choice`, `Quot.sound`; both the candidate
  binding and the derivative (statement) binding must hold, and the run must have
  been inside the OS sandbox. Nothing inspects who or what wrote the proof. On
  failure the ordinary result stands unchanged, with the line
  "target-derivative proof submitted, not accepted: <reason>";
* **the task directory is not trusted.** `check` takes the user's spec
  (`--spec`), REGENERATES the task in memory (statement, declared type,
  bindings, pins, scope, task hash) exactly as `derive-report` does, requires the
  directory to equal it (statement bytes, hash, every `task.json` field) and
  reads everything else from the regenerated task. A directory edited together
  with its hashes (theorem replaced by `True`, a `(hF : False)` hypothesis added)
  is refused at that comparison. Without `--spec` only `--lint` is possible: a dry
  check that never says ACCEPTED and yields no scope;
* **the proof file is executed.** It is Lean source, so it can run code at check
  time (`run_meta`, `run_tac`, `simproc`, `notation3` ... elaborate to code). The
  defences are the sandbox (bubblewrap on Linux, `sandbox-exec` on macOS: listed paths read-only, one writable work
  directory, no network; an uncontained run is never accepted and the result
  records `contained` and the mechanism), the audit driver read before the
  compile, and a fresh audit directory per run. The text scans are early refusals,
  not the defence: `sorry`, `axiom`, `elab`, `macro`, `syntax`, `notation`,
  `run_cmd`, `#eval`, other `set_option`, attributes other than `@[simp]` /
  `@[reducible]` (runner), and in the proof region `run_meta`, `run_elab`,
  `run_tac`, `by_elab`, `notation3`, `binder_predicate`, `simproc`, `local
  instance`, `export`. They do NOT block `open ... in`, `universe`/`variable`,
  `alias`, `irreducible_def`, `unseal`, `native_decide`, closing and reopening a
  namespace, or an unterminated comment. None of these yields a false
  acceptance, because acceptance rests on the kernel replay of every declaration,
  the axiom allow-list and the type comparison in an environment the file cannot
  reach, not on the scan; they can only make the file fail.

**Commands.**

```bash
autoeif proof-task emit  --spec S.json --out-dir D      # Statement.lean, statement.sha256, PROVER_BRIEF.md, task.json
autoeif proof-task splice --task D --region region.lean --out Proof.lean   # optional: frozen text + your region
autoeif proof-task check --spec S.json --task D --proof Proof.lean   # ACCEPTED / NOT ACCEPTED: <reason>
#   exit 0 accepted; 1 not accepted; 2 usage / unreadable task; 3 nothing decided (no toolchain, timeout, no sandbox)
autoeif proof-task check --lint --task D --proof Proof.lean          # dry: never ACCEPTED, exit 4 = lint passed
autoeif derive-report --spec S.json --out-dir out --target-derivative-proof Proof.lean
autoeif derive-report ... --require-end-to-end [--accept-in-model-path-class]   # the latter only for the factorized kind
autoeif execute --spec S.json --target-derivative-proof Proof.lean   # --mode deterministic-only
```

`emit` needs no Lean. `check`, and the two commands with
`--target-derivative-proof`, need the pinned Lean toolchain; budget
2-6 minutes and up to about 7 GB for them.

**Practical recipe (spec, compile loop).** `python -m autoeif ...`
and the console script `autoeif ...` are the same command.

*The spec for a lifted literature case.* A spec file you wrote is passed as is.
For a case from `benchmarks/literature_eif/specs/` take the typed spec from the
DSL lift, one process per case, from the repository root:

```python
import json, sys; sys.path.insert(0, ".")
from benchmarks.literature_eif.specs import D01_ipsi_single as case   # any covered case module
from autoeif.lift import lift_dsl_estimand
bundle = case.build()
json.dump(lift_dsl_estimand(bundle.estimand).spec_dict, open("spec.json", "w"), indent=1)
```

*Resources.* `proof-task check` and `derive-report --target-derivative-proof`
compile with Lean (several minutes, up to about 7 GB).

```bash
autoeif proof-task check --spec spec.json --task task --proof Proof.lean; echo CHECK_EXIT=$?
```

*Compile loop while writing the proof.* With the Lean variables of
your installation set (`AUTOEIF_LEAN_BIN`, `AUTOEIF_LEAN_PREBUILT`; see
[reproduction](reproduction.md)):

```bash
export PATH=$AUTOEIF_LEAN_BIN:$PATH
LP=$AUTOEIF_LEAN_PREBUILT/.lake/build/lib/lean
for p in $AUTOEIF_LEAN_PREBUILT/.lake/packages/*; do LP=$LP:$p/.lake/build/lib/lean; done
export LEAN_PATH=$LP:$PWD/dev
lean -o dev/Proof.olean dev/Proof.lean          # the whole file: about 2 minutes
```

To iterate faster compile the frozen prefix once: copy the bytes of
`Statement.lean` up to (not including) the theorem to be proved (for the
three-theorem kind, up to the `BEGIN PROVER REGION` line) to
`dev/DevPrefix.lean`, run `lean -o dev/DevPrefix.olean dev/DevPrefix.lean`, and
start each draft with `import DevPrefix`, the same `open` / `namespace` lines and
the theorem statement (about 50 s instead of 2 minutes for the incremental-propensity kind). This is
for your own iterations; the check always compiles the complete `Proof.lean`, so
finish with a run on the full file.

Records of prover runs on the four kinds are in [proof records](evaluation/proof-records.md).

**What is covered, exactly.** Four typed kinds, each with a statement template
written by hand for the instance it covers (`src/autoeif/proof_task/templates/`
and `src/autoeif/proof_task/statements.py`). Around the template text the system
adds blocks delimited by `-- ===== BEGIN BOUNDED-SCORE BRIDGE ... =====` /
`-- ===== END BOUNDED-SCORE BRIDGE =====` lines; deleting them
(`proof_task.statements.strip_bridge`) gives the template text back, and
`tests/test_proof_task.py` pins its SHA-256 on one example spec per kind. The
statement hash of an emitted task (`statement.sha256`) is the SHA-256 of the
`Statement.lean` that `proof-task emit` writes: it depends on the spec, the
template, the core certificate the pipeline generates for the spec and the
inlined preludes. For the
three nonparametric kinds the added blocks are (a) three extra `import` lines and the
inlined, pinned prelude `lean/proofs/BoundedScorePath.lean`, before the core
certificate, and (b) after the frozen suffix, the theorem
`autoeif_certificate_bounded_score` with its type witness, derived from the
joined theorem by `AutoEIF.BoundedScorePath.isEIF_relative_to_boundedScorePaths`
(the bridge to StatLean's `NondominatedPathwiseDifferentiableAt` on the
bounded-score cone; this is the audited headline of those three kinds). For the
factorized kind it is a one-theorem alias, in the namespace the audit
elaborates declared types in, of the joined theorem of the template. For these four
kinds only; any other kind is refused with the reason, and so is any instance
a template does not cover:

| Kind | Frozen theorem | Scope value on acceptance | Not covered (refused) |
|---|---|---|---|
| Incremental propensity mean (`incremental_propensity_mean`) | `target_derivative`: along `dP_t = (1 + t g) dP`, `t ↦ Ψ_δ(P_t)` (π, μ₁, μ₀ recomputed under `P_t`) has derivative `⟨hRepr, g⟩` | `PROVED_BOUNDED_SCORE_PATH_CLASS` | numeric δ |
| Single-time modified treatment policy mean (`modified_treatment_policy_mean`) | `target_derivative`, regression recomputed under `P_t` as a ratio of cell integrals | `PROVED_BOUNDED_SCORE_PATH_CLASS` | any instance other than the one the template covers (A in {0,1,2}, binary L, outcome Y, policy [[0,1],[1,2],[2,2]]): "the statement template covers only one instance of the single-time modified treatment policy mean ..." |
| Threshold estimating-equation root (the 1/3-quantile of Y) | `psiFun P = q` and the derivative of the generalized inverse of the perturbed law | `PROVED_BOUNDED_SCORE_PATH_CLASS` | any level other than 1/3, any other coordinate or parameter name |
| Mean under a factorized model with a known mechanism (X free, A given X known, Y given X, A free) | three theorems: T-A paths stay inside the model and Ψ is differentiable along them, T-B1 the declared tangent space is in the closure of the span of the bounded model scores, T-B2 the declared tangent space is closed | `PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL` | any other block structure, status vector or coordinate order |

**The wording that goes with every acceptance.** The result is end to end
relative to the bounded-score AFFINE paths `dP_t = (1 + t g) dP` (inside the
declared model, for the factorized kind), under the certificate's hypotheses.
It is not a statement about all smooth or QMD paths, unbounded-score paths, or
an efficiency bound. The statements for these four kinds come from hand-written
templates, each for the instance it covers; they are not derived by a general
procedure, and an instance a template does not cover is refused, never generated.
The frozen statement is pinned by its SHA-256 (`statement_sha256` in `task.json`; `statement_pinned` is true for every emitted task, because the template covers the instance), and `autoeif proof-task check` compares everything outside the proof region with it byte for byte. The report
carries the label `proof_body: proposal` (`assist_provenance`, stage
`target_derivative_proof`) and the hypotheses and caveats of the kind:

* incremental propensity: `μ_a ∈ L²(P)` (a hypothesis of the certificate);
* modified treatment policy: the covariate L is binary and all cells are positive;
* quantile: `F` is differentiable at `q` with nonzero slope;
* factorized model: `X` and `A` are real-valued, and maximality of the path class
  (that every bounded-score affine path inside the model has such a score) is
  not proved. Therefore plain `--require-end-to-end` does NOT pass on this scope
  (exit 23, the message names `PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL`); the
  separate opt-in `--accept-in-model-path-class` accepts exactly this statement.
  PROVED: for the bounded-score affine paths that stay inside the declared model,
  Ψ is differentiable with derivative `<φ, g>` and the declared tangent space is
  the closure of the span of the scores of those paths (T-A, T-B1, T-B2). NOT
  PROVED: that these are all the bounded-score paths of the model, other or
  general QMD paths, that φ is the model's own canonical gradient.

#### The automated loop: `--target-derivative-proof-assist`

When a user does not get an end-to-end result and has no prover at hand, the system
can run the loop itself. **Status: experimental.**

```bash
autoeif derive-report --spec S.json --out-dir out --assist --assist-provider-config provider.json \
        --target-derivative-proof-assist --max-proof-rounds 12 [--require-end-to-end]
autoeif execute --spec S.json --mode deterministic-first --provider-config provider.json \
        --target-derivative-proof-assist --max-proof-rounds 12
```

What happens. The default run is made exactly as without the flag. If its result is
certified but not end-to-end (`functional_derivative_lean = NONE`) and a statement
template covers the spec, the system emits the frozen task **in memory** and, for
each round, (1) sends the provider a prompt, (2) takes the JSON field `proof_region`
of the reply, (3) splices `frozen prefix + region + frozen suffix` itself, (4) runs
the **unchanged** `proof-task check` (`check_proof`) on the file, (5) on failure
sends back a bounded summary of the Lean errors. A round is accepted **only** on an
ACCEPTED result of that check: the report then carries the end-to-end scope of the
kind, `proof_body: proposal`, and the list of rounds used. Otherwise the result
stands exactly as without the flag, plus one line, "target-derivative proof requested
from `<provider>/<model>`, not obtained after N rounds: `<last reason>`" (stderr,
`report.md`, `report.json` `target_derivative_request`). Without the flag the run is the default run, and its outputs are unchanged.

The prompt (`proof_task/prompt.py`): the emitted brief (without its sections for a
prover with a shell); the frozen text before the proof region, with each inlined
repository prelude replaced by a marker line; an excerpt of the frozen text after it;
the **exact signatures, never the proofs**, of the reusable lemmas the brief names,
extracted from the inlined preludes (a named file that is not inlined is said to be
unavailable); and the output contract: ONE JSON object `{"task_sha256", "proof_region"}`,
the complete region, no fences, no `sorry`, starting with the comment line `-- region`
(every provider reply goes through a step that trims the whitespace at both ends of each
JSON string, which would remove the indentation of the first tactic line; the comment
keeps it and Lean ignores it). From round 2 on it adds the previous region,
the feedback and one line per earlier round. The model never sees or edits anything
that affects the statement, and the prompt contains no accepted proof.

The feedback (`proof_task/feedback.py`): the first 5 Lean errors with line numbers
relative to the proof region (line 1 = first line of the region the model wrote), the
offending source line of each, Lean's own message in full for the first error (it holds
the goal state: hypotheses and `⊢`), later messages shortened, all squeezed into 3000
tokens (estimated as UTF-8 bytes / 3) keeping the head and the longer tail of a message,
so the `⊢` line survives. A failure before any compile (a `sorry`, a meta-programming
spelling) is just the reason.

Limits. `--max-proof-rounds N` (default 6, at most 20; each round is a model call and a
full Lean check); `--proof-loop-wall-s S` (default 7200: no round starts after it is
spent, and a running round's Lean timeout is cut to what is left); the per-call
output-token limit is the provider file's `max_output_tokens` (at most 32768, or 64000 with `allow_large_output`; a thinking
model needs 24000 or more, or its replies are cut off and the round is lost); also from
the provider file `max_calls` (at least the round budget: the loop stops when the call cap
is reached; the command warns), `max_prompt_bytes` (a prompt is 30-110 KB: raise it, for
example to 400000), `max_output_bytes` and `max_total_output_bytes`, and `wall_s` per call.
The optional provider fields `temperature` and `seed` (`openai_compatible_api`: default
temperature 0, seed 0; `anthropic_messages_api` takes `temperature` only, a number in 0..1,
and sends none when it is absent) exist so that
repeated runs can differ and a reasoning model need not run greedy. `"temperature": null`
sends no temperature at all (see [Providers](#providers)).

Providers. The loop works with any provider of `runtime_providers`: the supported
general routes are `openai_compatible_api` (a hosted https endpoint, or a model served on
your own machine at a literal loopback address) and the Anthropic Messages API
(`anthropic_messages_api`, same key and URL rules). The no-tools Claude Code provider
`claude_subscription` (`claude -p --tools ""` in a bubblewrap sandbox with no project
files, under the callcap wrapper) also works, with two properties of that provider that
matter here: a request that needs a second upstream request is refused by its bound of
ONE inference per call (so the loop asks it without the reply schema, whose
implementation needs a second request, and a reply that does not fit one response is lost
as `CALLCAP_EXHAUSTED`), and it needs a no-tools attestation (one counted canary request
in its ledger, made in Python with `RuntimeProvider.request(..., attest_no_tools=True)`;
no `autoeif` command makes it). A request that did not run because the
callcap proxy missed its start deadline (`CALLCAP_UNAVAILABLE`, nothing sent) is asked
again up to three times.

Machine and cost. **Lean runs where the command runs**: every round compiles the
file (about 2-6 minutes and up to about 7 GB) after the default run's own compile, so run the
command on a machine with the pinned Lean environment and at least 7 GB of free memory;
a 12-round run takes about an hour of Lean alone, plus the model's time.

Resumable and idempotent. Each round has its own directory,
`<out-dir>/[lean/]target-derivative-proof-task/loop/round-NN/` (`prompt.txt`,
`reply.json`, `region.lean`, `Proof.lean`, `check.json`, `feedback.txt`, `round.json`) and
`loop/loop.json` summarises the loop. Start the same command again and finished rounds
are reused without asking the model or running Lean; a round that has a reply but no
result is checked again; a failed model request is asked again; a stored ACCEPTED is
never trusted, its `Proof.lean` goes through the check again; a round whose prompt hash
changed is redone.

Records. Every round is an attempt row `target_derivative_proof_round_<k>` of
`assist-execution.json`, and a hashes-only row of `assist-records.jsonl` with slot
`target_derivative_proof` (prompt, reply and region hashes, proof hash, Lean status,
error count, token counts, seconds, failure labels from the failure taxonomy; never a
text). The texts are in the round directories and in the provider ledger, as for every
slot; the API key is in none of them.

What it is not. It is not an agent: the model has no file access and no compiler, so it
cannot iterate the way an agent that compiles can; a lower success rate is expected. It is not a second gate: the only decision is the unchanged
check, and no check of the model's output is added (the echoed `task_sha256` is recorded
as a diagnostic and never refuses a reply; a markdown fence is not repaired, it fails in
Lean). It does not change the statement, the scope values or the four kinds. It
cannot be combined with `--prove-target-derivative`, `--target-derivative-proof`,
`--rewrite` or a user proposal; it needs `--assist` (a provider file). A different
provider, or a retry, is a new run, not evidence about another run.

### 7. Statement and proof for problems without a route (exists; an LLM-assisted result)

`autoeif lean-assist --spec S.json --provider-config FILE --out-dir out`, then the same command with
`--confirm-statement SHA256` (`lean_assist/`: `run.py` the stages, `prompts.py` every prompt text, `statement.py` the file layout
and static checks, `proof.py` the accumulating proof loop and its stall guards, `model.py` the calls, tokens and cost ledger, `pricing.py` the cost estimates, `accept.py` the acceptance, `records.py` the report and the bundle). The
page [lean-assist](lean-assist.md) has the options, the files and a worked example; this section states the rules.

**Scope.** The unchanged pipeline runs first. The command goes on only when the system's verdict is
`NUMERICALLY_VERIFIED_ONLY` or `FORMAL_VERIFICATION_UNSUPPORTED` with a candidate, and the model is nonparametric with the full
tangent space (the statement form is "every bounded mean-zero score path", which covers L²₀(P) and nothing smaller). A
certified, refuted or candidate-less result, a restricted or declared-tangent model, a factorized, score-span, Cox, Gaussian
or MDP model, and a declared full-data model are refused (exit 3) with a reason code; no model is asked.

**What the model writes, and who checks what.**

* The model writes the statement: the definitions of the target as a function of the measure and of the candidate, and the
  headline theorem `eif_certificate` (`MemLp phi 2 P`, mean zero, and the two-sided `HasDerivAt` of the recomputed functional
  along every bounded mean-zero score path), with exactly one `sorry`. The system fixes the prelude (byte-identical to the
  repository's copy), the markers and the headline's name, and refuses a file that changes the prelude, adds a forbidden
  construct, lacks the form or does not compile with exactly one `sorry` (up to 3 repairs).
* A **counterexample check** (a second kind of call: is the statement false as written, above all for a missing moment or
  integrability hypothesis?), a **plain-language reading** and a **fidelity review** (a second call, which also answers whether the
  hypotheses are sufficient for the conclusion) are model output. They are
  shown to the user, labelled as such, and are never evidence and never gates; a defect that survives the repairs is shown, and
  an unattended (`--yes`) run does not prove such a statement.
* The user confirms the statement: the command prints the reading, the variables and hypotheses (read from the theorem by the
  system), the Lean text and the SHA-256 of `Statement.lean`, and stops. Proceeding needs `--confirm-statement SHA256`. `--yes`
  runs on without a person; the report then says "statement NOT confirmed by a person" and a proved run exits 12, not 0.
* The model proves it in rounds. Each round returns `lemmas` (complete lemmas), `plan` (lemma statements with `sorry`: open
  placeholders the main proof may use at once) and the main `proof`; the system splices them into the frozen file (the model supplies
  the text of the regions and nothing else), ordered by what they mention (a lemma after every lemma it uses; lemmas that use each
  other in a cycle make the round refused), compiles it, and keeps every lemma that compiled, contains no
  `sorry` and rests on no open lemma as ACCEPTED (shown to later rounds as a signature, never repeated). A placeholder, and a lemma
  that waits for one, stays OPEN; a failed lemma is shown once with Lean's errors (truncated). A proof can be accepted only with no
  open lemma left.
* **Acceptance is the system's, with no model**: everything outside the two regions is byte-identical to the confirmed
  statement; the runner's audit (restricted language, containment, kernel replay of every declaration, axioms only `propext`,
  `Classical.choice`, `Quot.sound`, no `sorryAx`; resource options `maxHeartbeats` and `maxRecDepth` allowed as in the
  target-derivative proof task, nothing else relaxed); a fresh compile in a clean directory whose headline type, printed with
  every name and instance elaborated, equals the one printed for the confirmed statement.

**Labelling.** `report.md`, `report.json`, the bundle's `REPRODUCE.md` and the output of `verify_bundle.sh` begin or state that
this is an LLM-assisted result of AutoEIF: a language model wrote the theorem and its proof, AutoEIF ran the system pipeline, checked the
proof with the Lean kernel and bundled the evidence, the statement was not produced by AutoEIF's deterministic derivation, and how faithful
it is rests on the user's confirmation. `report.json` carries the system's verdict unchanged (`system`) and, apart from it, `llm_lean` (`status`
`PROVED`, `NOT_PROVED`, `STATEMENT_NOT_CONFIRMED`, `STATEMENT_FAILED` or `NOT_RUN`; the statement block; the confirmation
record; the rounds; the acceptance stages; calls and tokens), `result_kind: "llm_assisted"`, `statement_authorship: "language_model"`
and `statement_confirmed_by` (`"person"`, `"yes_flag"` or `null`). The vocabulary of the certificate
path (`FORMALLY_VERIFIED`, the proof scope, `certification_basis`) is not used for this result and no verdict of any other command
changes. The records (`lean-assist/calls/`, `bundle/records.jsonl`, `bundle/ledger.jsonl`) follow the rules of
[Records](#records): the reply texts are in the call files and the provider ledger; the records hold hashes and counts.

**Frozen library block.** A statement file can carry a second frozen block after the prelude: a versioned, byte-pinned library of proved
lemmas (for example chain rules for derivatives of integrals along the affine path), described by `lean_assist/data/library_block.json`.
It is pasted into `Statement.lean` and `bundle/Library.lean` exactly as the prelude is, its signatures are listed in the statement and
proof prompts, everything outside the model's regions (the block included) is compared byte for byte against the confirmed statement,
and the manifest and report record its name, version and SHA-256. The shipped manifest names the affine-path chain library
(`AffinePathChain`, version 1, `lean/proofs/AffinePathChain.lean`), which is loaded by default; see
[lean-assist](lean-assist.md#the-frozen-library-block).

**Budgets.** The provider file's `max_calls`, `max_prompt_bytes`, `max_output_tokens` and `wall_s` bind every call;
`--max-rounds` (default 20), `--max-output-tokens` and `--proof-wall-s` bound the proof loop. The prompts are large (the
frozen file and the library signatures): set `max_prompt_bytes` to at least 200000. `--statement-effort` and `--proof-effort` set the
reasoning effort per stage for the `anthropic_messages_api` provider kind.

**Known failure modes.** A statement that is false as written (a missing moment hypothesis); a proof that does not fit in the
rounds (functionals with several nuisances or a continuous conditioning variable); an implicit target (a root of an estimating
equation). Each ends in exit 10, 20 or 21 and changes nothing about the system's result.

### Model-aware construction (M3) is unchanged

When a restricted model's projection cannot be computed, the candidate stays
withheld. M3 has no proposal slot.

## What you can do next

A report whose verdict is `NUMERICALLY_VERIFIED_ONLY`, `FORMAL_VERIFICATION_UNSUPPORTED`, `FORMAL_PROOF_FAILED`, `DERIVATION_FAILED` or
`REQUIRED_CHECKS_INCOMPLETE` (or a withheld candidate of one of the first four), and a certified one that can be shortened, ends with
the section **Options with LLM assistance (off by default)**, and `report.json` carries the same content under `next_steps`. Nothing contacts a model to produce it: the system looks at the structured facts of the
run (the verdict, the refusal's module and reason code, the model kind, whether a candidate and the retained derivative DΨ exist, whether
a Lean proof route was selected, the flags the run was made with) and lists only the options that apply, each with a one-line reason, a
command you can copy, and what the model can and cannot do. Every option is opt-in and needs a provider file
([Providers](#providers)); the command shows `provider.json` for it and the actual `--spec` path of the run (`SPEC.json` when the
specification was inline or read from English). A model never decides acceptance; Lean does, and a `lean-assist` result is an LLM-assisted result: its statement is
model-written and confirmed through `--confirm-statement` or `--yes`.

The section is defined for a certified result (which can be shortened) and for the verdicts below. For every other verdict there is no
section and `next_steps.options` is empty. When a verdict is in the table and no option applies, the section says so and `next_steps`
carries `none_apply_reason`. The table is in `src/autoeif/next_steps.py` (`OPTIONS`); a test compares it with this one.

| Situation (exit code) | Option | Command | Listed when |
|---|---|---|---|
| `numerical_only` (10), `unsupported` (11), `derivation_failed` (22) | `rewrite`: another typed problem that the system can handle (slot 2) | `autoeif execute --spec SPEC.json --rewrite --mode deterministic-first --provider-config provider.json --out-dir out-rewrite` | the refusal is one of slot 2's (`DERIVATION_FAILED`, `FORMAL_VERIFICATION_UNSUPPORTED`, or `NUMERICALLY_VERIFIED_ONLY` with no proof route); not for `--no-formal` or a host without Lean |
| `proof_failed` (20), `unsupported` (11), `numerical_only` (10) | `candidate_or_proof_proposals`: another candidate or a proof body (slots 3 and 5) | `autoeif derive-report --spec SPEC.json --assist --assist-provider-config provider.json --max-proposals 2 --out-dir out-assist` | the retained derivative DΨ exists, a Lean proof route was selected, Lean ran or could run, and the run was not itself made with `--assist` |
| `unsupported` (11), `numerical_only` (10) | `lean_assist`: a model writes the Lean statement and its proof (slot 7; an LLM-assisted result) | `autoeif lean-assist --spec SPEC.json --provider-config provider.json --out-dir out-lean-assist` | a candidate the numerical layers did not refute, no Lean certificate, a nonparametric model, and not `--no-formal` or a host without Lean |
| `certified` (0; 23 with `--require-end-to-end`) | `simplify`: a shorter form of the candidate (slot 4) | `autoeif derive-report --spec SPEC.json --assist --assist-provider-config provider.json --simplify --out-dir out-simplify` | the candidate and DΨ exist and the run was not made with `--simplify`; otherwise the section is absent |
| any uncertified situation above, when the input was English text | `translation`: another reading of the text (slot 1) | `autoeif translate --text-file ask.txt --provider anthropic --model MODEL --out spec.json` | the run was made with `--ask`; the typed problem is shown again for your confirmation |

In the translation command, `ask.txt` stands for a file holding your English description (or pass it inline with `--text`) and
`MODEL` for a model name of the provider.

No option applies, and the section says so (`none_apply_reason`), in three cases: `required_checks_incomplete` (exit 24), always, because
no candidate was released, so no proposal task is offered (complete the required check named by the reason codes first);
`numerical_only` or `unsupported` (exit 10, 11) when Lean was disabled (`--no-formal`) or is unavailable, because no proposal could be
certified; and `derivation_failed` (exit 22) when the problem is not eligible for a rewrite, because no derivative was retained for a
candidate task.

What each option can and cannot do is stated in the section itself. In short: a rewrite or a translation proposes a typed problem that
you confirm (a certified rewrite exits 12, never 0); proposals of a candidate or a proof body are kept only if the Lean kernel certifies
them, otherwise the result above stands unchanged; `lean-assist` adds a model-written statement that you confirm and a proof that the
kernel checks, reported beside the system's unchanged verdict; `--simplify` shows a shorter form second, only if Lean certifies it.

## Labelling

* **exists:** each proposal attempt is a row in `ExecutionResult.attempts`,
  with `failure_category`, `failure_stage` and `failure_detail_code`
  (`failure_taxonomy`). `user_submissions` and `requested_proposal_accepted`
  report a user's own proposals.
* **exists:** a top-level provenance label (`assist_provenance.py`). The
  execution record of `execute` / `interpret` (`ExecutionResult.to_dict`) and
  the `execute-request` envelope carry `assisted`, `provenance` (the producer
  of `problem`, `candidate` and `proof_body`, read from the stage label of the
  selected attempt) and `refusal` (`null` when certified). The system, its
  fixed proof retries and the user's own submissions are not assistance.
  `assist_provenance.label_report` and `bundle.write_bundle(...,
  provenance=...)` add the same block to `report.json`, `report.md` and
  `manifest.json` only when assisted; unassisted output is byte-identical.
  The fields are optional and change no format version. An assisted result
  is never counted with unassisted ones.

## Records

* **exists:** `runtime_providers.ProviderLedger`, an append-only JSONL of
  provider reservations and receipts (the `ledger` path of the provider
  file). Each `receipt` row is the provider's reply record and **holds the
  full reply text** in `final_text` (the proposed candidate, proof body or
  problem), with the model names, usage and status. It does not record the
  checked outcome of a proposal.
* **exists: uniform refusal record** (`refusal.py`: `from_result`,
  `from_report`, `from_spec_error`, `from_native`). Every "cannot handle" in
  M1-M5 gives one small record,
  `{"module": "M1".."M5", "reason_code": <bounded slug>, "detail": <text>}`.
  It reuses `failure_taxonomy.detail_code` and the existing reason codes. The
  detail of a withheld run names reason codes only.
* **Which files hold what.** All are local files that you place (the ledger
  path is in the provider file; the others are in `--out-dir`); nothing is
  uploaded. The reply text is in the ledger receipts, in `assist-execution.json`
  (`derive-report --assist`) and in the JSON record `execute` prints (its
  provider receipts). `assist-records.jsonl` and `rewrite-proposals.jsonl`
  hold hashes and codes only. The API key is in none of them; it is read at
  request time and never written.
* **exists: assist record** (`assist_records.py`). With a provider,
  `execute`, `execute-request` and `interpret` append one JSONL row per
  proposal attempt (rows of one run share `run_id`) to the local
  `<out-dir>/assist-records.jsonl`; nothing is uploaded and there is no
  user-level store. Hashes only: no reply text, no proposal text and no
  credential. Example row (abridged):

  ```json
  {"schema": "autoeif_assist_record_v1",
   "problem_sha256": "...", "slot": "candidate|proof|simplify|rewrite|translate",
   "module": "M2", "reason_code": "...",
   "proposer": {"provider": "...", "model": "..."}, "prompt_version": "runtime_proposal_v1",
   "proposal_sha256": "...", "check_outcomes": {"failure_category": "...", "verdict": "..."},
   "final_verdict": "FORMALLY_VERIFIED", "certified": true, "accepted": true}
  ```

## Providers

* **exists:** runtime proposals go through `runtime_providers.RuntimeProvider`
  with `codex_subscription`, `claude_subscription`, `local_llama` (loopback
  only), `openai_compatible_api` (any OpenAI-compatible chat-completions
  API: `runtime_providers._api_transport`, standard library only) or
  `anthropic_messages_api` (the Anthropic Messages API, same transport and the same
  key, ledger and budgets; see "Provider file for `anthropic_messages_api`").
  Translation (`nl.py`) has its own API-key providers (`anthropic`, `openai`,
  `openai-compatible`).
* **Subscription CLIs** (`codex_subscription`, `claude_subscription`) run where the
  vendor CLI is installed and logged in; no batch scheduler is required. Their
  protections are independent of the machine: the isolated scratch root, the
  call-capture bound, the no-tools sandbox and the ledger of every attempt. Each
  request needs, in the provider file's `paths`: `callcap_run`, the call-capture
  wrapper `tools/callcap/callcap_run.sh` with its runtime (without it the request is
  `NOT_RUN` with `UPSTREAM_BOUND_NOT_ENFORCEABLE`); the native ELF binary of the CLI
  (`native_codex_binary` or `native_claude_binary`); the credential file
  (`auth_file`, which must be `$CODEX_HOME/auth.json`, or `claude_credentials_file`,
  which must be `$CLAUDE_CONFIG_DIR/.credentials.json`, default `~/.claude`), mounted
  read-only; and an existing `scratch_root`. It also needs a no-tools attestation
  receipt for the same configuration and binary in the ledger: one counted canary
  request made in Python with `RuntimeProvider.request(..., attest_no_tools=True)`;
  no `autoeif` command makes it.
* **`local_llama`** takes `local_base_url`, a literal loopback URL with a port
  (`http://127.0.0.1:PORT/v1` or `http://[::1]:PORT/v1`), and a `requested_model`
  whose name contains `llama`.

### Limits of a provider file

The loader refuses a provider file whose budgets are outside these ranges; the message names the key and the maximum.
`derive-report --assist` and `lean-assist` exit 2; `execute`, `execute-request` and `interpret` print `{"status": "NOT_RUN", …}` and
exit 14. `wall_s` is the time
limit of one model call; the time budget of a loop is the option of the command that runs it (`--proof-wall-s` of `lean-assist`,
`--proof-loop-wall-s` of `derive-report`).

| key | accepted values |
|---|---|
| `max_calls` | 1 to 100 |
| `max_prompt_bytes` | 1 to 1048576 |
| `max_output_bytes` | 1 to 1048576 |
| `max_total_output_bytes` | 1 to 10485760 |
| `max_output_tokens` | 1 to 32768 (1 to 64000 with `allow_large_output`) |
| `wall_s` | 1 to 1800 |
| `max_retries` | 0 to 2 |

### Provider file for `openai_compatible_api`

The `config` object takes these fields (all but `provider`, `requested_model` and
`api_base_url` plus one key source are optional):

* `temperature`: when absent, the request sends `temperature: 0`. A number in 0..2 sends that value. **`"temperature": null` sends no
  temperature**, which some models require: the Claude 5.5 models answer HTTP 400
  ("`temperature` is deprecated for this model") to every request that carries one.
  A provider that answers HTTP 400 with a message that says the temperature is
  deprecated or unsupported is reported as a configuration error, with the hint
  `set "temperature": null in the provider file`; the request is not repeated.
  A file with `"temperature": null` has a different `config_sha256` from one
  without the field.
* `structured_output`: absent or `true` sends the JSON reply schema as `response_format`
  (see "Structured replies" below). **`"structured_output": false` sends no
  `response_format` at all.** Use it for an endpoint that does not decode by the schema.
  **The file for `https://api.anthropic.com/v1` must set it**: that endpoint answers HTTP 400
  to the candidate and Simplify schema (see "Structured replies" below). The prompt states
  the reply's JSON shape, and the reply is checked by AutoEIF against the original contract
  either way, so acceptance is the same. A file with `"structured_output": false` has a different
  `config_sha256` from one without the field.
* `seed`: an integer in 0..2³¹−1, sent with every request (default 0).
* `allow_large_output` (default `false`): with `true` the ceiling of `max_output_tokens` is 64000 instead of 32768
  (both API provider kinds; without it the ceiling is 32768).
* `max_output_tokens` (default 2048, at most 32768, or 64000 with `allow_large_output`): a thinking model's reasoning
  counts against it; use 24000 or more for such models and raise `wall_s`. A candidate or
  Simplify reply carries a whole IR tree: use **at least 24000** for them (11k to 28k
  completion tokens were observed); a smaller limit cuts the reply (`INFRA_OUTPUT_LIMIT`)
  and nothing is accepted from it.
* `max_prompt_bytes` (default 65536, at most 1048576): a request over the limit is **not
  sent** (0 calls; stderr and the report say `request not sent: prompt N bytes exceeds
  max_prompt_bytes M`). A candidate request for a large result needs a larger value (one
  prompt was 104,180 bytes), and a proof request after a failed Lean check can be larger
  still. Proof requests can reach several hundred thousand tokens and are expensive; raise
  the limit only for the request you mean to pay for.

A ready-to-copy file for Anthropic's OpenAI-compatible endpoint (`anthropic-provider.json`;
the key file holds the key and nothing else, and is not part of this file):

```json
{
  "config": {
    "provider": "openai_compatible_api",
    "requested_model": "claude-sonnet-5-5",
    "api_base_url": "https://api.anthropic.com/v1",
    "api_key_file": "/home/you/.config/autoeif/anthropic.key",
    "temperature": null,
    "structured_output": false,
    "max_output_tokens": 32768,
    "max_prompt_bytes": 200000,
    "max_calls": 4,
    "wall_s": 900
  },
  "paths": {"scratch_root": "autoeif-out/provider-scratch"},
  "ledger": "autoeif-out/provider-ledger.jsonl"
}
```

Any model id the endpoint serves can be the `requested_model`. All four settings `temperature`,
`structured_output`, `max_output_tokens` and `max_prompt_bytes` matter here: without
`"structured_output": false` every request is answered with HTTP 400, and a limit below the
reply's size cuts it. A reply is read as exactly one JSON object; the prompts say so (no
Markdown code fence, no text around the object), and a reply that is fenced or wrapped in
text is not repaired. It is refused with its code (`MARKDOWN_FENCED_JSON`,
`JSON_EMBEDDED_IN_TEXT`, `PROPOSAL_NOT_JSON`), which stderr and the report show (see
"A proposal that was not accepted" below).

Structured replies. The candidate, Simplify and proof requests send a JSON reply
schema (`response_format`, strict) unless the provider file says `"structured_output": false`.
Anthropic's endpoint rejects an object schema that does not say `additionalProperties: false`
(HTTP 400). For an `https` endpoint AutoEIF therefore adds `additionalProperties: false` to
every object node of the schema it sends that declares `properties` (also under `items`,
`anyOf`/`oneOf`/`allOf` and `$defs`), and changes nothing else; `required` is not touched.
A free-form object, one without `properties` such as `candidate_ir`, is sent as it is
(`{"type": "object"}`), because a closed free-form object would admit only `{}`. Anthropic's
endpoint does not accept that open object either: on `https://api.anthropic.com/v1` the candidate
and Simplify schema is answered with HTTP 400 (`additionalProperties` must be set to `false`
explicitly), so the provider file for Anthropic must say `"structured_output": false`. The schema only
shapes the request. The reply is read and checked by AutoEIF's own parser and checkers against the
original contract, exactly as for every other provider, so this accepts no reply that those checkers would refuse. A self-hosted `http://` loopback server gets the schema unchanged. An endpoint that ignores
`response_format` returns plain text, which is checked the same way; for it set
`"structured_output": false`. The candidate and Simplify prompts name the two reply keys
(`task_sha256`, `candidate_ir`) and the IR format (the task they carry holds the retained
derivative, and the system's candidate where it is shown, in that IR), so they do not rely on
`response_format` for the shape.

### Provider file for `anthropic_messages_api`

The same provider machinery with the Messages API on the wire (`POST <api_base_url>/messages`, headers `x-api-key` and
`anthropic-version: 2023-06-01`): the key is read from `api_key_file` or `api_key_env` at request time as for
`openai_compatible_api`, every attempt is a ledger row, `max_calls`, `max_prompt_bytes`, `max_output_bytes`,
`max_total_output_bytes`, `max_output_tokens`, `wall_s` and `max_retries` bind it, a refused HTTP status keeps its code (`api_http_429`), and the key is redacted from every
record. What it adds:

* `reasoning_effort`: `"low"`, `"medium"` or `"high"`, sent as `output_config.effort`. **Unset (the default) sends nothing.** A Claude 5.5
  model at its default effort can spend the whole output budget on hidden reasoning and return an empty reply; a lower effort and a
  larger `max_output_tokens` (with `allow_large_output`) avoid that. The option is refused for every other provider kind
  (`openai_compatible_api` included; its request carries no such field).
* `allow_large_output`: `true` lifts the ceiling of `max_output_tokens` to 64000.
* `temperature`: sent only if the file sets a number in 0..1 (absent and `null` send none). `seed` is refused.
* `max_output_bytes` bounds the RAW body of one reply, which carries the hidden reasoning blocks as well as the visible text;
  `max_total_output_bytes` bounds the reply text kept over the run (a call is made only if the text kept so far plus
  `max_output_bytes` fits). A file that sets neither gets limits that follow `max_output_tokens`: 12 bytes per output token plus 65536 for one reply
  (833536 at 64000 tokens) and 12 such replies in all (at most 10485760); a key the file sets keeps its value. Only the `text` blocks
  are kept in the ledger and the records, bounded by the same `max_output_bytes`. A reply over the limit is a failed attempt
  (`api_reply_byte_limit`) whose failure diagnostics give the limit and the size received; `lean-assist` stops with the keys to raise.
  A call that failed after the request was sent, with no usage block to read, is marked `usage_unknown` in its failure diagnostics.
* The reply is the concatenation of its `text` blocks; `thinking` blocks are never kept. A reply that stopped for any reason other than
  the end of the turn (`max_tokens` above all) is a failed attempt (`api_reply_incomplete_or_tool_call`) that keeps its partial text.
  No response schema is sent: the reply is validated locally against the original contract, as with `"structured_output": false`.

```json
{
  "config": {
    "provider": "anthropic_messages_api",
    "requested_model": "claude-sonnet-5-5",
    "api_base_url": "https://api.anthropic.com/v1",
    "api_key_file": "/home/you/.config/autoeif/anthropic.key",
    "reasoning_effort": "medium",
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

`autoeif lean-assist` asks the statement stage (statement, counterexample check, reading, review) at `--statement-effort` and the
proof rounds at `--proof-effort`; without a flag the file's `reasoning_effort` is used, and without that `medium` and `low`
(see [lean-assist](lean-assist.md#a-provider-file-for-the-anthropic-messages-api)). The flags need this provider kind.

### Assisted derive-report

`derive-report --assist` lets a language model propose a candidate or a Lean
proof body when the deterministic run does **not** end in a Lean certificate.
**A proposal is accepted only if the Lean kernel certifies it** (verdict
`FORMALLY_VERIFIED` under the certification contract that applies without `--assist`). Otherwise
the deterministic result, its report and its exit code stand. Numerical
agreement alone never accepts a proposal. Without `--assist`, nothing changes
and no model is contacted.

The proposer is any provider kind of a provider file ([Providers](#providers)); a minimal
file for an OpenAI-compatible API (`assist-provider.json`):

```json
{
  "config": {
    "provider": "openai_compatible_api",
    "requested_model": "your-model-name",
    "api_base_url": "https://api.example.com/v1",
    "api_key_env": "MY_API_KEY",
    "max_calls": 4
  },
  "paths": {"scratch_root": "autoeif-out/provider-scratch"},
  "ledger": "autoeif-out/provider-ledger.jsonl"
}
```

```bash
export MY_API_KEY=...        # the key itself is never written in the file
autoeif derive-report --spec problem.json --out-dir out/ \
    --assist --assist-provider-config assist-provider.json --max-proposals 2
```

* `api_base_url` must be `https://` (any host you choose); plain `http://` is
  accepted only for a literal loopback address such as
  `http://127.0.0.1:8000/v1`. Requests go only to that host, with no redirects
  and no proxies.
* The key is read at request time from the environment variable named by
  `api_key_env`, or from the credential file named by `api_key_file` (use
  exactly one). It is never written to the report, the ledger, the execution
  record or an error message.
* The budgets of the other providers apply: `max_calls`, `max_output_bytes`,
  `max_total_output_bytes`, `max_prompt_bytes`, `max_output_tokens`, `wall_s`
  and `max_retries`. `--max-proposals` (0..4, default 2) bounds the proposals
  asked in one run.
* **The prompt limit of a translation request.** `max_prompt_bytes` (default 65536) bounds a
  proposal request. A translation request, and the repair round that follows a refused reply
  (`interpret`), carries the translation prompt of about 60 KB; for a provider file of any of
  the five kinds that does not set `max_prompt_bytes` the limit of those requests is 262144. A
  file that sets `max_prompt_bytes` keeps its value for every request (the maximum is 1048576);
  a repair round needs about 72000 for an ASCII reply, at most about 102400.
* **Retries and backoff.** `max_retries` (0..2, default 0, which never retries) bounds the
  further attempts after a failed one. An HTTP reply is retried only when it is 408, 429 or
  5xx (529 included); every other 4xx, a refused temperature or a refused schema 400
  included, is a request the provider refuses again and is never retried. A failure without
  an HTTP status (a dropped connection, a malformed reply) keeps the plain retry. The wait
  before retry `n` (counting from 0) is one second times 2^n, scaled by a random factor
  between 0.5 and 1 (jitter) so that parallel jobs do not retry together, and capped at 30
  seconds; a `Retry-After` header (seconds or an HTTP date) raises the wait to the server's
  value, and a `Retry-After` above 60 seconds, or a wait that would reach `wall_s` since the
  request began, ends the retries and returns the failed reply. A retry is a further attempt
  of the ledger and counts toward `max_calls` (a retry the call cap refuses is not waited
  for); the wait is a `backoff` row of the ledger. A provider that limits concurrent
  requests (HTTP 429 on an array of jobs) is better served by `"max_retries": 2` and a few
  jobs at a time than by a large array without retries.
* **Thinking models need a larger output-token limit.** `max_output_tokens`
  (default 2048, at most 32768, or 64000 with `allow_large_output`) caps the completion, and a thinking model's
  reasoning counts against it, so a reply can be cut off (`finish_reason:
  length`, reported as `INFRA_OUTPUT_LIMIT`; nothing is accepted from a cut reply)
  even at 8192. Set, for
  example, `"max_output_tokens": 24000` in `config`, and raise `wall_s` if
  needed.
* **A request the provider rejects is stated, not hidden.** When the provider
  answers a candidate, Simplify, proof or rewrite request with HTTP 4xx/5xx,
  `report.md` gets a section "Assisted proposals: requests the provider rejected",
  `report.json` gets `assist_provider_rejections` (stage, HTTP status, the
  existing reason code `INFRA_SERVER_REJECT` and detail such as `API_HTTP_400`, and
  the first 200 characters of the provider's own message), and stderr gets one line
  per rejected request: `proposal request rejected by the provider (HTTP 400):
  <message>`. Only the provider's message is shown, never the key, a header or the
  request. The verdict, the accepted proposal and the exit code are unchanged by it.
  With `--bundle` the bundle's `report.md` and `report.json` carry the section and the field too.
  `autoeif execute` and `execute --rewrite` print the same stderr line, and the
  rewrite report names the refusal.
* **A proposal that was not accepted for its form is stated, not hidden.** A reply that is not
  exactly one JSON object is refused unchanged; a fence or text around the object is not
  repaired (the strict reading is the same for every proposal, and the prompts ask for the
  object alone). For each such attempt stderr gets one line,
  `proposal not accepted: MARKDOWN_FENCED_JSON (the reply is a JSON object inside a Markdown
  code fence; the reply must be the JSON object only)`, and `report.md` gets a section
  "Assisted proposals: not accepted" and `report.json` the key `assist_proposals_not_accepted`
  (stage, the existing failure category and detail code, the one-line meaning). The codes are
  `MARKDOWN_FENCED_JSON`, `JSON_EMBEDDED_IN_TEXT`, `PROPOSAL_NOT_JSON`, `PROPOSAL_BYTE_LIMIT`
  and the other `PROPOSAL_*` parse codes, and, for a reply whose JSON object was read but whose
  `candidate_ir` is not a closed raw replay record, `RAW_REPLAY_DECODE` (and its
  `CANDIDATE_IR_JSON_STRING`, `RAW_REPLAY_VERSION_TAG`, `RAW_REPLAY_ENVELOPE_MISSING`
  variants). For a JSON syntax error or a repeated key the line carries the parser's own short
  message (`PROPOSAL_NOT_JSON (the reply is not valid JSON: Extra data: line 1 column 1206
  (char 1205))`); a reply cut at the output limit is listed with its
  `INFRA_OUTPUT_LIMIT` code. A request that was not sent because its prompt exceeds
  `max_prompt_bytes` is listed the same way (`NOT_DISPATCHED_CAP`), as `request not sent:
  prompt N bytes exceeds max_prompt_bytes M`. Neither changes the verdict, the exit code or
  the accepted proposal.
* `out/assist-execution.json` records every attempt, its provider receipt and
  its checked outcome (the record `autoeif execute` prints);
  `out/assist-records.jsonl` gets one hashes-only assist record per proposal
  attempt. The ledger counts every call.
* When a proposal produced part of the reported result, `report.json`,
  `report.md` and (with `--bundle`) `manifest.json` carry the `assisted` /
  `provenance` / `refusal` block. Otherwise the verdict, the candidate and
  its SHA-256, the certificate and its SHA-256 and the exit code are those
  of `derive-report` without `--assist`, but the files are not byte-identical:
  under `--assist` the run goes through `execution.execute`, so `report.json`
  gains `route_plan` and, when a proof route applies, `proof_task` (the
  frozen task a proof proposal would be checked against), and the
  certificate is written under `<out-dir>/lean/deterministic/` instead of
  `<out-dir>/lean/`, which changes the artifact path in `report.json`
  (`formal_verification.artifact_path`), `report.md` and the "Generated
  artifact" line on stdout.
* `--assist` applies to scalar specifications. With `--no-formal` nothing can
  be certified, so no proposal is requested.
* `--simplify` (requires `--assist`): when the system's own result is
  certified, the proposer is asked for a shorter form of its candidate
  (slot 4, Simplify, above). `report.json` gains the `simplified`
  record. A shorter form that Lean certifies is shown in `report.md` after the
  result, under "Also certified: shorter form (proposed)", with its own hash
  and certificate. The result, its certificate and the exit code are those of
  the run without `--simplify`. With `--bundle` the bundle's `report.md` and
  `report.json` carry the same record and section, and `SHA256SUMS` covers them.

The same provider file works with `autoeif execute --mode deterministic-first
--provider-config FILE`.


## Out of scope

* **Proposals for DΨ.** This is the trust boundary.
* **A candidate when differentiation fails.** It cannot be certified, so it is
  never kept (see slot 3).
* **Keeping any proposal on numerical evidence alone.**
* **"Bring your own derivation".** It is not a mode of this system: the system
  never acts as a pure checker for a derivation written by an LLM. (`lean-assist` is not
  this: the candidate is the system's own, and the model writes a Lean statement and
  proof about it, reported apart from the system's result.)

Open items are listed in [limits and planned work](ROADMAP.md#llm-assistance).
