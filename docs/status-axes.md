# Status axes

A single verdict string cannot say both "this candidate survived every available
check" and "no compact statistical expression was recovered". Those
are different facts about different things, so the report keeps them on separate
axes. A candidate that could not be compressed is not a candidate found to be
wrong. One overall verdict is a function of the axes.

| Axis | Report field | Values | What it is about |
|---|---|---|---|
| **Numerical check** | `numerical_verification.status` | `PASS`, `FAIL`, `ERROR`, `UNSUPPORTED` (absent when skipped) | did the independent falsifiers try to refute the candidate, and did it survive |
| **Formal check** | `formal_verification.status` | `VERIFIED`, `PROOF_FAILED`, `UNAVAILABLE`, `REJECTED` (null when skipped or when no route applies) | did a proof route apply, and did the Lean kernel and the audit accept it |
| **Proof scope** | `proof_scope` | one value per link of the chain | which links from target to candidate are proved in Lean, declared, or computed by the compiler and checked numerically ([formal verification](formal-verification.md)) |
| **Representation** | `statistical_presentation.status` | `NAMED`, `REFOLDING_INCOMPLETE` | is the printed expression in a form a reader can recognise (reported for `expression` estimands) |
| **Output gate** | `candidate_withheld` | absent, or `WITHHELD` with `reason_codes` | was the candidate released at all |

The overall verdict (`Overall verdict` in the report, `verdict` in the JSON) is
computed from these axes. The representation axis is independent of the others:
if the refolder recovers a compact form, only that axis changes, because the
candidate is the same object and its numerical and formal statuses are
untouched. A published reference EIF is optional; users need not supply one or
predict the nuisance functions. A compact printed form is not evidence of
correctness, so `NAMED` never licenses a stronger claim on any other axis.

A run of the bundled `covariance` example with `--no-formal` therefore reports a
numerical `PASS`, no formal check and no proof scope, and the overall verdict is
`NUMERICALLY_VERIFIED_ONLY`: the candidate survived the independent falsifiers and
no certificate was requested.

## What the words mean

* `REFOLDING_INCOMPLETE`: the derivation is finished and the candidate is the
  object every other layer tested, but the refolder left it in an expanded form
  that could not be expressed through supported statistical quantities. It is a
  statement about printing, never about correctness.
* `NAMED`: a compact statistical expression was recovered, with definitions for
  its generated symbols. It can be meaningful without a published formula.
  Equality with any supplied reference is a separate question, answered only
  where an applicable comparison exists.
* A numerical `UNSUPPORTED` means the check does not apply to this input (for
  example the exact discrete layer on a law with no finite support); it is not a
  pass.

## The output gate

The scalar pipeline has an output gate. If a required check is incomplete or
refutes the candidate (the target evaluation hit a work or precision limit, the
numerical derivative check did not complete, a declared root's validity was not
established, or, on a restricted model, the candidate's membership in the
tangent space was not established and no closed-form projection applied), the
public candidate formula, LaTeX, canonical IR, executable replay and statistical
presentation are withheld. `candidate_withheld` records `WITHHELD`, the
machine-readable `reason_codes` (for example `TARGET_CHECK_INCOMPLETE`,
`NUMERICAL_UNSUPPORTED`, `TANGENT_ERROR`, `TARGET_UNDEFINED_AT_EVERY_LAW`,
`NUMERICAL_FAIL`, `CONTINUOUS_REFUTATION`, `TANGENT_NOT_RUN`,
`TANGENT_NOT_IN_TANGENT`, `PROJECTION_LAWS_VIOLATED`) and the candidate hash. The
checker diagnostics, compiled derivative and contract binding stay available.
`eif_established: false` is serialised on every run that releases no answer.

* A run whose checks are merely incomplete gets the one non-pass status
  `REQUIRED_CHECKS_INCOMPLETE` (CLI exit 24). It is not a refutation, a
  non-identification or a statement that no EIF exists.
  `INCONSISTENT_VERIFICATION_RESULTS` is reserved for contradictions between
  layers.
* A refuted candidate keeps its refutation verdict
  (`NUMERICAL_VERIFICATION_FAILED`, `CANDIDATE_NOT_EFFICIENT_FOR_MODEL`) and is
  withheld under it. The CLI exit is 21 for the first; the second has no exit of
  its own, so a withheld run reports 24.
* A target work or precision limit is recorded as `incomplete_check`. It is never
  treated as a structurally inapplicable discrete check that another layer's
  `PASS` could complete.
* On a restricted model whose membership check could not complete (including
  when any reference law was skipped, which makes membership `NOT_CHECKED`), the
  closed-form projection onto the tangent space is applied when one exists; it is
  idempotent, so an already-efficient candidate is unchanged. The projected
  candidate is released only when its own membership check then completes
  (`IN_TANGENT`) and the numerical checks pass. Otherwise it is withheld too, and
  `candidate_withheld.projection_applied` records that a projection was computed.
* Numerically verified results are available without Lean: the lack of a proof
  alone never withholds an answer.
* A restricted model with no finite law, such as the Cox model
  `cox_ph_score_operator` (its tangent reports `finite_law_unavailable`), cannot
  complete the finite-law membership check (`TANGENT_NOT_CHECKED`). Its candidate
  is released only with a bound Lean certificate that proves membership
  (`proof_scope.candidate_membership == "PROVED"`); on a host without Lean it is
  withheld even when the continuous model-score check passes.

A withheld run publishes no other view of the candidate either. The compiled
derivative and the dependency contract keep their hashes but not their
expressions or replays (on a nonparametric model the derivative is the formula).
The formal record keeps status, flags and `certificate_sha256` but not the
artifact path or compiler output. Open conditions derived from the candidate are
redacted, no proof task is kept, and no candidate-proposal task, which would
carry the retained derivative to a provider, is offered. A user-submitted
candidate therefore cannot be checked against a withheld baseline.

A Lean certificate is generated in a private directory and copied into the run's
`artifact_dir` only when the candidate is released; for a withheld run it is
deleted and only `certificate_sha256` remains. Route hypotheses stated on the
candidate ("For this estimand h(O) = ...") are replaced by one `[withheld: ...]`
line, the formal `expected_type` is redacted, `result.projection` is a view
without IR (`available` says whether a closed form existed), guard details that
could quote exception text are reduced to event names, and a candidate that never
reached the gate (an early return) is withheld with `NUMERICAL_NOT_RUN`. A Lean
pass whose numerical check did not complete (an `ERROR`, an uncorroborated
structural decline, a target shortfall) is `REQUIRED_CHECKS_INCOMPLETE`, not
`INCONSISTENT_VERIFICATION_RESULTS`. The private withheld state lives in a
registry keyed by the result object, so it is absent from `vars()`, copies and
pickles. A `predictable_functional` `FAIL` also withholds the target actions
(composed and per basis direction), which together with the published Gram and
scores would rebuild the candidate.

A matrix component whose candidate is withheld, refuted or incomplete alike,
publishes no candidate values, formulas or coefficients anywhere. The joint check
still runs on the original private candidates and keeps its `FAIL` or incomplete
verdict; its status, failure messages, reason codes and hashes stay, but the
joint rows' candidate values, means, covariances, score pairings and
per-direction errors are `[withheld]`. A withheld child cannot produce an
accepted matrix result and a refuted one still fails the joint check. The private
input is not a public candidate: it is a private attribute, not a dataclass
field, and is dropped on pickling. A withheld candidate has no public replay
payload; re-run from the original request after fixing the cause. The gate does
not extend the mathematical scope, prove optional assumptions or repair the
solver's resource limits.

## Claim discipline

Numerical agreement on finite laws is not a symbolic proof of equivalence to a
published form, and no amount of it becomes one. Some derivations, such as
stochastic interventional mediation, the incremental propensity-score
intervention and the two-stage sequential intervention, pass the independent
checks exactly, but the printed form is tens of thousands of characters long and
there is no machine-comparable transcription of the published compact form to
compare against.
