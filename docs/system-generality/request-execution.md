# Executing typed public requests

`autoeif.request_execution.execute_request(request, artifact_dir, ...)` runs the
same strict version-1 `scalar`, `lowrank_gaussian` and `predictable_functional`
envelopes as `solve_request` ([public requests](public-requests.md)), and
optionally lets a provider propose a proof. It snapshots the exact request and
its canonical hash. Natural-language translation for these families is outside
this interface.

```python
from autoeif.request_execution import execute_request

report = execute_request(request, "artifacts", mode="deterministic-only")
```

From the command line:

```sh
autoeif execute-request --request REQUEST.json --out-dir artifacts \
    --mode deterministic-only --output execute.json
```

`--no-formal` skips Lean; `--mode`, `--provider-config`, `--proof-proposal`,
`--candidate-proposal`, `--max-proposals`, `--simplify` and
`--prove-target-derivative` / `--no-prove-target-derivative` are described by
`autoeif execute-request --help` (`--max-proposals` accepts 0..2 here).

## What a run returns

A scalar request runs the scalar executor on the frozen `ProblemSpec`. A native
Gaussian or predictable request runs `solve_request` first. The returned
`result` is that deterministic report, unmodified. `selection` identifies either
the deterministic result or a separately checked proof attempt. A
numerical-only result stays numerical-only when formal checking is skipped or
unavailable. Every native certificate is conditional on the declared common
score tangent and the actual coordinate covariance; the run adds no claim about
the compiled dependencies, the full model tangent, sequential asymptotic
efficiency or confidence-interval validity.

## Providers and modes

A provider is the Codex or Claude subscription CLI (`codex_subscription`,
`claude_subscription`), a local Llama server (`local_llama`), the Anthropic
Messages API (`anthropic_messages_api`) or any OpenAI-compatible
chat-completions API (`openai_compatible_api`). The two API kinds take an
`https://` `api_base_url` (plain `http` only to a literal loopback address) and
an `api_key_env` or `api_key_file` naming where the key is read at request time;
the key is never recorded. A provider only proposes; it never decides
acceptance.

* `deterministic-only` makes no provider call and rejects an attached provider.
* `deterministic-first` requires an explicit provider. An accepted
  deterministic certificate prevents provider calls, except a `--simplify`
  request for a shorter form of the certified candidate. A fallback is eligible only
  after an actual deterministic `PROOF_FAILED` receipt. Environment failures and
  rejected binding, statement, pin, containment or axiom gates cannot be
  repaired by requesting another proof body.
* `candidate-proposal-track` is described [below](#candidate-proposal-track).

## Proof tasks and proposals

Before a provider request, the native evidence is regenerated from the original
request's source, law or model, and point, and compared in full with the
deterministic evidence. A coherent report for another target, model, point,
population or assignment design is rejected before a task is created.

The finite-score adapter replays and freezes the candidate, the independently
retained derivative, the `ProofTask`, the expected statement, the binding
declarations, the assumptions and the prelude pins in `frozen-task.json`. The
task is returned as `frozen_task`, also after a deterministic-only run with
formal checking enabled, so a user can submit a proof against that exact task
hash. A proposal has exactly the fields `task_sha256` and `proof_body`, and only
the headline proof body may change. `ProofTask.apply` and the contained checker,
with all external gates, decide acceptance.

At most two native proof attempts are made, shared between the explicit user
proof and provider attempts; `max_proposals` can lower the budget. A provider
transport failure keeps the deterministic baseline and is recorded as `NOT_RUN`.
`provider_calls` counts calls that return a provider reply; a preflight, budget
or transport error leaves the attempted row and counts zero replies. The
provider ledger is authoritative for actual transport invocations. Provider
replies, prompt hashes, submitted proposals, formal receipts and execution
records are kept separate; they are reproducibility evidence, not independent
approval or authentication of earlier certificates.

An internal adapter key or index failure is a separate `INFRASTRUCTURE_FAILURE`
attempt. It keeps the numerical baseline and is neither a mathematical
unsupported claim nor a certificate.

An explicit user submission receives `requested_proposal_accepted`. A rejected
submission changes the outer status to a user-proposal rejection (no
certificate); `selection` still preserves an accepted baseline. Replacing the
candidate of a native matrix or predictable request is `UNSUPPORTED`, because
the interface has no independent checker for a changed candidate.

## Candidate-proposal track

The `candidate-proposal-track` mode measures one question: given a fixed source
and model and an independently retained derivative, can a provider propose a
correct candidate that passes the independent checks and any applicable Lean
certification? It is a measurement protocol, not a fallback. Nothing from the
track enters production acceptance: the proposal is never assigned to the
selected result, is never a user submission, and never changes `status`,
`selection`, `requested_proposal_accepted` or the CLI exit code.

The mode is available as `execute(spec, mode="candidate-proposal-track",
provider=...)`, as `execute_request(..., mode="candidate-proposal-track")`, and
as `autoeif execute --mode candidate-proposal-track --provider-config CONFIG`
or `autoeif execute-request` with the same options. A provider is required.

1. The deterministic baseline runs first, exactly as in `deterministic-only`,
   including the deterministic proof bodies and any explicit user submissions.
   Its report, status and exit code are the answer.
2. Whether or not the baseline is certified, the frozen task is
   `candidate_task(baseline)` with `candidate_ir` withheld
   (`blind_candidate_task`). `task_sha256` covers only the source and the
   retained derivative, so withholding the candidate leaves it unchanged.
3. Exactly one `candidate_ir` proposal is requested per item (`max_proposals`
   does not apply). The reply is parsed by the closed JSON contract, bound to
   `task_sha256`, and decoded by the adapter's transport-checksum path.
4. The decoded node runs through `run(spec, candidate_override=node, ...)`: the
   numerical and tangent checks against the retained derivative, plus the formal
   route when formal checking is enabled. The outcome is a separate
   `track_candidate` attempt with `production_acceptance: false`.

An item is eligible when its scalar baseline has an independently retained
derivative and a closed raw replay encoding. Named nuisances and marginal
densities in the retained derivative are encoded as references to the task's
`registered_functions` table (schema `autoeif_candidate_task_v2`, record version
3; see [security and trust](../security-and-trust.md#input-safety)). Otherwise
the track reports `NOT_ELIGIBLE` with `NO_RETAINED_DERIVATIVE` or
`NO_CLOSED_RAW_REPLAY_ENCODING`. Native `lowrank_gaussian` and
`predictable_functional` requests have no independently bound candidate
interface: they run the deterministic-only flow and record
`NATIVE_CANDIDATE_INTERFACE_UNSUPPORTED` without calling the provider. Skipping
formal checking keeps an item eligible (the numerical check still runs), but no
track result can then be certified.

The `candidate_proposal_track` record, also present on the envelope, carries:

* the baseline verdict and certification;
* `proposal_status`: `NOT_ELIGIBLE`, `NOT_RUN` (request refused or not
  dispatched), `PROVIDER_FAILED` (a receipt without a proposal), `MALFORMED`,
  `BINDING_ERROR`, `CHECK_INCOMPLETE` or `CHECKED`;
* the checked verdict; `independently_verified` (checked verdict
  `NUMERICALLY_VERIFIED_ONLY` or `FORMALLY_VERIFIED`); `checked_certified`;
* `certification_basis`, `tangent_connection` and `certification_scope`
  (`FULL` for a proved or structural tangent connection, `CONDITIONAL`
  otherwise, for example a declared tangent space);
* `reproduced_deterministic_candidate` (the proposal's canonical IR hash equals
  the deterministic candidate's) and `alternative_verified_candidate` (a
  different hash that still verified);
* `numeric_check` with the numerical and tangent statuses; no separate
  numerical-witness harness is exposed, so `numerical_witness.status` is
  `NOT_EXPOSED`;
* the `failure_category` fields, `provider_calls`, and the provider receipt
  without its reply text (latency, usage, requested and resolved model).

The track's own `requested_proposal_accepted` is always `false`; the top-level
value is that of `deterministic-only` (`null` unless an explicit user proposal
was submitted).

### Call budget

The track makes one call per eligible item per trial. Set the provider
configuration's `max_calls` to `eligible items x trials` on a fresh ledger (the
per-ledger maximum is 100; split trials across ledgers beyond that), and set
`max_retries: 0`, because every retry reserves a ledger attempt. The ledger cap
is authoritative: once it refuses, the remaining eligible items are recorded
`NOT_RUN` with `NOT_DISPATCHED_CAP`. Only request inputs are used; no reference
answer is read into a prompt or sent.
