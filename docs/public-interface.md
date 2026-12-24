# Public interface contract

This page lists what AutoEIF promises to keep stable while the project is
Beta (see [versioning](versioning.md)). An incompatible change to anything on
this page is a breaking change in the sense of the versioning policy: it is
deprecated first and recorded under "Breaking changes" in the changelog.
Everything not listed here is internal and may change without notice.

The machine-checkable part of this page (the exit-code tables, the format
versions, the bundle manifest fields, every top-level CLI subcommand with its
options (the options of the `proof-task` subcommands are listed in §1 but not
pinned), and `autoeif.__all__`) is pinned by `tests/test_public_interface_contract.py`
against `tests/fixtures/public_interface_snapshot.json`. When that test fails,
the public interface changed. If the change is intended, regenerate the snapshot
and record the change in `CHANGELOG.md`:

```sh
AUTOEIF_UPDATE_INTERFACE_SNAPSHOT=1 python -m pytest tests/test_public_interface_contract.py
```

## 1. Command line

The `autoeif` command (entry point `autoeif.cli:main`, parser
`autoeif.cli.build_parser`). Stable are the subcommand names, the option names
below, their meaning, and the exit codes in section 5. The wording of `--help`
text and of messages on standard error is not part of the contract.

| subcommand | options |
|---|---|
| `derive-report` | `--spec`, `--spec-json`, `--out-dir`, `--gaussian-point`, `--format`, `--no-formal`, `--pdf`, `--theorem`, `--bundle`, `--require-end-to-end`, `--accept-in-model-path-class`, `--prove-target-derivative`, `--no-prove-target-derivative`, `--target-derivative-proof`, `--target-derivative-proof-assist`, `--max-proof-rounds`, `--proof-loop-wall-s`, `--ask`, `--assist`, `--assist-provider-config`, `--simplify`, `--max-proposals`, and the natural-language options `--provider`, `--model`, `--api-key`, `--base-url`, `--api-key-file`, `--max-repairs`, `--prompt-version`, `--print-prompt`, `--response-file`, `--yes`, `--audit-provider`, `--audit-model`, `--audit-api-key`, `--audit-base-url`, `--audit-response-file`, `--accept-semantic-risk` |
| `demo` | `--example`, `--out-dir`, `--no-formal` |
| `list` | none |
| `explain-input` | `--kind`, `--grammar` |
| `explain-spec` | the positional `spec.json`, `--spec`, `--spec-json` |
| `translate` | `--text`, `--text-file`, `--kind`, `--out`, and the natural-language options listed for `derive-report` |
| `serve` | `--host`, `--port`, `--out-dir`, `--open` |
| `fixed-time-interval` | `--spec`, `--trajectory`, `--alpha`, `--max-leaves` |
| `replay-fixed-time-interval` | `--report`, `--max-leaves` |
| `solve`, `replay-solve` | `--request`, `--out-dir`, `--output`, `--no-formal` |
| `execute` | `--spec`, `--mode`, `--provider-config`, `--out-dir`, `--output`, `--candidate-proposal`, `--proof-proposal`, `--max-proposals`, `--no-formal`, `--rewrite`, `--confirmed-spec`, `--simplify`, `--prove-target-derivative`, `--no-prove-target-derivative`, `--target-derivative-proof`, `--target-derivative-proof-assist`, `--max-proof-rounds`, `--proof-loop-wall-s` |
| `execute-request` | as `execute` without `--rewrite`, `--confirmed-spec`, `--target-derivative-proof`, `--target-derivative-proof-assist`, `--max-proof-rounds` and `--proof-loop-wall-s`, with `--request` in place of `--spec`; it has `--simplify`, `--prove-target-derivative` and `--no-prove-target-derivative` |
| `proof-task` | `emit` (`--spec`, `--out-dir`), `splice` (`--task`, `--region`, `--out`) and `check` (`--task`, `--proof`, `--spec`, `--lint`, `--json`, `--timeout`): writes the frozen target-derivative theorem for a typed kind and checks a proposed proof of it; exit codes of `check` in the command's help (`0` accepted, `1` not accepted, `2` usage or unreadable task, `3` nothing decided, `4` lint passed) |
| `lean-assist` | `--spec`, `--spec-json`, `--provider-config`, `--out-dir`, `--confirm-statement`, `--yes`, `--max-rounds`, `--max-output-tokens`, `--statement-effort`, `--proof-effort`, `--proof-wall-s`, `--timeout`, `--bundle`, `--statement-only`, `--statement-candidates`, `--attempts`, `--stall-rounds`, `--deferral-rounds`, `--false-rounds`, `--max-cost-usd`: a model writes the Lean statement and proof for a nonparametric problem without a system proof route; an LLM-assisted result, never `FORMALLY_VERIFIED`. Its own exit codes (`0`, `2`, `3`, `10`, `12`, `13`, `15`, `20`, `21`) are documented in `docs/getting-started.md` and the command's help; no other command's table changes |
| `interpret` | `--text`, `--confirmed-spec`, `--mode`, `--provider-config`, `--out-dir`, `--output`, `--yes`, `--accept-semantic-risk`, `--api-key-file`, `--max-repairs`, `--prompt-version` |

The subcommands are defined in `src/autoeif/cli.py` and, for `solve`,
`replay-solve`, `execute`, `execute-request` and `interpret`, in
`src/autoeif/execution_cli.py`; `proof-task` in `src/autoeif/proof_task/cli.py`
and `lean-assist` in `src/autoeif/lean_assist/cli.py`.

## 2. Python entry points

* Every name in `autoeif.__all__` (the DSL, `derive`, `derive_report`,
  `EIFResult`, the tangent-space classes, the inference helpers `cross_fit`,
  `point_estimate`, `confidence_interval`, `bootstrap_ci`, the MDP models, and
  `__version__`). The test pins the list.
* The modules documented in the [API reference](api/index.md):
  `autoeif.dsl`, `autoeif.result`, `autoeif.identities` (with its submodules
  `cox`, `score`, `generic`, `expectation_recognition`), `autoeif.tangent` and
  `autoeif.inference`, as far as their documented functions and classes go.
* The end-to-end entry points documented in
  [getting started](getting-started.md#using-it-as-a-library) and
  [public requests](system-generality/public-requests.md):
  `autoeif.pipeline.run`, `autoeif.pipeline.Verdict`,
  `autoeif.spec.ProblemSpec` (`from_dict`, `validate`),
  `autoeif.system_request.solve_request` and `replay_request`,
  `autoeif.request_execution.execute_request`, and
  `autoeif.bundle.write_bundle`.

The page [`autoeif._pipeline` (internals)](api/pipeline.md) is documented for
readers of the engine and is **not** part of this contract.

## 3. Data formats and their version fields

| format | where it is defined | version field |
|---|---|---|
| typed problem spec (`derive-report --spec`, `ProblemSpec.from_dict`) | `src/autoeif/spec.py`; shapes printed by `autoeif explain-input --grammar` | optional top-level `"spec_version": 1` (`autoeif.spec.SPEC_VERSION`); absent means 1, any other value is refused as invalid input (exit 2). The `gaussian_fixed_rank` model block carries its own `"version": 1`. Optional fields that need no version change (absent means the default behaviour): `estimand.scale` (`"hazard_ratio"` or `"log"`, for the Cox score-root target) and the declared supports `treatment_levels` and `indicator_levels` |
| typed system request (`solve --request`) | `src/autoeif/system_request.py` | `"version": 1` (required) |
| system request report (`solve`, `replay-solve`) | `src/autoeif/system_request.py` | `"schema": "autoeif_system_request_report_v1"` |
| execution record (`execute`) | `src/autoeif/execution.py` | `"schema": "autoeif_execution_v1"` |
| request execution record (`execute-request`) | `src/autoeif/request_execution.py` | `"schema": "autoeif_request_execution_v1"` |
| fixed-time interval record | `src/autoeif/sampling_fixed_time.py` | `"version": 1` |
| DSL derivation report (`autoeif.derive_report`) | `src/autoeif/dsl_report.py` | `"schema": "autoeif.dsl_derivation_report.v1"` |
| `derive-report` JSON report (`--format json`, `report.json`) | `autoeif.report.to_json` | `"report_schema_version": 1` (`autoeif.report.REPORT_SCHEMA_VERSION`), always present; `proof_scope.contract_version` in addition when a certificate exists |
| proof scope | `src/autoeif/formal/scope.py` | `contract_version` = `SCOPE_CONTRACT_VERSION` (3) |
| proof bundle (`manifest.json`) | `autoeif.bundle.BundleManifest` | `"bundle_layout_version": 1` (`autoeif.bundle.BUNDLE_LAYOUT_VERSION`) for the file set and manifest fields; absent means 1. `scope_contract_version` (3) for the proof-scope vocabulary |

A `discrete` entry of `model.structured_assumptions` is consumed only by the
`expression` estimand. For the named kinds `mar_mean`, `ate`, `potential_outcome_mean`,
`incremental_propensity_mean`, `incremental_propensity_longitudinal`,
`modified_treatment_policy_longitudinal`, `cox_ph_score_operator`,
`stochastic_mediation_tilt` and `transported_mediation` it is accepted but dropped from the
typed problem (so from `source_spec` and every hash), and the report's `warnings` gain
`structured assumption discrete(<coord>) has no effect for estimand kind <kind> and was
ignored`. The dropped declaration has no effect on the typed problem; the result equals that of
the spec without it. A discrete `time` coordinate of `cox_ph_score_operator`, and every other
named kind, is refused (exit 2).

Readers check these versions rather than guess. `ProblemSpec.from_dict`
refuses a `spec_version` other than 1. `verify_bundle.sh` refuses a
`bundle_layout_version` other than 1 (exit 1) and reads a manifest without the
field as layout 1. A proof scope written
under a different contract version is not reinterpreted: `ProofScope.from_dict`
raises, and `verify_bundle.sh` prints the values verbatim and does not
interpret them.

## 4. Proof bundles

A bundle is the directory written by `autoeif derive-report --bundle`
(`autoeif.bundle.write_bundle`). Stable are the file names listed in
[proof bundles](proof-bundles.md#contents), the fields of `manifest.json`
(the fields of `BundleManifest`, pinned by the test), the `SHA256SUMS` format
(`sha256sum -c`), and the behaviour of `verify_bundle.sh`. `autoeif lean-assist
--bundle` writes a bundle in the same layout (manifest `bundle_kind`
`llm_lean_assist`; see [proof bundles](proof-bundles.md#bundles-of-lean-assist)),
re-checked by the same script with the same exit codes:

```sh
bash verify_bundle.sh <bundle-dir>
```

| exit | meaning |
|---|---|
| `0` | the kernel re-accepted the certificate |
| `1` | a check failed (hashes, compilation, axioms, or a forbidden token), including a refused uncontained compile and a `bundle_layout_version` the script does not read |
| `2` | usage error |
| `3` | prerequisites missing (no pinned `lean`, no olean search path, no `AuditDriver.lean` in the bundle, or no theorem named in the manifest); a failure, not a skip |
| `4` | the bundle ships no certificate, so there is no formal claim to re-check |

The script reads bundle layout version 1 (`BUNDLE_LAYOUT_UNDERSTOOD`) and
interprets proof-scope contract version 3 (`SCOPE_CONTRACT_UNDERSTOOD`), both in
`scripts/verify_bundle.sh`. The environment
variables it reads (`LEAN_PATH`, `AUTOEIF_LEAN_BIN`, `AUTOEIF_LEAN_PREBUILT`,
`AUTOEIF_LEAN_LOCAL_BUILD`, `AUTOEIF_STATLEAN_SRC`, `AUTOEIF_ALLOW_UNCONTAINED`,
and the test switch `AUTOEIF_DISABLE_CONTAINMENT`)
are documented in [proof bundles](proof-bundles.md#re-checking) and
[reproduction](reproduction.md).

## 5. Verdicts and exit codes

The verdict names are the string constants of `autoeif.pipeline.Verdict`:
`FORMALLY_VERIFIED`, `NUMERICALLY_VERIFIED_ONLY`, `FORMAL_VERIFICATION_UNSUPPORTED`,
`FORMAL_VERIFICATION_NOT_COMPLETED`, `FORMAL_PROOF_FAILED`,
`NUMERICAL_VERIFICATION_FAILED`, `DERIVATION_FAILED`,
`CANDIDATE_NOT_EFFICIENT_FOR_MODEL`, `INCONSISTENT_VERIFICATION_RESULTS`,
`REQUIRED_CHECKS_INCOMPLETE`, `NOT_IDENTIFIED`, `WITNESS_REPLAY_FAILED`.

The single source of truth for the `derive-report` exit codes is
`src/autoeif/cli.py`: the table `_EXIT`, the tables `_EXIT_GUARDED` and
`_EXIT_ADJUDICATED`, the named codes beside them (12, 13, 14, 23, 24, 31), exit 15
(`autoeif.formal.requirement.EXIT_LEAN_REQUIRED`), and
the withheld-candidate rule `_withheld_exit` (a run that released no candidate
never exits below 20). The adjudicated codes come from
`autoeif.adjudication.EXIT_CODES`. The full table with meanings is in
[getting started](getting-started.md#reading-a-report); the bands are

| exit | band |
|---|---|
| `0` | complete |
| `2` | usage error, or invalid or unsupported input |
| `3` | a translated reading (`--ask`, or a translated spec with its semantic audit) was not accepted; nothing was derived |
| `10`–`19` | incomplete, nothing failed (`15`: Lean was not found and `--no-formal` was not given; nothing was run) |
| `20`–`29` | refuted, rejected, or asked for and not delivered |
| `30`–`39` | the system contradicted itself; do not use the result |
| `40`–`49` | a verdict about the target, decided before any candidate existed |

`solve` and `replay-solve` map their record `status` onto the same codes
(`execution_cli._SYSTEM_STATUS_EXIT`, default `20`). `execute`, `execute-request`
(scalar family) and a confirmed `interpret` run map the verdict of the selected
result onto the `derive-report` table (`execution_cli._execution_exit`; a
rejected user submission takes that submission's code); a provider that could
not be run exits `14`, invalid input `2`. The native families of
`execute-request` map their status as `solve` does (`CONDITIONAL_CERTIFICATE`
`12`, `NUMERICALLY_VERIFIED_ONLY` `10`, `UNSUPPORTED` `11`, otherwise `20`), and
an unconfirmed `interpret` translation exits `11` (`14` on an infrastructure
failure). `fixed-time-interval` and
`replay-fixed-time-interval` exit `0` (calculation and serialization completed,
not a verification), `2` (invalid input or I/O) or `14` (resource limit).

## 6. Report fields

Of the `derive-report` JSON report, the fields named in the documentation are
stable: `report_schema_version`, `verdict`, `estimand`, `model`, `assumptions`, `candidate` (with
`sympy`, `latex`, `canonical_ir`, `sha256`), `candidate_withheld` (with
`status`, `reason_codes`, `candidate_sha256`), `numerical_verification`,
`numerical_verification_continuous`, `formal_verification`,
`formal_not_completed_reason`, and `proof_scope` (with `contract_version` and
the scope dimensions, including `certified_eif_relative_to_compiled_derivative`).
Additive fields, so a reader must tolerate their absence: `next_steps` (always present in `report.json`; `situation`, `facts`, `options` with the command and what the model can and cannot do for each, and `none_apply_reason`; see [What you can do next](llm-assistance.md#what-you-can-do-next)), and, present only when they apply, `formal_unsupported_code` (a bounded slug beside `formal_unsupported_reason`), and the binding record `retained_derivative_binding` with its `reason_code` when a binding is refused. With `--assist` or `--simplify`, an assisted `report.json` also carries the top-level block `assisted`, `provenance` (`problem`, `candidate`, `proof_body`) and `refusal` (`module`, `reason_code`, `detail`; `reason_code` is a bounded slug); an unassisted report is byte-identical to one without these fields. The same `refusal` record and an assist record are attached to the `execute` envelope. `--prove-target-derivative` (`derive-report`, `execute`, `execute-request`; on by default, with the off switch `--no-prove-target-derivative`; the option is a boolean pair, so the parsed value is `None` when neither is given) asks for a second, stronger certificate and adds the record `target_derivative_request` (`status` `OBTAINED` or `NOT_OBTAINED`, with a reason) whenever the request was made, including the implicit default request; where the request cannot be served the verdict, certificate and exit code are those of a run without it, and with `--no-prove-target-derivative` there is no such record and the output is the default certificate alone. The default is not applied (no record, no usage error) on a `--no-formal` run or in the combinations where the explicit flag is a usage error. In Python `pipeline.run`, `execute` and `execute_request` keep their defaults (`prove_target_derivative` and `request_target_derivative` are `False`). `--require-end-to-end` accepts `functional_derivative_lean = PROVED_DECLARED_MODEL` or, with the statement bound on the full nonparametric tangent space, `PROVED_BOUNDED_SCORE_PATH_CLASS` (an additive scope value; exit 23 otherwise). `--target-derivative-proof-assist` (with `--assist` and `--assist-provider-config`; `--max-proof-rounds`, 1 to 20, default 6, and `--proof-loop-wall-s`, default 7200, bound it) asks the provider, round after round, for the proof of the frozen theorem of `autoeif proof-task emit` and accepts it only on a Lean pass of the `proof-task check` gate; otherwise the result is unchanged and carries one line naming the provider and the reason; it cannot be combined with `--prove-target-derivative` or `--target-derivative-proof`. The additive scope value `PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL` (a user- or LLM-supplied proof of the frozen target-derivative theorem, `execute --target-derivative-proof`, for a restricted model) is accepted by the gate only with `--accept-in-model-path-class`, because maximality of that path class is not proved; the gate is not relaxed by `--prove-target-derivative`. Adding such fields is not a breaking change and does not change `report_schema_version`; removing or retyping one is.
Of the `solve` report, the fields listed in
[public requests](system-generality/public-requests.md#report-and-formal-scope)
are stable. Other keys are informational and may change.

## Internal

Everything else is internal, in particular: modules and names beginning with an
underscore (including `autoeif._pipeline`), undocumented helpers in public
modules, the Lean generation and runner internals under `autoeif.formal`, the
test harness and its fixtures, `scripts/` other than
`verify_bundle.sh` and `setup_lean.sh`, the benchmark and literature runners
(`benchmarks/`, `tools/`), the web interface's HTTP routes, and the wording of
human-readable reports and messages.
