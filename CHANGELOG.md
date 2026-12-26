# Changelog

All notable changes to `autoeif` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
See `docs/versioning.md` for what is and is not part of the public interface.

## [Unreleased]

- **Partially linear coefficient.** `autoeif translate` now writes E[Cov(X, Y | Z)] / E[Var(X | Z)] on a nonparametric
  model as an `expression` program, which ends in `NUMERICALLY_VERIFIED_ONLY`; `docs/causal-examples.md` has the
  specification. The translation prompt is `v8`, and `v7` stays selectable with `--prompt-version`. The partially linear
  model as a restriction on `P` is still out of scope.
- **`EIFResult.evaluate`.** An EIF that keeps several expectations, such as that of E[(Y - E[Y|Z])(X - E[X|Z])], got `psi_plug` in place
  of each of them, which gave wrong values. Each one is now its average over the rows of the data. A conditional mean without a name is
  an error that says so.
- **Assumptions in the report.** With the end-to-end certificate, the report of the ATE also listed two hypotheses that only the core
  certificate has: X takes the values 0 and 1, and the two propensities add up to 1. Each certificate now states its own.
- **Lean on macOS.** `scripts/setup_lean.sh` installs the pinned Lean environment on macOS, and every Lean run there is inside a
  `sandbox-exec` profile with the limits that bubblewrap gives on Linux. `scripts/bootstrap.sh` and `scripts/verify_bundle.sh` run with
  the bash and the tools that macOS ships.

### Breaking changes

- **Estimation helpers removed.** `confidence_interval`, `bootstrap_ci`, `point_estimate` and `cross_fit`, also as methods of `EIFResult`,
  are gone, and so is the module `autoeif.inference`: the package ends at the influence function. `evaluate` and `to_python` stay, and
  so does the `estimator.py` in a proof bundle.

## [0.5.1-beta] - 2026-12-23

First public release (package version `0.5.1`).

### Requirements

- **Lean is a required dependency, like Python.** A normal run (`derive-report`, `demo`, `solve`, `execute`,
  `execute-request`, a run started from `serve`, and the Python API `autoeif.pipeline.run`) needs the pinned Lean
  toolchain and StatLean. Without them a command stops with exit status **15** (the web interface shows the same
  error, and `pipeline.run` raises `LeanNotFoundError`) and names the fix (`bash scripts/setup_lean.sh <dir>`, then
  `source <dir>/env.sh`); it does not fall back to `NUMERICALLY_VERIFIED_ONLY`. Only an explicit `--no-formal`
  (Python: `skip_formal=True`) runs without Lean; it exits 10 and its report states that no certificate was produced.

### What it derives

- From a typed JSON specification or the Python DSL, AutoEIF derives a candidate efficient influence function (EIF)
  by symbolic Gateaux / point-mass differentiation with refolding: 30 estimand kinds (moments and smooth functions of
  them, iterated means, the g-formula / AIPW family, estimating-equation estimands, modified treatment policies,
  mediation, longitudinal and off-policy-value targets) on 7 model kinds (nonparametric, score-span, factorized, Cox
  proportional hazards, Gaussian fixed rank, two MDP kinds). Unsupported inputs are rejected with a reason (exit 2); a
  target that is not identified gives no candidate (exit 40).

### Verification

- **Two numerical layers:** exact on finite discrete laws, and density paths for continuous models.
- **Lean certificate.** Where an encoded proof route applies, a generated Lean 4 certificate is checked against a
  pinned StatLean, with an axiom audit (no `sorryAx`).
- **Fail-closed gate.** A check that did not complete is never reported as a pass; the candidate is withheld (exit 24).
- **End-to-end target-derivative certificate, on by default.** `derive-report`, `execute` and `execute-request`
  request, with fallback, a joined Lean theorem that certifies the candidate and proves that the target has that
  derivative along bounded-score affine paths. `--no-prove-target-derivative` switches the request off. Where it
  cannot be served, the ordinary result is reported unchanged and the report records "requested, NOT obtained" with
  the reason; with `--no-formal` the default request does not apply and the report says nothing about it.
- **Proof tasks.** `autoeif proof-task emit | splice | check` writes a frozen Lean statement for four typed kinds so
  that an external prover (or an LLM) supplies the proof; the Lean kernel is the only gate.
- **Affine-path chain library.** `lean/proofs/AffinePathChain.lean` holds 77 proved lemmas and one definition (`expectileScore`) for differentiating
  functionals of integrals along the bounded affine score paths of the frozen prelude: integrals, set integrals and masses,
  a chain rule over finitely many integrals, ratios, products, finite sums over the cells of a discrete covariate, and the
  expectile root; `lean-assist` inlines it, pinned by its SHA-256, after the prelude.
- **Proof bundles.** `--bundle` writes a self-contained bundle that `scripts/verify_bundle.sh` re-checks with only
  `lean` and the pinned StatLean.

### Reports, exit codes and system requests

- Markdown and JSON reports; each verdict maps to a documented exit code (see the README and
  `docs/getting-started.md`). `solve` and `execute-request` serve declared-tangent and adaptive-experiment requests,
  reported as conditional certificates relative to the declared tangent space.
- A report whose verdict is `NUMERICALLY_VERIFIED_ONLY`, `FORMAL_VERIFICATION_UNSUPPORTED`, `FORMAL_PROOF_FAILED`, `DERIVATION_FAILED`
  or `REQUIRED_CHECKS_INCOMPLETE`, and a certified one that can be shortened, ends with **Options with LLM assistance (off by
  default)**, and `report.json` carries it as `next_steps`: only the opt-in commands that apply to that result (rewrite, proposals, `lean-assist`, `--simplify`, a new
  reading of English text), each with a copyable command and what the model can and cannot do. Nothing in it contacts a model.

### Optional LLM assistance

- A positive result has one of three trust levels (`docs/trust-model.md`, "Trust levels of a positive result"):
  deterministic; assisted candidate or proof (AutoEIF generates the Lean statement, a model writes the candidate formula, slots 3-4,
  or the proof body, slots 5-6, the same runner checks it, and the result is `FORMALLY_VERIFIED` for the system's statement); and
  LLM-assisted statement and proof (`lean-assist`, never `FORMALLY_VERIFIED`). No model decides acceptance in any level; in the
  third the person confirms what is being proved.
- A model can help in six ways, one at a time and only if you turn it on: translate a description, rewrite a refused
  problem, propose a candidate, propose a shorter form of a certified result, propose a Lean proof body, and prove the
  target-derivative theorem of a proof task. A proposal is untrusted: it is kept only if it ends in a Lean
  certificate, and dependent results are labelled as such. No LLM is in the acceptance path. `autoeif translate` (also
  `derive-report --ask`, `interpret`) turns a plain-language description into a typed spec that you confirm.
- `autoeif lean-assist` (a seventh slot, separate from the rule above): a model writes the Lean statement that the system's
  candidate is the EIF of a nonparametric problem it has no proof route for, you confirm the statement, and the model
  proves it, with the chain library above in the statement file. The Lean kernel checks the proof; the result is an
  LLM-assisted result of AutoEIF, labelled as model-written and person-confirmed, never reported as `FORMALLY_VERIFIED`
  (`report.json` has `result_kind: "llm_assisted"`, `statement_authorship` and `statement_confirmed_by`), and it leaves the
  system's own verdict unchanged. It orders the lemmas by what they
  mention, stops with a reason code when the loop is stalled, can run several independent attempts, show several statement
  candidates or stop at the statement, and reports tokens and calls, with cost estimates and a ceiling when the provider file
  carries a price table (with an optional long-prompt tier). For `anthropic_messages_api` the byte limits of a reply follow
  `max_output_tokens` unless the file sets them, a reply discarded at the limit stops the run with the keys to raise, a call
  of unknown usage is counted as a lower bound and at its worst case in the ceiling, and the confirmation block shows the
  frozen definitions the statement names.
- **Providers:** subscription CLIs (`codex_subscription`, `claude_subscription`), local models (`local_llama`,
  loopback), any OpenAI-compatible chat API (`openai_compatible_api`) and the Anthropic Messages API
  (`anthropic_messages_api`, which sends an optional `reasoning_effort`); `allow_large_output` raises the
  `max_output_tokens` ceiling of the API providers from 32768 to 64000. A provider file may set `"temperature": null`
  to send no temperature (for `openai_compatible_api` an absent field sends 0; `anthropic_messages_api` sends a temperature only
  when the file sets one) and `"structured_output": false` to send no `response_format`; the documented file for Anthropic's
  OpenAI-compatible endpoint sets both. The subscription kinds need the call-capture wrapper (`paths.callcap_run`) and a no-tools
  attestation in the ledger. Replies are checked against the original contract either way.
- **Rewrite proposals.** `execute --rewrite` saves `rewrite-proposals/<sha256>.json` as the typed request S′ was parsed
  from, so the unchanged file confirms with the same hash. The certificate covers S′; equivalence with your problem is
  not proved, and the report says so.
- **Translation re-asks, key files and API backoff.** `translate`, `derive-report --ask` and `interpret` re-ask once when the
  parser refuses a reply (`--max-repairs`, 0 to 3, default 1) and read a key from `--api-key-file`. The translation prompt is
  `v7` by default; the recorded versions `v1`, `v2` and `v6` stay selectable with `--prompt-version`. For `interpret`, a
  translation request may be up to 262144 bytes when the provider file sets no `max_prompt_bytes` (every provider kind; a
  file that sets it keeps its value). Provider files
  (`interpret`, `--assist`, `execute`, `lean-assist`): the API transport retries HTTP 408, 429 and 5xx with exponential backoff
  and jitter, honouring `Retry-After`, within `max_retries` (default 0), `wall_s` and `max_calls`. `translate` and
  `derive-report --ask` call the vendor package once per request and do not retry; an endpoint error exits 2.
- **Rejected requests and refused replies are reported.** A request the provider rejects with HTTP 4xx/5xx appears in
  `report.md`, `report.json` (`assist_provider_rejections`, also in a bundle) and on stderr; an HTTP 400 that refuses
  the temperature carries the hint `set "temperature": null in the provider file` and is not retried. A reply that is
  not exactly one JSON object is refused with its code and listed as `assist_proposals_not_accepted`. Neither changes a
  verdict or an exit code.

### Behaviour notes

- **Redundant `discrete` declarations.** `{"kind": "discrete", "of": X}` in `model.structured_assumptions` next to the
  estimand kinds `mar_mean`, `ate`, `potential_outcome_mean`, the incremental-propensity and longitudinal modified-treatment
  kinds, `cox_ph_score_operator`, `stochastic_mediation_tilt` and `transported_mediation` is accepted and dropped, with the warning
  `structured assumption discrete(X) has no effect for estimand kind <kind> and was ignored`; hashes and certificate are those of
  the spec without it. A discrete `time` coordinate of `cox_ph_score_operator`, and the declaration for every other kind, is refused.
- **Coordinate names.** A coordinate, nuisance or parameter name that the generated Lean file already uses for something else
  (`P`, `Q`, `T`, `M`, `s`, `t`, `h`, `hh`, `hk0`, a Lean keyword, ...) is written in the certificate with the suffix `_c`
  (`Q` as `Q_c`), the certificate header lists the renames, and every other name is written as it is.
- **Lean errors in the report.** A report whose generated proof did not check shows the first lines of Lean's error output, its
  class and one line of advice under `Lean errors (first lines)` (`lean_error_summary` in `report.json`, `lean_output.txt` in a
  bundle), and `formal_verification.stderr_tail` holds that output.
- **Binary-support hypotheses.** Complement forms of a declared-binary treatment certify under stated hypotheses
  (`hbin`, `hcompl`).
- **Markov-form policy values.** Candidates for the two- and three-step policy values written with textbook Markov-form
  atoms (`E[λ_t | A_t, S_t]` with the ratio product in any arrangement, `E[R | A_T, S_T]`) certify; the candidate is
  bound literally. A reference in the deeper `cells` spelling is rejected, because that identity needs the behaviour
  policy's density to be Markov, which the law states only for events.
- **Two-period modified-treatment-policy regimes.** For binary treatments and covariates, every pair of per-stage policy tables (all 16 per stage, such as `d(a, l) = l`, `1 - l`, constants, `a`, `a AND l`, `a XNOR l`) certifies.
- **Large rational identities.** Ratios of moment polynomials (squared correlation, regression slopes, partial covariances, quotients of covariance products over three or four variables, powers up to the maximum) certify, including candidates and derivatives whose denominators are products, powers or expansions of the declared denominator. Identities beyond roughly one thousand integral atoms in the representer exceed the default Lean limits and end in exit 20.

### Evaluation and reproduction material

- The experiments, benchmarks, worked examples and shipped results are indexed in `experiments/README.md`;
  `docs/reproduction.md` gives the pins, the system version of the shipped records and the commands that rebuild each table.

### Known limitations

- The end-to-end certificate (on by default; `--no-prove-target-derivative` turns it off) proves in Lean that the
  functional is the derivative of the target Psi. Where it is requested and not obtained, the report says "requested, NOT obtained"
  with the reason, and the step from Psi to its derivative D-Psi is checked by independent numerical falsification and by
  AutoEIF's regression and mutation test suites; the Lean representer certificate starts at the compiled derivative
  (`docs/trust-model.md`).
- Lean certificates exist only for the encoded proof routes; other estimands get numerical evidence only
  (`NUMERICALLY_VERIFIED_ONLY`, exit 10, with the reason why no route applies).
- The pinned Lean/StatLean environment is recorded, not authenticated (`docs/reproduction.md`).
- The end-to-end certificate is relative to bounded-score affine paths; a proof over every path the model admits is
  open (`docs/ROADMAP.md`). Where the tangent space is declared rather than derived, a certificate is conditional on it.
- A result that depends on an LLM proposal depends on the model used; it is kept only with a Lean certificate and is
  labelled as assisted.
- Without a declared `sampling_design` (a top-level field of the problem), each derivation assumes i.i.d. observations; the
  model itself has no design field (`docs/testing.md`).
