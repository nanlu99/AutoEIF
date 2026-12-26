# Getting started

AutoEIF is a certifying system for deriving efficient influence functions: this
page installs it, runs a first example and shows how to read a report.

## Install

```bash
git clone https://github.com/nanlu99/AutoEIF && cd AutoEIF
bash scripts/bootstrap.sh
source .venv/bin/activate
```

`bootstrap.sh` needs [uv](https://docs.astral.sh/uv/). It creates `.venv` from
`uv.lock` with every optional extra (tests, lint, typing, docs), installs AutoEIF
and runs the doctor. (`pip install .` in the checkout installs the
package alone, for Python 3.10 to 3.12.) It does not install Lean, which a normal run
requires. Build the pinned Lean environment once (no sudo; see
[`lean/README.md`](https://github.com/nanlu99/AutoEIF/blob/main/lean/README.md)):

```bash
bash scripts/setup_lean.sh "$HOME/autoeif-lean"
source "$HOME/autoeif-lean/env.sh"
```

The setup works on Linux and macOS. Lean runs inside a sandbox. macOS has one built in, so there is nothing to install. On Linux
the sandbox is the program `bubblewrap`; on Ubuntu or Debian, install it with `sudo apt install bubblewrap`. On a computer where the
sandbox is missing or blocked, set `AUTOEIF_ALLOW_UNCONTAINED=1`; the report then records that Lean ran without it.

## Check the environment

```bash
bash scripts/doctor.sh      # checks $AUTOEIF_PYTHON if set, else the python3 on your PATH (your active venv)
```

```
Core (required — the derivation and numerical layers)
  PASS   python                 3.10.9
  PASS   sympy                  1.14.0
  PASS   numpy                  2.2.6
  PASS   autoeif                0.5.1

Testing (optional — needed only to run the suite)
  PASS   pytest                 9.1.1
  PASS   hypothesis             6.168.3

Formal verification (required — a normal run stops without it; --no-formal skips it)
  PASS   lean                   version matches leanprover/lean4:v4.29.1
  PASS   statlean source        clean checkout at 0e16c01ad98b...
  WARN   compiled libraries     .olean bytes are not authenticated by source-revision checks

Reporting (optional — gates the PDF certificate)
  PASS   pdf engine             xelatex

Core pipeline is ready. Try:  autoeif derive-report --spec examples/specs/variance.json
```

The sample is from a machine with a Lean toolchain; elsewhere the Formal block
reads `WARN` and says so, and the suggested command carries `--no-formal`. Version numbers and the StatLean line vary by host.

The **Core** and **Formal verification** blocks are required. Without Lean a
normal run stops with an error and exit status **15**, naming the install step
(`bash scripts/setup_lean.sh <dir>`, then `source <dir>/env.sh`, or export
`AUTOEIF_LEAN_BIN`, `AUTOEIF_LEAN_PREBUILT`, `AUTOEIF_STATLEAN_SRC` and
`AUTOEIF_LEAN_LOCAL_BUILD` for an existing installation); it never downgrades
silently to a numerical-only result. Only an explicit `--no-formal` (Python:
`skip_formal=True`) runs without Lean: it yields `NUMERICALLY_VERIFIED_ONLY`
(exit 10) and its report states that no certificate was produced. Without a
LaTeX engine the Markdown and JSON reports still work.

## Your first run

The first run needs no Lean. `--no-formal` skips the Lean step on purpose, so the
run gives numerical evidence and no certificate:

```bash
autoeif list                                        # what is supported
autoeif demo --example covariance --no-formal --out-dir autoeif-out
```

It prints the report and writes `autoeif-out/report.md` and `report.json`. The
verdict is `NUMERICALLY_VERIFIED_ONLY` and the exit status is **10**. The report
shows the candidate EIF, `Y_star*Z_star - Y_star*Expectation(Z) - Z_star*Expectation(Y) + 2*Expectation(Y)*Expectation(Z) - Expectation(Y*Z)`,
where `Y_star` is the observation at which the function is evaluated and
`Expectation(·)` a mean under P.

Write your own spec as a small JSON file; save this one as `cov_spec.json`. Nothing in it is code — the parser
never calls `eval`, `exec`, or `sympify`.

```json
{
  "_comment": "JSON has no comments; this field is accepted and ignored.",
  "estimand": { "kind": "covariance", "of": "Y", "other": "Z" },
  "model": {
    "kind": "nonparametric",
    "observation": ["Y", "Z"],
    "assumptions": ["Observations are i.i.d. draws from P."]
  }
}
```

```bash
autoeif derive-report --spec cov_spec.json --out-dir out/ --no-formal
autoeif derive-report --spec cov_spec.json --out-dir out/ --pdf --bundle   # with Lean
```

Three commands help you write a spec: `autoeif list` names the estimand kinds
the installed package accepts, `autoeif explain-input --grammar` prints the
fields of every kind and model, and `autoeif explain-spec --spec cov_spec.json`
prints a plain-English reading of a spec (the observed data, the model with its
tangent space, the target) without deriving anything.
[causal-examples.md](causal-examples.md) has copyable specs for causal estimands.

## Reading a report

A report has five parts, in order. Read them in that order — later sections are
meaningless without the earlier ones.

**1. The verdict.** One of the following. The exit code is that of
`autoeif derive-report`; the full table is below.

| verdict | exit | meaning |
|---|---|---|
| `FORMALLY_VERIFIED` | 0 (or 12, 23) | Lean kernel accepted the certificate; no `sorryAx`. Exit 0 only when the certificate certifies the candidate (`certification_basis` `COMPILED_DERIVATIVE`, or `ESTIMAND_TEMPLATE` on the efficient-score route); see the exit table |
| `NUMERICALLY_VERIFIED_ONLY` | 10 | applicable numerical checks corroborated it; inspect each layer's status because another layer may be unsupported; **not** a proof. It is the result of an explicit `--no-formal` run **and** of a run with Lean on for a spec that has no proof route; see [exit 10 when Lean is on](#which-exit-code-means-what-when-lean-is-on) |
| `NUMERICAL_VERIFICATION_FAILED` | 21 | a numerical layer refuted the candidate, or the target is non-regular (for example an optimal-rule value with ties), where no EIF exists |
| `FORMAL_VERIFICATION_UNSUPPORTED` | 11 | no encoded proof route and no numerical corroboration; the reason is printed. Not a statement that the candidate is wrong. A run that releases no candidate exits 24 instead |
| `CONDITIONAL_CERTIFICATE` | 12 | system requests (`solve`, `execute-request`): certified relative to a DECLARED tangent, which is not efficiency over the full statistical model |
| `FORMAL_PROOF_FAILED` | 20 | a route applied, Lean ran to completion, and the kernel or the trusted audit rejected the generated proof — with a diagnostic. The numerical layers may have passed: see [exit 20 or 21 on a correct EIF](#when-lean-exits-20-or-21-on-a-correct-eif) |
| `FORMAL_VERIFICATION_NOT_COMPLETED` | 14 | the Lean run did not finish (`compile_timeout`, `audit_timeout`, `resource_starved`); nothing was established in either direction, and the reason is in `formal_not_completed_reason` |
| `DERIVATION_FAILED` | 22 | no candidate was produced |
| `CANDIDATE_NOT_EFFICIENT_FOR_MODEL` | 24 | the candidate satisfies the derivative identity, so it is an influence function, but it does not lie in the declared tangent space, so it is not the *efficient* one for this model. Deliberately distinct from `NUMERICAL_VERIFICATION_FAILED`: the candidate is not wrong, but it is withheld, hence exit 24 |
| `REQUIRED_CHECKS_INCOMPLETE` | 24 | a required check did not complete (target evaluation hit its work or precision limit, the numerical derivative check could not run, a declared root's validity, or tangent-space membership on a restricted model), so **no candidate is released**; `candidate_withheld` carries the reason codes. Not a refutation and not a claim that no EIF exists. See [status-axes.md](status-axes.md) |
| `NOT_IDENTIFIED` | 40 | decided before any candidate exists: the declared full-data model (`model.full_data`) contains two laws with the same observed law and different target values, and that witness replayed exactly. A verdict about the target, not about a candidate |
| `WITNESS_REPLAY_FAILED` | 44 | an identification witness was produced but did not replay. Fail-closed: neither a refusal nor a positive result, and no candidate is built |
| `INCONSISTENT_VERIFICATION_RESULTS` | 30 | the layers genuinely contradict each other (for example Lean proved what a numerical layer refuted) — a system fault |

**Exit codes of `autoeif derive-report`:**

| exit | meaning |
|---|---|
| `0` | `FORMALLY_VERIFIED`, and the kernel-accepted certificate certifies the candidate (`certification_basis` `COMPILED_DERIVATIVE`, or `ESTIMAND_TEMPLATE` on the efficient-score route) |
| `2` | usage error, or invalid or unsupported input |
| `3` | `--ask`, or `--spec` of a translated file with its `.semantic-audit.json` beside it: the reading was not accepted (declined, `--yes` refused by the semantic audit, or no terminal to confirm on); nothing was derived ([natural-language input](natural-language-input.md)) |
| `10` | `NUMERICALLY_VERIFIED_ONLY`: the numerical checks corroborated the candidate and no certificate was produced, because of an explicit `--no-formal` or because no proof route exists for the spec |
| `11` | `FORMAL_VERIFICATION_UNSUPPORTED` |
| `12` | the kernel accepted a proof, but its scope does not certify the candidate (`certification_basis` `NONE`, for example no kernel-checked typed witness): a partial certificate, not a failure |
| `13` | a resource the package should ship is missing: an incomplete installation |
| `14` | `FORMAL_VERIFICATION_NOT_COMPLETED` |
| `15` | the Lean toolchain or StatLean environment was not found and `--no-formal` was not given: nothing was run; the message says how to install it |
| `20` | `FORMAL_PROOF_FAILED` |
| `21` | `NUMERICAL_VERIFICATION_FAILED` |
| `22` | `DERIVATION_FAILED` |
| `23` | `--require-end-to-end` was given and what it asks for was not delivered: the candidate was not certified at all, or Lean did not additionally prove Ψ → DΨ — over the declared model, or (statement-bound, nonparametric model) relative to the bounded-score affine paths `dP_t = (1 + t g) dP`; a restricted-model proof (`PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL`) additionally needs `--accept-in-model-path-class` |
| `24` | `REQUIRED_CHECKS_INCOMPLETE`, or any other run that withheld its candidate while its own exit would be below 20 (`CANDIDATE_NOT_EFFICIENT_FOR_MODEL`, `FORMAL_VERIFICATION_NOT_COMPLETED`, `FORMAL_VERIFICATION_UNSUPPORTED`, ...). Refutations (20 and above) keep their own code |
| `30` | `INCONSISTENT_VERIFICATION_RESULTS` |
| `31` | the proof scope of a certificate is missing or malformed, so no verdict is printed without it |
| `40` | `NOT_IDENTIFIED` |
| `44` | `WITNESS_REPLAY_FAILED` |

Exit `0` means "complete",
`10`–`19` "incomplete, nothing failed", `20`–`29` "refuted, rejected, or asked
for and not delivered", `30`–`39` "the system contradicted itself; do not use
the result", `40`–`49` "a verdict about the target, decided before any
candidate existed".

`--require-end-to-end` is the opt-in for demanding the stronger claim. Without it, the
core decision is that the candidate is certified relative to the **compiled
derivative** (on the efficient-score route, relative to the estimand template): Ψ → DΨ is a formal calculation, proved in Lean where an
end-to-end certificate is obtained (see [trust-model.md](trust-model.md)); a
run whose end-to-end certificate is not obtained keeps its verdict and exit code (`0` for a certified candidate). With the flag,
a run exits `23` unless Lean also proved Ψ → DΨ: over the declared model
(`PROVED_DECLARED_MODEL`), or, for a nonparametric model, relative to the
bounded-score affine paths `dP_t = (1 + t g) dP` with the stronger headline
statement-bound (`PROVED_BOUNDED_SCORE_PATH_CLASS`, produced by the
target-derivative request, on by default, or by an accepted
`--target-derivative-proof`; see [trust-model.md](trust-model.md)). The second is a
statement relative to that one path class, under the certificate's hypotheses;
it is not differentiability along all quadratic-mean-differentiable paths.
`--prove-target-derivative` (on by default) is a different thing: a request, with
fallback, for a Lean proof of that step along one path class; see
[below](#requesting-the-target-derivative-proof).

A missing Lean toolchain is not a numerical-only result: without `--no-formal`
the run stops with exit **15** (see above). The `resource_starved` reason
includes signal interruptions and empty audit responses; it does not by itself
establish an out-of-memory event.

**2. Input and assumptions.** The estimand, the model, the derived tangent
structure, and every hypothesis the certificate carries. An EIF is a property of
an estimand *together with a model*; the model is echoed because a proof about
one model says nothing about another.

**3. The candidate.** The expression, its LaTeX, its canonical IR, and the
**candidate SHA-256**. That hash is the binding: the expression displayed, the
one the verifiers attacked, and the one inside the Lean theorem are all
renderings of a single canonical node.

**4. Numerical verification.** Two sections — discrete/exact and
continuous/floating-point. See [numerical-verification.md](numerical-verification.md).

**5. Formal verification.** The route, the theorem name, the StatLean
revision *recorded* for the run (the toolchain is compared against
`lean --version`; the library's oleans are not authenticated), the certificate
hash, the axioms the kernel attributes to the theorem, and whether `sorryAx`
appears. See [formal-verification.md](formal-verification.md).

A report whose verdict is `NUMERICALLY_VERIFIED_ONLY` (exit 10), `FORMAL_VERIFICATION_UNSUPPORTED` (11), `FORMAL_PROOF_FAILED` (20),
`DERIVATION_FAILED` (22) or `REQUIRED_CHECKS_INCOMPLETE` (24; also a 10, 11, 20 or 22 verdict whose candidate was withheld, exit 24), and a
certified one that can be shortened (`--simplify`), ends with a section **Options with LLM assistance (off by default)**; `report.json`
carries it as `next_steps`. The reports of the other results (exit statuses 12, 14, 21, 30, 40 and 44, and exit 24 from
`CANDIDATE_NOT_EFFICIENT_FOR_MODEL` or a withheld `FORMAL_VERIFICATION_NOT_COMPLETED`) have no such section. It lists only the opt-in commands that apply to this result
(a rewrite, candidate or proof-body proposals, `lean-assist`, `--simplify`, another reading of English text), each with a copyable command and
what the model can and cannot do. Nothing in a report contacts a model, and a model never decides acceptance. See
[What you can do next](llm-assistance.md#what-you-can-do-next).

### Requesting the target-derivative proof

The core certificate proves that the candidate φ represents, on the tangent
space T, the functional s ↦ ⟨h, s⟩ that the symbolic step compiled. Lean does not prove
in that certificate that this functional is the derivative of the target Ψ. For the basic cases and for further formulas written as an `expression` program a stronger, joined theorem exists: one headline that
certifies the candidate **and** proves in Lean that Ψ has that derivative along
bounded-score affine paths `dP_t = (1 + t g) dP` (g bounded, measurable,
`E_P[g] = 0`). It is **on by default**; the explicit form is

```bash
autoeif derive-report --spec examples/specs/variance.json --out-dir out --prove-target-derivative
```

and `--no-prove-target-derivative` switches it off, which gives the core
certificate alone, with no request record. The request is never a
requirement. Where it cannot be served the default result is reported
unchanged (same verdict, certificate and exit code) and the report records
"requested, NOT obtained" with the reason, for example for a spec with no joined route
(the paragraph is not printed for a verdict decided before any candidate
exists: `NOT_IDENTIFIED`, `WITNESS_REPLAY_FAILED`, `DERIVATION_FAILED`; the JSON record
stays). With `--no-formal` no Lean runs, so the default request does not apply; an explicit
`--prove-target-derivative` with `--no-formal` attempts no proof and leaves only the JSON
record, marked `"attempted": false` (the report, the terminal and the PDFs say nothing about
it). When the default certificate already records
`functional_derivative_lean = PROVED_DECLARED_MODEL` (Ψ → DΨ proved in Lean along every
path the declared model admits, for example a constant functional), the paragraph reads
"not needed" instead and says that the joined theorem was not produced. The default is silently
not applied (no record, no error) wherever the explicit flag would be a usage
error: with `--assist`, a matrix-valued target, `--rewrite`, a candidate or
proof proposal, `--target-derivative-proof`, or an `execute` mode other than
`deterministic-only`. A failed proof never downgrades the core certificate.

| what happened | verdict, certificate, exit code | what the report adds |
|---|---|---|
| the joined theorem was obtained | `FORMALLY_VERIFIED`, exit `0`; the certificate is the joined one (proof route `expression_target_derivative_full_tangent`), scope `functional_derivative_lean = PROVED_BOUNDED_SCORE_PATH_CLASS` for the kinds with the bounded-score bridge (`PROVED_NAMED_PATH_CLASS` for the other kinds the route serves) | "Target-derivative proof … obtained", with the path class named. The "Declared statement" line is the joined statement |
| the joined route does not apply, or its proof was not accepted | exactly those of the run **without** the option: same verdict, same certificate (same SHA-256), same exit code, same files under `lean/` | "Target-derivative proof … requested, NOT obtained", with the route's reason (for example "this route covers only estimands written as an expression program (estimand kind 'polynomial_moment' is not one)") |

`report.json`, the bundle's `manifest.json` and the `execute` /
`execute-request` records carry the same information under
`target_derivative_request` (`status` is `OBTAINED` or `NOT_OBTAINED`, with
`path_class` or `reason`; `"attempted": false` marks an explicit request on a `--no-formal` run, which attempts no proof). The
key is absent when the option was switched off (`--no-prove-target-derivative`) or the default did not apply.

Three limits to keep in mind:

* The proof is about **one path class**. It is not a proof over every path the
  declared model admits, which is what `PROVED_DECLARED_MODEL` and
  `--require-end-to-end` are about. With the default on, `--require-end-to-end`
  sees the joined scope where it is obtained.
* The default costs time: the joined route is tried first, and when it is not
  obtained the default pipeline runs afterwards (use `--no-prove-target-derivative`
  to skip the attempt). With `--no-formal` nothing is
  tried and the record says so.
* It applies to scalar specifications and to the plain deterministic run:
  given explicitly, `derive-report` refuses it with `--assist` or a matrix-valued target (exit
  `2`), and `execute` / `execute-request` accept it only with
  `--mode deterministic-only` and without `--candidate-proposal`,
  `--proof-proposal`, `--simplify` or `--rewrite`.

**Together with `--require-end-to-end`.** The gate is not relaxed. It reads the
proof scope of the result that is reported, whichever one that is:

| flags | joined theorem obtained | not obtained (fallback) |
|---|---|---|
| default (or `--prove-target-derivative`) | exit `0` | the exit of the run with `--no-prove-target-derivative` |
| `--require-end-to-end` (the request is on by default) | the gate judges the joined scope by its rule: `PROVED_BOUNDED_SCORE_PATH_CLASS` on the full nonparametric tangent space exits `0`; a path class the gate does not accept exits `23` | `23` unless the core certificate itself has `PROVED_DECLARED_MODEL`: a fallback never satisfies the gate because the proof was requested |
| `--require-end-to-end --no-prove-target-derivative` | (not requested) | `23` unless the core certificate has `PROVED_DECLARED_MODEL` |

In Python, `autoeif.target_derivative_request.run_requesting_target_derivative`
is the request form (with fallback); `pipeline.run(...,
prove_target_derivative=True)` remains the strict form, which refuses instead
of falling back.

### Supplying the target-derivative proof yourself (or from an LLM)

For four typed kinds that `--prove-target-derivative` does not serve, the
system writes the theorem and you (or an LLM, or any prover) supply the proof;
the Lean kernel is the only gate.

```bash
autoeif proof-task emit --spec examples/proof_task/incremental_propensity_single.json --out-dir task
#   task/Statement.lean (frozen), task/PROVER_BRIEF.md, task/task.json: give the first two to a prover
autoeif proof-task check --spec examples/proof_task/incremental_propensity_single.json \
        --task task --proof Proof.lean                           # 2-6 minutes
#   the task directory is regenerated from --spec and compared; without --spec only `--lint` (never ACCEPTED)
#   exit 0 accepted, 1 not accepted, 2 usage, 3 nothing decided (no toolchain / timeout / no sandbox), 4 lint passed
autoeif derive-report --spec examples/proof_task/incremental_propensity_single.json --out-dir out \
        --target-derivative-proof Proof.lean                      # the same check, inside the report
```

Practical points. `python -m autoeif` and `autoeif` are the same command. The
`check` and `--target-derivative-proof` commands compile with Lean (several
minutes, up to about 7 GB of memory), so budget for that, for example
`autoeif proof-task check --spec spec.json --task task --proof Proof.lean`.
For a lifted literature case the spec is the DSL lift, one process per case:
`lift_dsl_estimand(case.build().estimand).spec_dict` written with `json.dump`,
where `case` is a module of `benchmarks/literature_eif/specs/` (a five-line
example is in [llm-assistance.md](llm-assistance.md)).
To iterate on a proof, set `LEAN_PATH` to the StatLean build and its packages
(`$AUTOEIF_LEAN_PREBUILT/.lake/build/lib/lean` and each
`$AUTOEIF_LEAN_PREBUILT/.lake/packages/*/.lake/build/lib/lean`), put `lean` from
`$AUTOEIF_LEAN_BIN` on `PATH`, and compile the frozen prefix to an `.olean` once
so that each draft is `import DevPrefix` plus the theorem (the recipe is in the
same section of llm-assistance.md and in `PROVER_BRIEF.md`).

Covered kinds: incremental propensity mean (symbolic δ), single-time modified
treatment policy mean, the 1/3-quantile threshold root, and the mean under a
factorized model with a known mechanism; anything else is refused with the
reason. An accepted proof gives the scope of the kind
(`PROVED_BOUNDED_SCORE_PATH_CLASS`, or `..._IN_MODEL` for the factorized
model), the label `proof_body: proposal` and the hypotheses and caveats of the
kind in the report: relative to the bounded-score AFFINE paths
`dP_t = (1 + t g) dP`, under the certificate's hypotheses. For the factorized
model `--require-end-to-end` alone exits `23` (maximality of the path class is not
proved); add `--accept-in-model-path-class` to accept exactly that statement. A proof that is not
accepted changes nothing: the default result and exit code stand, with one line
"target-derivative proof submitted, not accepted: <reason>". The option
cannot be combined with `--assist` or `--prove-target-derivative`.

### Assisted results and refusals

`autoeif execute`, `execute-request` and `interpret` add three fields to their
JSON record (for `interpret`, inside `execution`, and only once the translation was
confirmed and run). They are labels only; they never change a verdict or an exit code.

| field | meaning |
|---|---|
| `assisted` | `true` when some item of the selected result was produced by a proposal (a provider's candidate or proof body, a translated problem, or a rewritten one). The system, its fixed proof retries and your own submissions are not assistance. Count assisted results separately |
| `provenance` | the producer of each item: `problem` (`user`, `translation`, `rewrite`), `candidate` (`kernel`, `proposal:candidate`, `proposal:simplify`, `user`), `proof_body` (`kernel`, `deterministic_retry`, `proposal`, `user`). Here `kernel` means AutoEIF's own deterministic result, not the Lean kernel |
| `refusal` | `null` when the selected result is certified; otherwise `{"module": "M1".."M5", "reason_code", "detail"}`: the module that stopped and why (for example `M4` / `NO_PROOF_ROUTE`; a submitted candidate the selected route cannot render gets the specific code, for example `M4` / `IPSI_DENOMINATOR_NOT_D_POWER`, see `docs/llm-assistance.md`). A withheld candidate's `detail` names reason codes only |

A result that depends on a proposal is selected only with a Lean certificate.
A shorter form from `--simplify` is reported second, in `simplified.shorter_form`, with its own
`assisted` and `provenance`; the headline `assisted` is that of the run without `--simplify`.
With a provider, each proposal attempt also appends one row to
`<out-dir>/assist-records.jsonl` (schema `autoeif_assist_record_v1`). The file
stays local and holds hashes, never the reply or proposal text. The reply text
itself is kept in the provider ledger's receipt rows (`final_text`) and in the
printed execution record; the API key is never written anywhere.

`derive-report` output is unchanged for an unassisted run: `report.json`,
`report.md` and a bundle's `manifest.json` carry the same block only when the
result is assisted. These fields are optional and do not change any format
version.

### Rewrite: when the system refuses your problem

If the system cannot handle a typed problem S, `execute --rewrite` asks your
configured provider once for an S′ of the same specification type:

```bash
autoeif execute --spec S.json --rewrite --mode deterministic-first \
    --provider-config provider.json --out-dir out
# exit 11, status REWRITE_UNCONFIRMED: S and S′ are shown side by side;
# nothing has been run on S′. S′ is saved as out/rewrite-proposals/<sha256>.json
# (the path is printed). Read it; if it is your question, pass it back unchanged:
autoeif execute --spec S.json --rewrite --out-dir out \
    --confirmed-spec out/rewrite-proposals/<sha256>.json
```

* Asked only when the system's own run on S ends `DERIVATION_FAILED`
  (including the full-data limitation), `FORMAL_VERIFICATION_UNSUPPORTED`
  (no proof route and no numerical pass), or `NUMERICALLY_VERIFIED_ONLY`
  because no Lean proof route exists (refusal `NO_PROOF_ROUTE`, e.g. a Huber
  location problem). Not for a `NUMERICALLY_VERIFIED_ONLY` from `--no-formal`
  or a host without Lean. Never for `NOT_IDENTIFIED`, `WITNESS_REPLAY_FAILED`,
  `REQUIRED_CHECKS_INCOMPLETE`, an invalid input or a certified result.
* The provider sees S, its hash and the refusal's module and reason code.
  S′ goes through the same parser and bounds as a hand-written spec.
* The confirmed run does not ask the provider again (no provider file is
  needed). It runs S′ only if your file is a proposal recorded for this S in
  the same `--out-dir` (`out/rewrite-proposals.jsonl`, matched by SHA-256);
  anything else is `REWRITE_MISMATCH` (exit 11) and nothing is run.
* After confirmation the unchanged system runs on S′. Only a Lean certificate
  counts: `REWRITE_CONFIRMED_CERTIFIED`, **exit 12** (never 0). The JSON
  record and `out/rewrite-report.md` start with: "Certified for the rewritten
  problem shown below; that it is equivalent to your original problem is NOT
  proved — you confirmed it." The certificate is for S′.
* Otherwise the rewrite is "proposal, not certified"
  (`REWRITE_NOT_CERTIFIED`) and the original result for S, with its exit
  code, stands (an original `NUMERICALLY_VERIFIED_ONLY` stays
  `NUMERICALLY_VERIFIED_ONLY`, exit 10). A certificate for S′ is never a
  certificate for S.

## Using it as a library

```python
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec

spec = ProblemSpec.from_dict({
    "estimand": {"kind": "variance", "of": "Y"},
    "model": {"kind": "nonparametric", "observation": ["Y"]},
})
spec.validate()

r = run(spec, artifact_dir="artifacts")   # needs Lean: raises LeanNotFoundError without it
# r = run(spec, skip_formal=True)         # numerical only, no Lean
r.verdict                    # 'FORMALLY_VERIFIED' ('NUMERICALLY_VERIFIED_ONLY' with skip_formal=True)
r.candidate_sympy            # the EIF
r.candidate_sha              # what the Lean theorem certifies
r.numerical.to_dict()        # discrete diagnostics
r.numerical_continuous.to_dict()
r.formal.axioms if r.formal else None   # ['propext', 'Classical.choice', 'Quot.sound']; r.formal is None with skip_formal=True
r.assumptions                # every hypothesis, as text
```

`run(..., skip_formal=True)` skips Lean — much faster when you only want the
candidate. `skip_continuous=True` skips the second numerical layer.

## Common outcomes and what to do

**`FORMAL_VERIFICATION_UNSUPPORTED`.** Read the reason. It names either a
missing IR primitive or a missing Riesz representer. Neither is a bug; see the
[estimand corpus](estimand-corpus.md#3-blocked-with-a-named-cause), and
[adding-a-primitive.md](adding-a-primitive.md) if you want to close it.

**`NUMERICAL_VERIFICATION_FAILED`.** The candidate is very likely wrong, or the
target is non-regular ([see below](#when-lean-exits-20-or-21-on-a-correct-eif)).
Read the `failures` list: it names the law, the score direction, and the two numbers
that disagreed.

**`INCONSISTENT_VERIFICATION_RESULTS`.** Do not use the result. Something in the
system is broken — a translation bug between layers or a wrong estimand
evaluator — and the contradiction is never resolved in favour of either layer.

**`REQUIRED_CHECKS_INCOMPLETE`.** Nothing was refuted and nothing was
established, and no candidate is released. Read `candidate_withheld.reason_codes`
in the JSON report: they say which check could not complete (for example
`TARGET_CHECK_INCOMPLETE`, `NUMERICAL_UNSUPPORTED`, `TANGENT_NOT_CHECKED`). A
verifier that never ran, even beside a Lean proof, lands here rather than in
`INCONSISTENT_VERIFICATION_RESULTS`. Fix the cause and re-run from the original
spec.

**`NOT_IDENTIFIED` / `WITNESS_REPLAY_FAILED`.** The target is not a functional
of the observed-data law on the declared full-data model (or the witness for
that claim did not replay). No candidate exists to check.

## Verdicts that surprise newcomers

### Which exit code means what when Lean is on

With Lean installed and without `--no-formal`, the exit code depends on how far
the formal step got:

| situation | verdict | exit |
|---|---|---|
| a proof route applies, Lean accepts the certificate and the numerical layers agree | `FORMALLY_VERIFIED` | 0 |
| Lean accepts a proof but its scope does not certify the candidate | `FORMALLY_VERIFIED` (partial certificate, `certification_basis` `NONE`) | 12 |
| **no proof route exists for the spec** and the numerical layers corroborate the candidate | `NUMERICALLY_VERIFIED_ONLY` | **10** |
| a route applies and Lean rejects the generated proof | `FORMAL_PROOF_FAILED` | 20 |
| the Lean run did not finish (timeout, resources) | `FORMAL_VERIFICATION_NOT_COMPLETED` | 14 |
| no proof route and no numerical layer corroborates the candidate | `REQUIRED_CHECKS_INCOMPLETE`, candidate withheld | 24 |
| Lean was not found and `--no-formal` was not given | error, nothing run | 15 |

Exit **10** therefore has two causes that the exit code does not separate: the
caller skipped Lean (`--no-formal`), or Lean is on and no encoded route covers
the spec. The report tells them apart. When no route exists, its first lines say "Formal
verification was on, but no proof route exists for this specification, so Lean was not run
(this is not a `--no-formal` run)". In the **Formal verification** section, after
`--no-formal` the status reads `NOT ATTEMPTED` with the reason "formal verification skipped
by caller"; when no route exists it reads `NOT ATTEMPTED` and the reason says why no
route covers the spec (often a list of every route that was considered and why it
did not apply). In both cases the report states that no certificate was produced. Exit 10 with Lean on is common for
specs outside the encoded routes: `expression` programs that condition on a fixed
law or compose conditional expectations (the ATT, risk ratios, subpopulation
means, the expected conditional covariance, the partially linear coefficient), the ATE and the MAR mean on a model
with a known factor, and estimating equations with a moving threshold such as an
expectile. The ATE on a nonparametric model, by contrast, exits 0.

Exit 11 (`FORMAL_VERIFICATION_UNSUPPORTED`) is the verdict for a spec with no route and
no numerical corroboration. The output gate withholds every candidate that no numerical
layer established, so a run that derived a candidate ends as `REQUIRED_CHECKS_INCOMPLETE`
instead (exit 24, reason code `NUMERICAL_UNSUPPORTED`): `derive-report` does not exit 11
for such a run.

### The same estimand, different spellings

The strength of a certificate depends on the input kind that expresses the
estimand, not only on the estimand. The joined target-derivative theorem
(`PROVED_BOUNDED_SCORE_PATH_CLASS`, see [above](#requesting-the-target-derivative-proof))
is served by the `expression` route for programs of a certain shape and by none of the
`polynomial_moment` routes. Measured with Lean on:

| estimand | spelled as | verdict, exit | proof route | target-derivative proof |
|---|---|---|---|---|
| E[Y]² | `polynomial_moment` | `FORMALLY_VERIFIED`, 0 | `representer_full_tangent` | not obtained: this route covers only estimands written as an expression program (estimand kind `polynomial_moment` is not one) |
| E[Y]² | `expression` (`pow` of an `expectation`) | `FORMALLY_VERIFIED`, 0 | `expression_target_derivative_full_tangent` | **obtained**, `PROVED_BOUNDED_SCORE_PATH_CLASS` |
| E[Y] − E[Z] | `polynomial_moment` | `FORMALLY_VERIFIED`, 0 | `representer_full_tangent` | not obtained: this route covers only estimands written as an expression program (estimand kind `polynomial_moment` is not one) |
| E[Y] − E[Z] | `expression` (`sub` of two `expectation`s) | `FORMALLY_VERIFIED`, 0 | `expression_representer_full_tangent` | not obtained: a moment expectation must redraw the full observation |

All four print the same candidate EIF and exit 0; they differ in how much Lean
proved about the step from Ψ to its derivative. The report's proof scope
(`functional_derivative_lean`) says which one you got, and `--require-end-to-end`
turns a missing joined theorem into exit 23. When the stronger statement matters,
try the other spelling; the candidate does not change.

### When Lean exits 20 or 21 on a correct EIF

Exit 20 (`FORMAL_PROOF_FAILED`) says that a route applied and Lean did not accept the
generated proof. It does not by itself say that the candidate is wrong. A correct
candidate can be rejected because it exceeds a route's limits: a rational candidate with a
very large number of moment terms (on the order of a thousand integral atoms in the representer,
for example a partial covariance over the product of two variances, or a partial regression
slope with a seven-term denominator). The size and degree of a rational candidate alone are not
the limit: ratios of products of covariances over three or four variables, and powers up to the
maximum, certify. In such a case the exact numerical layer passes and the candidate equals the
finite-law pathwise derivative; the same spec with `--no-formal` exits 10.
The report's headline says so for a proof failure. Read the numerical sections of the report before concluding that the EIF is wrong:
a failure of a numerical layer (exit 21 with a named law and score direction) is
evidence against the candidate, a Lean failure with the numerical layers passing
is not.

For exit 20 the report also shows what Lean said, in the section **Lean errors (first lines)**
(`lean_error_summary` in `report.json`; a bundle holds the whole output as `lean_output.txt`): the first twelve lines of
Lean's error output with file paths removed, the class of each message when it is one of four
(`HEARTBEAT_LIMIT`, `UNKNOWN_IDENTIFIER`, `TYPE_MISMATCH`, `UNSOLVED_GOALS`) and one line of advice per class. A
resource limit points to the size of the identity, as above; an unresolved name or a type mismatch points to the
generated file, not to the candidate.

Exit 21 (`NUMERICAL_VERIFICATION_FAILED`) is also the verdict for a **non-regular
target**. The value of the optimal treatment rule `E_Z[max(m1(Z), m0(Z))]` has no
gradient at laws where the two arm regressions tie, so no EIF exists there and the
derivation cannot pass. The report's headline says that no EIF exists at ties and
under Warnings gives the exact witness. If you assert that the arms tie with
probability zero, declare `"hypotheses": ["unique_argmax_almost_surely"]` in the
estimand; the candidate is then verified numerically (exit 10).

### Coordinate names

A coordinate, nuisance or parameter name that the generated Lean file already uses for something else (the measure `Q`, the
tangent space `T`, the score `s`, hypotheses such as `hh` and `hk0`, a name the file takes from the libraries, a Lean keyword) is
written in the certificate with the suffix `_c`; the certificate header lists the renames, and the report and the bundle keep your
names. Every other name is written as it is. Three limits remain. A symbolic parameter (`delta`, `epsilon`, the parameter of an
estimating equation) is not spelled apart from a nuisance function that the derivation introduces itself in that route (`pi`, `mu`,
`m0`, `m1`, ...): choose another name for the parameter. Some kinds refuse a name for their own reasons, with a message from the
specification check (the coordinates `X` and `R` of a fixed-reference selected mean, whose density heads are `f_X_R`, for example).
The statement templates of the target-derivative proof task still refuse a coordinate named like one of their binders.

## Optional: proposals from a language model (`--assist`)

`derive-report --assist --assist-provider-config FILE` lets a language model
propose a candidate or a Lean proof body when the deterministic run does not
end in a Lean certificate. A proposal is accepted only if the Lean kernel
certifies it; otherwise the deterministic result and its exit code stand.
Configuration, the provider kinds and the records it writes:
[LLM assistance](llm-assistance.md#assisted-derive-report). A thinking model
needs a larger `max_output_tokens` in the provider file's `config` than the
default 2048 (for example 24000), or its replies are cut off.

### Letting a model write the target-derivative proof (`--target-derivative-proof-assist`)

If you do not get an end-to-end result and have no prover at hand, plug in a
provider and the system runs the loop itself: it sends the frozen task to the
model, returns the Lean errors, and repeats, accepting only on a Lean PASS of the
unchanged `proof-task check`. It needs `--assist` and a provider file; a model
served on your own machine and a hosted endpoint differ only in `api_base_url`.
**Lean runs where the command runs** (about 2-6 minutes and up to about 7 GB per round, plus
the default run's own compile), so run it on a machine with enough resources.

A local model (vLLM on a GPU node inside the same job; plain `http` is accepted for a
literal loopback address only):

```json
{"config": {"provider": "openai_compatible_api", "requested_model": "Qwen3.8-27B",
            "api_base_url": "http://127.0.0.1:8000/v1", "api_key_file": "vllm.key",
            "max_calls": 40, "max_prompt_bytes": 400000, "max_output_bytes": 400000,
            "max_total_output_bytes": 8000000, "max_output_tokens": 32000, "wall_s": 1800,
            "temperature": 0.7, "seed": 1},
 "paths": {"scratch_root": "out/provider-scratch"}, "ledger": "out/provider-ledger.jsonl"}
```

A hosted OpenAI-compatible endpoint (https; the key stays in the environment):

```json
{"config": {"provider": "openai_compatible_api", "requested_model": "your-model-name",
            "api_base_url": "https://api.example.com/v1", "api_key_env": "MY_API_KEY",
            "max_calls": 40, "max_prompt_bytes": 400000, "max_output_bytes": 400000,
            "max_total_output_bytes": 8000000, "max_output_tokens": 24000, "wall_s": 1800},
 "paths": {"scratch_root": "out/provider-scratch"}, "ledger": "out/provider-ledger.jsonl"}
```

```bash
export MY_API_KEY=...        # never written to a file of the system
autoeif derive-report --spec spec.json --out-dir out --assist --assist-provider-config provider.json \
        --target-derivative-proof-assist --max-proof-rounds 12 --require-end-to-end
```

`--max-proof-rounds` is 6 by default and at most 20; `--proof-loop-wall-s` bounds the
whole loop (default 7200 s); the per-call output-token limit is `max_output_tokens`
of the provider file, and a thinking model needs 24000 or more. Raise `max_calls` to
at least the round count. If the run is interrupted, start the same command again:
finished rounds are reused (`out/lean/target-derivative-proof-task/loop/round-NN/`).
If no round passes, the report is the default result, unchanged, plus one line:
"target-derivative proof requested from <provider>/<model>, not obtained after N
rounds: <last reason>". The model has no file access and no compiler, so expect a
lower success rate than an agent that can compile (measured numbers:
[LLM assistance](llm-assistance.md#6-target-derivative-proof-exists-for-four-typed-kinds)).
The same flag exists on `autoeif execute --mode deterministic-first --provider-config FILE`.

### Letting a model write the statement and the proof (`lean-assist`)

For a nonparametric problem on which the system has a candidate it did not refute and no Lean certificate
(`NUMERICALLY_VERIFIED_ONLY` or `FORMAL_VERIFICATION_UNSUPPORTED` with a candidate), `autoeif lean-assist` lets a
language model write the Lean theorem **statement** ("the candidate is the efficient influence function") and its
**proof**. You read and confirm the statement before any proof is attempted; the Lean kernel checks the proof; the system
re-checks the file, the headline and the axioms. **The result is an LLM-assisted result of AutoEIF**: a model wrote the statement and the proof, and how
faithful the statement is rests on your confirmation; the report says so in its first lines and never reports it as `FORMALLY_VERIFIED`.
The system's own verdict is reported unchanged.

```bash
autoeif lean-assist --spec spec.json --provider-config provider.json --out-dir out     # stops with the statement, exit 20
autoeif lean-assist --spec spec.json --provider-config provider.json --out-dir out \
        --confirm-statement <sha256 printed above>                                        # the proof loop, exit 0 if proved
```

Exit codes of this command (a table of its own; no other command uses it):

| exit | meaning |
|---|---|
| `0` | a proof was accepted for the statement you confirmed with `--confirm-statement` (an LLM-assisted result, not a `FORMALLY_VERIFIED` one) |
| `2` | usage error or unreadable input |
| `3` | not run: the system already certified the candidate, refuted it, produced none, gave another verdict, or the model is outside the statement form (not nonparametric with the full tangent space); the report names the reason code |
| `10` | no proof was accepted within the budget (`--max-rounds`, `--proof-wall-s`, `--max-cost-usd`, the provider's limits), or the loop stopped on a stall guard; the report names the reason code ([table](lean-assist.md#stall-guards)) |
| `12` | a proof was accepted, but the statement was confirmed only by `--yes` (the report says "statement NOT confirmed by a person"; `report.json` has `statement_confirmed_by: "yes_flag"`) |
| `13` | a resource the package ships (the frozen library block, when configured) is missing or is not its pinned text |
| `15` | the Lean toolchain or StatLean was not found (the same code as every command that needs Lean) |
| `20` | the statement was written and is not confirmed: no proof was attempted (also `--statement-only`, several candidates waiting for your choice, and a statement changed after a prover reported it false) |
| `21` | no statement passed the system's checks; the statement stage was stopped by the cost ceiling, a provider limit or provider failures, or because Lean is unavailable; or `--yes` met a statement that the counterexample check still flags |

Stages, options, the files written and a worked example: [lean-assist.md](lean-assist.md).

## Environment variables

A run with `--no-formal` needs none of them. `source <dir>/env.sh`, written by `scripts/setup_lean.sh`, sets the four Lean variables.

| variable | read by | effect |
|---|---|---|
| `AUTOEIF_LEAN_BIN` | every command that runs Lean | directory holding the pinned `lean` executable (default: `lean` on `PATH`) |
| `AUTOEIF_LEAN_PREBUILT` | every command that runs Lean | the built StatLean tree whose libraries are imported |
| `AUTOEIF_LEAN_LOCAL_BUILD` | every command that runs Lean | locally built `.olean` files, searched before the prebuilt ones (default: `lean/build/lib` of the checkout) |
| `AUTOEIF_STATLEAN_SRC` | the StatLean revision check of reports and `verify_bundle.sh` | a StatLean source checkout whose revision is compared with the pinned one |
| `AUTOEIF_ALLOW_UNCONTAINED` | every Lean compile, `verify_bundle.sh` | `1` compiles without the sandbox (bubblewrap on Linux, `sandbox-exec` on macOS) on a host that cannot provide one, and every result and report records the run as uncontained; without it such a host refuses to compile |
| `AUTOEIF_DISABLE_CONTAINMENT` | every Lean compile, `verify_bundle.sh` | `1` turns the sandbox off even where it is available (a test switch); the run is recorded as uncontained |
| `AUTOEIF_LEAN_TIMEOUT_SECONDS` | every command that runs Lean | wall-clock limit, in seconds, of one Lean compile and, separately, of one axiom audit (default 900); a command with a `--timeout` option uses that option instead. A run stopped by it is reported as not completed, never as a rejection |
| `AUTOEIF_SYMBOLIC_TIMEOUT_SECONDS` | the bounded symbolic steps of a derivation | wall-clock limit of one bounded symbolic step, in seconds (default 120); a step that exceeds it is refused, never accepted |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` | `translate`, `derive-report --ask` | the key of `--provider anthropic`, and of `--provider openai` or `openai-compatible` (also of the default `openai` semantic auditor), when no key option is given ([natural-language input](natural-language-input.md)) |
| the variable named by `api_key_env` | commands with a provider file | the key of an `openai_compatible_api` or `anthropic_messages_api` provider ([LLM assistance](llm-assistance.md#providers)) |
| `CODEX_HOME` | the `codex_subscription` provider | the Codex state directory (default `~/.codex`); the provider file's `paths.auth_file` must be `$CODEX_HOME/auth.json`, which is mounted read-only |
| `CLAUDE_CONFIG_DIR` | the `claude_subscription` provider | the Claude configuration directory (default `~/.claude`); the provider file's `paths.claude_credentials_file` must be its `.credentials.json`, which is mounted read-only |
| `AUTOEIF_PYTHON` | `scripts/doctor.sh` | the interpreter to check |

The variables of the setup, packaging and benchmark scripts are listed in `scripts/README.md`.

## Next

* [concepts.md](concepts.md) — what an EIF is and what is actually being proved
* [estimands.md](estimands.md) — every supported input kind with examples
* [security-and-trust.md](security-and-trust.md) — the trusted boundary and its limits
* [testing.md](testing.md) — running the test suite
