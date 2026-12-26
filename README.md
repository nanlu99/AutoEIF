# AutoEIF

AutoEIF is a certifying system for deriving efficient influence functions
(EIFs). Given a statistical or causal estimand and a statistical model, it
symbolically derives a candidate EIF, tries to falsify it numerically, and, for
many targets, proves all or part of the result in Lean, a program that checks
mathematical proofs. It is fail-closed: when a required check is missing, the
candidate is withheld and no positive verdict is issued.

[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![python 3.10–3.12](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue.svg)
[![Lean v4.29.1](https://img.shields.io/badge/Lean-v4.29.1-informational.svg)](lean-toolchain)
![status: beta](https://img.shields.io/badge/status-beta-orange.svg)
[![Try it in the browser](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-try%20it%20in%20the%20browser-yellow.svg)](https://huggingface.co/spaces/nlu99/AutoEIF)

![AutoEIF workflow in four bands. The user's problem enters as a specification (JSON or Python) or as a plain-language description that an LLM translates into a specification and the user confirms. Five modules run in order: M1 Read the problem, M2 Differentiate, M3 Use the model (dashed: it projects onto the score space only for restricted models), M4 Check (a numerical test and a Lean proof with a core certificate and a target-derivative proof) and M5 Decide and report (the final gate). Between the modules the artifacts are the Specification, the Derivative L and D_P, the Score space T_P and Candidate EIF ϕ_cand, and the Evidence. Optional LLM assistance (rewrite the problem, propose ϕ_cand, write the Lean proof) is tried if the user turns it on and kept if Lean certifies the result; see docs/llm-assistance.md.](docs/_static/architecture.svg)

Five modules run in order. **M1 Read the problem** turns a typed specification
(target, data, model, assumptions) into a checked internal form. **M2 Differentiate**
computes the derivative of the target symbolically. **M3 Use the model** projects it
onto the model's score space when the model is restricted. **M4 Check** tries to
refute the candidate numerically and, where a proof route exists, checks it in Lean.
**M5 Decide and report** applies the final gate and writes the report. Optionally, a
language model can turn your plain-language question into a specification, which you
confirm, or propose a candidate formula or a Lean proof. It runs only if you turn it on,
and a proposed formula or proof is kept only if Lean certifies it; see
[LLM assistance](docs/llm-assistance.md).

> **Terms**
>
> - **Estimand Ψ(P)**: the number you want, as a function of the data-generating law P.
> - **EIF** (efficient influence function) φ: the function whose variance is the smallest asymptotic variance a regular estimator of Ψ can have in the model.
> - **T**, the tangent space: the score directions the model allows; the EIF must lie in it (all mean-zero functions for a nonparametric model, fewer for a restricted one).
> - **Certificate**: a Lean theorem, accepted by the Lean kernel, that φ has mean zero, lies in T and represents the functional produced by the differentiation step; the target-derivative certificate, where obtained, also proves that this functional is the derivative of Ψ along bounded-score affine paths.
> - **Fail-closed**: a check that is missing or did not finish is never reported as a pass. When a required numerical check is missing, the candidate is withheld; when only the Lean proof is missing, the report says so and still shows the candidate.

## Try it in the browser

**[AutoEIF on Hugging Face](https://huggingface.co/spaces/nlu99/AutoEIF)** is a free web version with AutoEIF, Lean
and an open language model built in. Paste an estimand in TeX or English: the language model turns it into a spec (a
short file that states your question), you confirm the spec, and AutoEIF derives a candidate EIF, tests it numerically
and, for many targets, proves all or part of the result in Lean. For the average treatment effect (the page's **ATE**
button), the input

```tex
$\Psi(P) = E\big[E[Y \mid A=1, W] - E[Y \mid A=0, W]\big]$,
where $Y$ is the outcome, $A \in \{0,1\}$ the treatment, $W$ covariates.
Nonparametric model, i.i.d. data.
```

gives the AIPW influence function and, about a minute later, the theorem that Lean proved. In it,
`m_a(W) = E[Y | A=a, W]` is the outcome regression and `π_a(W) = P(A=a | W)` the propensity score:

![The theorem on the web page, headed "Proved in Lean". Let P be a distribution of (Y, A, W) with P(A=a | W) at least ε > 0 for a = 1, 0, finite first moment of Y and finite second moment of φ. Then φ(Y, A, W) = 1{A=1}/π_1(W) {Y − m_1(W)} − 1{A=0}/π_0(W) {Y − m_0(W)} + m_1(W) − m_0(W) − Ψ(P) is the efficient influence function of Ψ(P) = E[E[Y | A=1, W] − E[Y | A=0, W]]. That is, φ has mean zero, and along the paths dP_t = (1 + t g) dP with g bounded and mean zero, Ψ is pathwise differentiable at P with derivative E_P[φ g] at t = 0. These g are dense in the tangent space of the nonparametric model. Lean accepted the complete proof after 59 seconds.](docs/_static/web_ate_lean.png)

The page shows ten examples, each with an end-to-end Lean proof. They are only examples: AutoEIF also takes quantiles,
hazard ratios, mediation and many formulas made of means, variances and conditional means, and the
[estimand survey](docs/estimand-corpus.md) has more from the literature. Each answer says what Lean proved. Some targets,
such as the ATT, still lack a Lean proof in AutoEIF. For many of them a language model of your choice can try to write one
on your own computer, and Lean checks it:
[install AutoEIF and Lean](docs/getting-started.md#install), then
[connect the model through its API](docs/lean-assist.md#running-it).

## Quickstart

**Install** (Python 3.10 to 3.12; with uv: `uv sync --locked`, then prefix commands with `uv run`):

```bash
git clone https://github.com/nanlu99/AutoEIF && cd AutoEIF && pip install .
```

**Try it in seconds, no Lean needed.** `--no-formal` skips Lean on purpose, so the run
gives numerical evidence and no certificate. Real output, trimmed with `…`:

```text
$ autoeif demo --example covariance --no-formal --out-dir autoeif-out
**Overall verdict: `NUMERICALLY_VERIFIED_ONLY`**
…
- **Estimand**: Ψ(P) = Cov_P(Y, Z)
…
## Derived candidate EIF
Y_star*Z_star - Y_star*Expectation(Z) - Z_star*Expectation(Y) + 2*Expectation(Y)*Expectation(Z) - Expectation(Y*Z)
…
## Numerical verification 1 — discrete, exact (independent falsification attempt)
- **Status**: `PASS`
## Numerical verification 2 — continuous, floating-point
- **Status**: `PASS`
…
- **No certificate was produced**: formal verification was explicitly skipped (`--no-formal`), so this run is numerical evidence only.
```

The reports are in `autoeif-out/` and the exit status is **10**: numerically verified, no
certificate. `Y_star` is the observation at which φ is evaluated, so φ = (Y − E Y)(Z − E Z) − Cov(Y, Z).

**Ask your own question.** You can describe it in English or write the spec yourself.

*In English (optional, needs an LLM provider of your own; the web page above has a model built in).*
`autoeif translate` turns a description into a spec and shows you what it understood; nothing runs until you confirm
it. `autoeif derive-report --ask "…"` does both steps in one command. See
[natural-language input](docs/natural-language-input.md).

```bash
pip install anthropic && export ANTHROPIC_API_KEY=...        # your own key
autoeif translate --text "the difference of the means of Y and Z, measured on the same units" \
    --provider anthropic --model claude-sonnet-5-5 --out my_spec.json
```

*By hand.* A spec is a small JSON file that says what to estimate and what the data look
like; it contains no code. This one asks for the difference of two means, E[Y] − E[Z],
where Y and Z are two measurements taken on the same units (for example, before and
after treatment):

```json
{
  "estimand": {"kind": "polynomial_moment",
               "terms": [{"coeff": 1, "moments": [{"Y": 1}]},
                         {"coeff": -1, "moments": [{"Z": 1}]}]},
  "model": {"kind": "nonparametric", "observation": ["Y", "Z"]}
}
```

```bash
autoeif derive-report --spec my_spec.json --out-dir out --no-formal   # exit 10, φ = Y_star - Z_star - Expectation(Y) + Expectation(Z)
```

`autoeif list` prints the estimand kinds the installed package accepts (the kind `expression` takes a formula of
your own), `autoeif explain-input --grammar` the fields of each kind, and `autoeif explain-spec --spec my_spec.json`
a plain-English reading of your spec. [Getting started](docs/getting-started.md) continues
from here; [causal examples](docs/causal-examples.md) has copyable specs (ATT, ATE with a
known propensity, risk ratios, interventional mediation, policy interventions, dynamic regimes).

**Certify with Lean.** AutoEIF has Lean proofs for many targets, such as the ATE; for others, such as the ATT, it gives
numerical evidence. The web page above has Lean ready to use. On your own computer, a run without
`--no-formal` needs the pinned Lean toolchain plus StatLean, built once without sudo (about 10 GB of disk; measured
3 minutes on an M4 Pro Mac and 59 minutes on 8 cores under Linux; see [`lean/README.md`](lean/README.md)). The setup works on
Linux and macOS. On Linux, Lean runs inside the sandbox program `bubblewrap` (`sudo apt install bubblewrap`); macOS has a
sandbox built in:

```bash
bash scripts/setup_lean.sh "$HOME/autoeif-lean"    # once
source "$HOME/autoeif-lean/env.sh"                 # in every new shell
autoeif demo --example ate_aipw --out-dir autoeif-out
```

With the environment built, the ATE demo takes about 4 minutes (221 s measured on 4
cores) and exits **0** (trimmed):

```text
**Overall verdict: `FORMALLY_VERIFIED`**
- Proof route: `expression_target_derivative_full_tangent`
- Contains `sorryAx`: **no**
```

Without Lean the same command stops with exit **15** and says how to install it; it never
falls back to a numerical-only result (`error: AutoEIF requires Lean … and it was not found: …`).

## Optional: LLM assistance

AutoEIF works without a language model, and a run is fully deterministic by default. Where the deterministic path cannot finish, you
can opt into LLM assistance; a proposed formula or proof is kept only if Lean certifies it. If you turn assistance on, a model can
help in seven ways, one at a time. Nothing is sent anywhere unless you pass `--assist` with a provider file of your own, or run
one of the commands below (`translate` and `derive-report --ask` call `--provider`, `anthropic` by default, with your key from the
environment, `--api-key` or `--api-key-file`). No key ships. A report whose verdict is `NUMERICALLY_VERIFIED_ONLY`,
`FORMAL_VERIFICATION_UNSUPPORTED`, `FORMAL_PROOF_FAILED`, `DERIVATION_FAILED` or `REQUIRED_CHECKS_INCOMPLETE`, and a certified one that
can be shortened, ends with the section **Options with LLM assistance (off by default)**, which lists only the options that apply to
that result, each with a copyable command ([What you can do next](docs/llm-assistance.md#what-you-can-do-next)); the report itself
never calls a model.

| Slot | What the model does | How to turn it on | What works, and the limit |
|---|---|---|---|
| 1 Translate | turns a plain-language description into a typed spec that you confirm | `autoeif translate --text "…" --provider openai-compatible --base-url URL --model NAME`; also `derive-report --ask`, `interpret` | works for the supported grammar; a wrong reading is still a valid spec of another question, so you confirm it |
| 2 Rewrite | rewrites a problem the system refused into one it can handle; you confirm it is yours | `autoeif execute --spec S.json --rewrite --mode deterministic-first --provider-config provider.json` | only after a refusal with no route; equivalence of the rewrite is not proved, and a certified rewrite exits 12, never 0 |
| 3 Candidate | proposes the candidate φ when the deterministic run is not certified | `autoeif derive-report --spec S.json --assist --assist-provider-config provider.json` | only where the derivative DΨ is retained; some candidate shapes have no proposal encoding |
| 4 Simplify | proposes a shorter form of a certified result | add `--simplify` to the line above | scalar results only; shown second, and only if Lean certifies it |
| 5 Proof | proposes a Lean proof body when a generated theorem failed to prove | `--assist`, as for Candidate | scalar specs, and the matrix (`lowrank_gaussian`) and adaptive (`predictable_functional`) requests of `execute-request` |
| 6 Target-derivative proof | writes the Lean proof of the theorem the system states for four typed kinds | `autoeif proof-task emit`, then `--target-derivative-proof Proof.lean`; or the loop `--assist --target-derivative-proof-assist` | four typed kinds only; the loop is experimental |
| 7 Statement and proof, no route | writes the Lean statement that the system's candidate is the EIF, and its proof, for a nonparametric problem the system has no proof route for; you confirm the statement; an **LLM-assisted result**, never `FORMALLY_VERIFIED` | `autoeif lean-assist --spec S.json --provider-config provider.json`, then `--confirm-statement SHA256` | nonparametric models only; a frozen library of proved lemmas (derivatives of ratios of integrals, discrete covariates, expectiles along the affine path) is part of the statement file, and a run can still end without a proof: exit 10 (budget or stall guard), 20 (a statement waiting for your confirmation) or 21 (no statement passed the system's checks) ([details](docs/lean-assist.md)) |

**The rule.** The model never decides acceptance. A proposed formula, proof or rewritten problem is kept
only if Lean certifies it; a translation that you confirmed is simply your question. A model's candidate formula (slots 3-4) or proof body (slots 5-6) is an assisted candidate or proof: the
Lean statement is generated by AutoEIF, the same runner checks it, and a kept result is `FORMALLY_VERIFIED` for the system's
statement. `lean-assist` is the one separate command: its result is an LLM-assisted result of AutoEIF, labelled as written by a
model and confirmed by you, never `FORMALLY_VERIFIED`. An uncertified proposal is recorded and not adopted, and the
system's own result stands. Results that came from a proposal are labelled as such in the
report (`assisted`, `provenance`), and the certificate for a rewritten problem is for the
rewritten problem, not for yours. `--no-formal` runs never request a proposal.

**Providers.** A provider file names one kind: `openai_compatible_api` (any OpenAI-compatible chat API, hosted over `https://`
or at a literal loopback IP address), `anthropic_messages_api` (the Anthropic Messages API, with `reasoning_effort`; both API kinds
raise the `max_output_tokens` ceiling from 32768 to 64000 with `"allow_large_output": true`), `codex_subscription` and
`claude_subscription` (the vendor command-line tools, installed and logged in; they need the call-capture wrapper
`tools/callcap/callcap_run.sh` as `paths.callcap_run` and a no-tools attestation in the ledger) or `local_llama` (a Llama model at a literal
loopback address, `local_base_url`). The key is read from the environment or a key file, is never written to a file or a report, and every request is a
row of a ledger with its own budgets. A minimal file for an OpenAI-compatible API:

```json
{"config": {"provider": "openai_compatible_api", "requested_model": "your-model-name",
            "api_base_url": "https://api.example.com/v1", "api_key_env": "MY_API_KEY", "max_calls": 4},
 "paths": {"scratch_root": "autoeif-out/provider-scratch"}, "ledger": "autoeif-out/provider-ledger.jsonl"}
```

```bash
export MY_API_KEY=...        # your own key; it is never written to a file or a report
autoeif derive-report --spec problem.json --out-dir out --assist --assist-provider-config provider.json
```

A thinking model needs `"max_output_tokens": 24000` in `config`. The complete files are in
[LLM assistance](docs/llm-assistance.md#providers): the file for the `anthropic_messages_api` kind (with `api_key_file`,
`reasoning_effort`, `allow_large_output`), and the file for Anthropic's OpenAI-compatible endpoint, which must also say
`"temperature": null` and `"structured_output": false` and a `"max_prompt_bytes"` above the default 65536 for large requests.
`lean-assist` needs `max_prompt_bytes` of at least 200000. Details, budgets and records:
[LLM assistance](docs/llm-assistance.md),
[A model writes the Lean statement and proof](docs/lean-assist.md) and
[getting started](docs/getting-started.md#optional-proposals-from-a-language-model---assist).

## What it does, and what it does not

- **Input, two ways.** Write a typed JSON spec (or use the Python DSL), or describe the problem
  in English and let an LLM of your choice translate it into a spec that you confirm
  (`autoeif translate`, `derive-report --ask`; [details](docs/natural-language-input.md)).
  Both give the same kind of spec. It covers, among others, moments and smooth functions of them, the
  g-formula/AIPW family, Z-estimands, hazard ratios, policy interventions, interventional mediation
  effects, off-policy values, and formulas of your own built from means and conditional means (the kind `expression`; the ATT and
  the risk ratio are [examples](docs/causal-examples.md)), on nonparametric, restricted or factorized
  models ([survey](docs/estimand-corpus.md), [structural classes](docs/structural-classes.md)).
- **Output.** A candidate EIF, one or two independent numerical tests (the report says which ran) and, where a
  proof route exists, a Lean theorem ([proof routes](docs/formal-verification.md#proof-routes)).
  A measured table of 15 evaluation instances (one declared estimand on one declared model each) is in
  [docs/capability.md](docs/capability.md).
- **Refused.** Unsupported inputs are rejected with a reason (exit 2; [known gaps](docs/estimand-corpus.md#3-blocked-with-a-named-cause)).
  An estimand without a proof route gets numerical evidence and no Lean certificate.

## How to read a verdict

These are the exit codes of `derive-report` and `demo`; `lean-assist` has [its own](docs/lean-assist.md#exit-codes).

| Exit | Verdict | In plain words |
|---|---|---|
| 0 | `FORMALLY_VERIFIED` | Lean accepted the certificate (no `sorryAx`) and every numerical test that ran passed |
| 10 | `NUMERICALLY_VERIFIED_ONLY` | numerical evidence, no certificate: `--no-formal`, or no proof route exists for this spec |
| 11 | `FORMAL_VERIFICATION_UNSUPPORTED` | no route and no numerical corroboration; `derive-report` withholds such a candidate and exits 24 (`REQUIRED_CHECKS_INCOMPLETE`) instead |
| 12 | partial certificate (`derive-report`) / `CONDITIONAL_CERTIFICATE` (`solve`, `execute-request`) | `derive-report`: the kernel accepted an artifact that certifies nothing (`certification_basis` `NONE`); `solve` / `execute-request`: certified relative to a declared tangent space |
| 20 / 21 | `FORMAL_PROOF_FAILED` / `NUMERICAL_VERIFICATION_FAILED` | Lean rejected the proof (also possible for a correct candidate beyond a route's limits) / a numerical layer refuted the candidate, or the target has no EIF |
| 24 | `REQUIRED_CHECKS_INCOMPLETE` | a required check could not finish; the candidate is withheld |
| 40 | `NOT_IDENTIFIED` | the target is not identified on the declared model; no candidate exists |

Exit 2 is invalid or unsupported input, exit 3 a translated reading that was not accepted (nothing derived), and exit 15 means
Lean was not found. The full table,
with what each verdict does **not** mean, is in [getting started](docs/getting-started.md#reading-a-report).

## Trust boundary

- **What a positive result contains.** Independently re-checkable evidence: numerical checks
  and, where a route applies, a Lean certificate. There are three trust levels
  ([trust levels](docs/trust-model.md#trust-levels-of-a-positive-result)): (a) deterministic;
  (b) an assisted candidate or proof, where AutoEIF generates the Lean statement, a model writes the
  candidate formula (slots 3-4) or the proof body (slots 5-6), the same runner checks it, and the result is
  `FORMALLY_VERIFIED` for the system's statement; (c) an LLM-assisted result (`lean-assist`), which
  carries the same kind of evidence but whose statement is written by a model and confirmed by you,
  never `FORMALLY_VERIFIED`.
- **What Lean proves.** That φ has mean zero, lies in T and represents the functional
  produced by the differentiation step. That this functional is the derivative of the target
  is proved by the target-derivative certificate (on by default; `--no-prove-target-derivative`
  turns it off); where it is requested and not obtained, the report says "requested, NOT obtained", with the reason.
- **Acceptance.** It rests on the numerical checks and the Lean kernel. Where T is declared
  rather than derived, the result is conditional on it. The output gate is fail-closed.
  Details: [trust model](docs/trust-model.md), [formal verification](docs/formal-verification.md).

## Where to start

- **Using it:** [getting started](docs/getting-started.md) · [causal examples](docs/causal-examples.md) · [concepts](docs/concepts.md) · [AIPW quickstart](docs/quickstart.md)
- **Formal methods:** [trust model](docs/trust-model.md) · [formal verification](docs/formal-verification.md) · [proof bundles](docs/proof-bundles.md) · [Lean setup](lean/README.md)
- **Contributing:** [CONTRIBUTING.md](CONTRIBUTING.md) · [ARCHITECTURE.md](ARCHITECTURE.md) · [adding a primitive](docs/adding-a-primitive.md) · [adding a model](docs/adding-a-model.md) · [running the tests](docs/testing.md)
- **Reproducing results:** [experiments index](experiments/README.md) · [reproduction](docs/reproduction.md) · [capability table](docs/capability.md) · [evaluation records](docs/evaluation/README.md)

Every documentation page is listed in the [documentation index](docs/index.md).

## Reproducibility

`scripts/setup_lean.sh <dir>` builds the pinned formal environment and `scripts/verify_bundle.sh`
re-checks any proof bundle with it; [reproduction](docs/reproduction.md) covers pins and
re-measurement, and the [experiments index](experiments/README.md) the commands that rebuild each table.

## Repository map

[ARCHITECTURE.md](ARCHITECTURE.md) has the layered model, the folder table, the
invariants and the public interfaces.

| Directory | Contents | Relation to the evaluation and results |
| --- | --- | --- |
| [`src/autoeif/`](src/autoeif/README.md) | The package: spec parser, symbolic compiler, canonical IR, tangent spaces, numerical falsification, Lean routes, output gate, reports, CLI | The system every result is measured on |
| [`tests/`](tests/README.md) | Unit, property, negative, mutation and formal regressions; `tests/fixtures/baseline_inputs/` holds redacted recorded inputs | Pins the behaviour behind the stated numbers; includes the checks that rebuild the experiment tables |
| [`lean/`](lean/README.md) | Lean side: trusted auditor, StatLean extensions, proof sources, witnesses, build scripts | The formal certificates and the pinned environment they are checked in |
| [`docs/`](docs/index.md) | User and mathematical documentation (Sphinx); [evaluation records](docs/evaluation/README.md) with evaluation tables, proof records and implementation examples | Describes the evaluation; start at [docs/index.md](docs/index.md) |
| [`examples/`](examples/README.md) | Runnable examples: `specs/` (public specs), `python/` (Python API scripts), `bundles/` (committed example proof bundles), `matrix_and_adaptive/` (two worked examples), `lean_assist/` and `proof_task/` (inputs of the proof commands) | Examples to run by hand; `matrix_and_adaptive/` is also an evaluation item |
| [`benchmarks/`](benchmarks/README.md) | Benchmark corpora, reference answers, graders, harnesses, a frozen baseline and the matrix and sampling regression suite | Inputs and graders of the evaluation |
| [`experiments/`](experiments/README.md) | The language-model experiments, one directory each (specification validation, module replacement, projection ablation, checker comparison, direct answers, proof tasks, proofs end to end): harnesses, frozen prompts, per-attempt data, raw replies, final tables | Code and data of the experiments; tables rebuild from the shipped data |
| [`results/`](results/README.md) | Generated outputs: `snapshot/`, `evidence/`, `target_derivative_proofs/` | Shipped outputs that the documentation cites |
| [`scripts/`](scripts/README.md) | Setup, bundle verification and regeneration, table builders | Regenerate `results/` and `examples/bundles/` |
| [`tools/`](tools/callcap/README.md) | `callcap/`, the call-capture wrapper of the subscription CLI providers | Counts, caps and records every model call of the `codex_subscription` and `claude_subscription` providers |

The four data directories differ as follows.

| Directory | What it holds | Runs a model? | Output committed? |
| --- | --- | --- | --- |
| `benchmarks/` | Problem sets, reference answers and graders, the harnesses that score the system on them, a frozen baseline (`literature_eif/results/`) and the regression suite | No (the system only) | Baseline and suite results, yes |
| `experiments/` | Studies that put a language model in or around the system, the proof experiments included: prompts, per-attempt data, raw replies, proofs, scoring, final tables, Slurm examples | Yes, or replays the stored replies; no key ships | Yes: tables, per-attempt data, raw replies as `.tar.zst`, proofs and checker output |
| `results/` | Machine-generated outputs the documentation cites: snapshot JSON, evidence runs, target-derivative proof records | No | Yes; regenerate, do not hand-edit |
| `examples/` | Specs, scripts, worked examples and example proof bundles to read and run | No | Yes |

Benchmarks are inputs and graders, experiments are studies with a model in the loop,
results are shipped outputs regenerated by scripts, and examples are for running by hand.
`experiments/` is not part of the source distribution; use a git clone to reproduce it, and
adapt the Slurm scripts there to your site.

## Evaluation material

The experiments, their frozen prompts and per-attempt data, and the commands that rebuild each
table from the shipped data are indexed in [`experiments/README.md`](experiments/README.md).

## Citing

Use the metadata in [CITATION.cff](CITATION.cff) (GitHub's "Cite this
repository" button reads it).
To report a vulnerability, see [SECURITY.md](SECURITY.md).
License: [MIT](LICENSE).
