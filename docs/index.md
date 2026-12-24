# AutoEIF

AutoEIF derives the efficient influence function (EIF) of a statistical or
causal estimand, checks it numerically, and, where a formal route applies,
certifies it in Lean.

**Stating a problem.** There are two ways in:

* a typed JSON specification (or the Python DSL) that names the estimand and the
  model, for the families listed under [supported estimands](estimands.md) and
  [models](models-and-tangent-spaces.md);
* an English description, which an LLM translates into the same typed
  specification. You read the specification back and confirm it before anything
  is derived ([natural-language input](natural-language-input.md)).

**What it does.** The symbolic compiler constructs a candidate derivative and
EIF. Independent numerical routes try to refute the candidate. Lean checks that
the candidate has mean zero, lies in the model's tangent space and represents the
functional produced by the differentiation step. The symbolic step from the
target to its derivative is checked by independent numerical falsification and
by AutoEIF's regression and mutation test suites; the Lean representer
certificate starts at the compiled derivative. The end-to-end certificate, on by
default in the CLI, also proves the step in Lean along bounded affine score
paths for the 15 basic cases, and for the proof-task cases once a proof is
supplied (both listed in the [trust model](trust-model.md#the-decision)). When the end-to-end proof is requested and not obtained, the report says "requested,
NOT obtained" and gives the reason.

**What a positive result contains.** A report with the verdict and the derived
EIF (formula, LaTeX and canonical form with its hash), the numerical evidence,
the compiled tangent space, and the Lean certificate with its proof scope: which
links of the chain from target to candidate are proved and which are declared. The
core certificate starts at the compiled derivative; the target-derivative
certificate, requested by default, proves the step from the target to that
derivative where it is obtained. `--bundle` packages the specification, candidate,
certificate and checker so that a third party can re-check it without AutoEIF. A
result that depends on a model's proposal or on an LLM-written statement is labelled
as such ([trust levels](trust-model.md#trust-levels-of-a-positive-result)).

When a required check is missing or did not finish, no positive verdict is
issued. See the [trust model](trust-model.md) and the
[supported structural classes](structural-classes.md) for scope and limits.

## Run a bundled CLI example

After installing AutoEIF (`git clone https://github.com/nanlu99/AutoEIF && cd AutoEIF && pip install .`; for Lean see [getting started](getting-started.md#install)), run this from the project checkout. The `--no-formal` form needs no Lean; without it, a missing Lean makes the command exit 15 with install instructions:

```sh
autoeif demo --example covariance --no-formal --out-dir autoeif-out
```

This writes a report under `autoeif-out/`. Because `--no-formal` is explicit,
the result is numerical evidence and not a Lean certificate: the verdict is
`NUMERICALLY_VERIFIED_ONLY` and the exit status is `10`.

The [quickstart](quickstart.md) describes the Python derivation and inference
interfaces; its AIPW example requires the caller to provide data and fitted
nuisance predictions.

## Why AutoEIF?

Libraries such as EconML and DoubleML implement *estimators* for *fixed*
estimand families. AutoEIF derives the EIF for *your* estimand symbolically,
then offers a runtime evaluator and inference helpers that follow the
double/debiased machine-learning workflow. Once you have the EIF, the point
estimate and confidence interval are one method call.

## Documentation

The documentation is grouped by what you are trying to do. Every page is listed
below and in the sidebar.

```{toctree}
:maxdepth: 1
:caption: Getting started

getting-started
quickstart
concepts
choosing_an_estimand
causal-examples
examples
example-outputs
faq
```

```{toctree}
:maxdepth: 1
:caption: Using AutoEIF

estimands
estimand-corpus
models-and-tangent-spaces
structural-classes
natural-language-input
llm-assistance
lean-assist
dsl-derivation-reports
system-generality/dag-models
system-generality/public-requests
system-generality/request-execution
system-generality/adaptive
system-generality/matrix-lowrank
```

```{toctree}
:maxdepth: 1
:caption: Verification and trust

trust-model
status-axes
numerical-verification
formal-verification
proof-bundles
capability
coverage
security-and-trust
system-generality/adjudication
```

```{toctree}
:maxdepth: 1
:caption: Reference

architecture
api/index
public-interface
versioning
theory
nonregularity
changelog
```

```{toctree}
:maxdepth: 1
:caption: Development and reproduction

reproduction
testing
adding-a-primitive
adding-a-model
ROADMAP
```

```{toctree}
:maxdepth: 1
:caption: Evaluation records

evaluation/README
evaluation/evaluation-details
evaluation/proof-records
evaluation/implementation-examples
```
