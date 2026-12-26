# Limits and planned work

This page states what AutoEIF does not cover in this release; each gap is a
piece of work that would extend coverage. It is a statement of scope, not a
schedule. Estimands that need one of these pieces are listed in the [estimand corpus](estimand-corpus.md#3-blocked-with-a-named-cause),
and `autoeif translate` names the gap when a description asks for one.

## What a certificate establishes

**Lean proof of the symbolic derivative.** The step from the target Ψ to its
derivative DΨ is a formal calculation by the compiler. The end-to-end
certificate proves it in Lean along bounded-score affine paths for the 15 basic
cases and for further `expression` programs (`--prove-target-derivative`, on by default); the proof-task cases need a
user- or LLM-supplied proof (all listed in the [trust model](trust-model.md#the-decision)). Where it is requested and not obtained, the report says
"requested, NOT obtained" with the reason, the core certificate is reported,
and the step is checked by numerical falsification, with the Lean certificate
starting from the compiled derivative ([trust model](trust-model.md)). A proof over every path the model
admits is not available.

**Tangent-space decomposition.** The decomposition is proved in Lean for a chain
of fully unrestricted factors (`T = L²₀(P)`) and is structural when every factor
is known. Restricted blocks (parametric factors) and declared DAG models keep a
declared tangent: the certificate is relative to it ([models and tangent
spaces](models-and-tangent-spaces.md), [declared DAG models](system-generality/dag-models.md)).

**Anti-circularity check.** `check_not_circular` is a lint over assumption text.
The protection that matters is structural: routes never take the correctness of
the candidate as an input. A mechanised check of that property is not available.

## Proof routes

The nuisance-aware representer route (ATE and relatives), the contrast route
(linear combinations of certified targets) and projection for a factorised tangent
with unrestricted blocks are implemented. Projection for a factorised tangent
with parametric (restricted) blocks is refused.

## IR primitives

* **Conditional expectation.** The atom is supported
  (`expected_conditional_variance`), but candidates that contain it cannot reach
  routes that decompose through `integral_linearity`. Ratios of conditional
  moments (the covariate-adjusted Wald/LATE ratio) are not supported.
* **Density as a nuisance.** A density at a point is evaluated from the law and
  has no Lean route. A density with its own regularity conditions (`∫f²`,
  entropy, the average derivative) is not supported.
* **Implicit scalar parameters.** Quantiles and other Z-estimators are supported
  for polynomial scores and threshold indicators. Covariate-adjusted quantiles,
  whose score carries a nuisance inside it, are not.
* **At-risk threshold convention.** The Cox score-root and score-operator routes
  are supported. Survival functionals under random censoring need a settled
  at-risk threshold convention and have no typed kind.
* **Trajectory nodes.** Finite-horizon and discounted off-policy values are
  implemented. The average-reward case is refused.

[Adding an IR primitive](adding-a-primitive.md) lists the steps for closing one
of these.

## Numerical verification

Mixed discrete-continuous laws, and quadrature beyond tensor Gauss–Legendre, are
not supported.

## LLM assistance

The design is in [LLM assistance](llm-assistance.md). AutoEIF's own derivation
stays deterministic; a proposer is only an alternative producer of one typed
item, and a result that depends on a proposal is kept only with a Lean
certificate. Slots beyond those documented there are not implemented.
