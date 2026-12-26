# Theory

A two-page summary of point-mass symbolic differentiation in
`autoeif`. For the full architectural deep-dive see
[Concepts](concepts.md).

## The point-mass perturbation

For a target functional $\Psi(P)$, the efficient influence function is not
defined by a point-mass calculation. A pathwise gradient $\phi$ represents
the derivative along every regular submodel in the declared model, and the
efficient influence function is the gradient in the model's tangent space
that has minimum $L^2(P)$ norm. AutoEIF's point-mass routine instead computes
a symbolic candidate for the perturbation

```math
\left.\frac{d}{dt}\,\Psi\bigl((1 - t)\,P + t\,\delta_{O^*}\bigr)\right|_{t=0}
= \text{candidate}(O^*; P).
```

This formal expression is the derivative in $t$ only if the map along this
path is actually differentiable in the relevant sense. The symbolic
calculation alone does not establish derivative existence, path admissibility
in the model, pathwise differentiability, or that its result is a gradient or
efficient influence function.

The implementation reduces one formal perturbation calculation to symbolic
operations in `t`, including integration of Dirac terms. This is a candidate
generation procedure; it does not reduce general pathwise differentiation or
EIF identification to ordinary calculus.

## The five derivation passes

`autoeif.derive` runs the following passes in order (see
{mod}`autoeif._pipeline`):

1. **`compiler.lower`** — rewrite `E[…]`, conditionals, and densities
   as nested integrals over the canonical joint density `f(*all_rvs)`.
2. **Point-mass symbolic differentiation (`engine.gateaux_diff`)** — replace each `f(*rvs)` by
   $f_t = (1-t) f + t\thinspace\delta_{V^\ast}$, apply `sympy.diff(·, t)`, evaluate
   at $t = 0$. The CAS naturally executes the Quotient/Product/Chain
   rules across the entire AST.
3. **`sifter.sift`** — evaluate every Dirac-bearing integral via four
   rules: sifting, $\int g(v)\thinspace\delta(v - v^\ast)\thinspace dv = g(v^\ast)$;
   indicator, $\delta(R - 1) \mapsto \mathbb{1}\lbrace R^\ast = 1\rbrace$;
   integration-by-parts (derivative-sift, used for ADE); and residual
   zeroing, $\int (h - E[h \mid Z]) f(v \mid Z)\thinspace dv = 0$.
4. **`refolder.refold`** — pattern-match raw algebraic fractions
   (e.g. $\frac{f(1, z^\ast)}{f(z^\ast)}$) back into named `Nuisance`
   atoms such as $\pi(z^\ast)$. Surfaces a
   {class}`autoeif.SimplificationWarning` if density-bearing
   integrals survive.
5. **`identities.apply_identities`** (unified loop) — single
   fix-point iteration over `[user identities, auto-recognise]`. Each
   outer iteration first applies user-supplied `ModelIdentity`
   rewrites (Bartlett, Neyman orthogonality, Doob-Meyer, …) to the
   current expression, then runs
   {func}`~autoeif.identities.expectation_recognition.recognise_expectations`
   as the always-on auto-identity that classifies every
   $\int g \cdot p_a$ shape ($p_a$ a density) into a structured
   `Expectation` SymPy `Function` atom (with tower-property +
   scalar-collapse cleanup). The loop converges when the expression
   stops changing (max 10 outer iterations). Identities that target
   raw `Integral` nodes fire on the first iteration; identities
   targeting freshly-introduced `Expectation` atoms (e.g. the slim
   Cox `S^(k)` renames in `cox_textbook_form`) fire on the next
   iteration once auto-recognise has lifted the matching integrals.

The result is packaged as an {class}`autoeif.EIFResult` which exposes
`to_latex()`, `to_python()` and `evaluate()`.

## Why this approach

Three alternatives — tangent-space projection, conditional-expectation
factorisation, and Riesz-representer construction — all require steps a
CAS cannot perform in general:

- *Tangent-space*: requires orthogonal projections onto
  infinite-dimensional subspaces. AutoEIF performs them only where a
  closed form exists (a finite span, the retained blocks of a
  factorisation; {mod}`autoeif.tangent`, `autoeif.project_symbolic`; see
  Special-case dispatch below), not in general.
- *Conditional-expectation*: relies on heuristic procedural
  factorisation that does not generalise.
- *Riesz-representer*: same issue as tangent-space.

For the implemented symbolic route, the point-mass substitution supplies a
shared calculation pattern: apply symbolic differentiation rules, evaluate
Dirac integrals with a custom Visitor, and refold algebraic fractions into
nuisances. This is a candidate-generation recipe, not a theorem that these
candidates are derivatives or EIFs.

## Special-case dispatch

For two estimand families the engine takes a detour but uses the same
primitives:

- {class}`autoeif.ImplicitEstimand` — the Implicit Function Theorem
  calculation $-[\partial_\beta E[U]]^{-1}$ times a point-mass symbolic
  derivative candidate for $U(\beta)$ is automated; its statistical
  interpretation still depends on the model and regularity conditions.
- {class}`autoeif.EfficientScoreEstimand` — the constrained
  tangent-space projection is implemented in
  {mod}`autoeif.tangent`; the projected score then replaces `raw` in
  the returned `EIFResult`.

In both cases the ordinary `Estimand` path applies for the symbolic
sub-problem.
