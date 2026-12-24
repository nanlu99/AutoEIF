# FAQ / Troubleshooting

## My EIF still has an `Integral` in it — what now?

Inspect what's left:

```python
for r in res.residuals():
    print(r.hint, "→", r.expr)
```

Each `ResidualIntegral` carries a heuristic hint — usually one of:

- "an unsifted Dirac delta remains: the sifting step did not remove it" →
  the Dirac engine missed a delta. Open an issue with the estimand.
- "density-bearing residual; consider passing identities= to derive() …" →
  pass an appropriate `ModelIdentity` (e.g.
  {func}`autoeif.identities.probability_normalisation`,
  {func}`autoeif.identities.cox_ph_identities`,
  {func}`autoeif.identities.score_based_identities`).
- "leftover integral; substitute sp.Symbol('psi_plug') by hand to lambdify" → the
  centring Ψ-correction term cannot be simplified algebraically; pass
  `psi_plug=` to `evaluate()` / `confidence_interval()`.

The {class}`autoeif.SimplificationWarning` is also emitted at
`derive()` time when density-bearing integrals survive — surface them
into your test logs to catch regressions.

## Why are my two derivations of the same parameter different?

Three common causes:

1. **Registry leak.** RV declarations made in one Python session (for
   example two notebook cells) share a global registry. Always use the model context:
   ```python
   with autoeif.model() as m:
       Y = m.RV("Y"); ...
   ```
2. **Different lowering of conditional structure.** `E(Y | (Eq(R, 1), Z))`
   and `E(Y | (Z, Eq(R, 1)))` may produce different ASTs depending on
   how the compiler splits substitution-conditions vs. free conditions.
   Either way the math agrees — call `sp.simplify(eif_a - eif_b)` to
   confirm.
3. **The `recognise_expectations` pass folded one form and not the
   other.** Both EIFs are correct; one is more compact. Use
   `to_latex()` to compare the canonical forms side-by-side. How compact
   the printed form is, is a status axis of its own
   (`NAMED` versus `REFOLDING_INCOMPLETE` in
   `statistical_presentation.status`, see [status-axes.md](status-axes.md))
   and is reported separately from whether the candidate survived its
   checks — a form that could not be compressed is not a form found to be
   wrong.

## Can I autodiff the generated code with JAX or PyTorch?

Not via `EIFResult.evaluate`: it lambdifies with
`modules="numpy"`. Workaround: pull out `result.raw` and lambdify
yourself:

```python
import jax.numpy as jnp
fn = sp.lambdify(args, res.raw, modules="jax")
```

JAX and Torch backends are not provided.

## How do I add a new model identity?

For one-off rewrites, use {func}`autoeif.identities.ModelIdentity.custom`:

```python
my_ident = ModelIdentity.custom(
    fn=lambda expr: expr.xreplace({E_V_squared: sigma_V_squared}),
    description="E[V²] := σ_V² (assumed Gaussian)",
    assumptions=("V is mean-zero Gaussian",),
)
```

For recurring patterns (Bartlett identities, Doob–Meyer
decomposition, etc.), pick the matching factory:
{meth}`~autoeif.identities.ModelIdentity.expectation_equals`,
{meth}`~autoeif.identities.ModelIdentity.zero_in_expectation`,
{meth}`~autoeif.identities.ModelIdentity.substitute`,
{meth}`~autoeif.identities.ModelIdentity.measure_decomposition`,
{meth}`~autoeif.identities.ModelIdentity.linear_combination_zero`,
{meth}`~autoeif.identities.ModelIdentity.conditional_moment_zero`.

## What's the difference between `Estimand`, `ImplicitEstimand`, and `EfficientScoreEstimand`?

See {doc}`choosing_an_estimand` — the one-paragraph summary is:

- `Estimand` — your parameter is `E[g(O, P)]` with closed-form `g`.
- `ImplicitEstimand` — your parameter solves `E[U(β, O, P)] = 0`.
- `EfficientScoreEstimand` — your parameter is the projection of an
  ordinary score onto a constrained tangent space.

## `evaluate()` complains my DataFrame is missing a column

The error message lists the missing columns. Common cause: the
estimand uses RV `R` for treatment but your DataFrame has it as `A`.
Either rename the column or rename the RV to match. The point-mass
suffix (`Y_star`) is stripped before column lookup, so use the bare
name (`Y`).
