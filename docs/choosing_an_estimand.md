# Choosing an estimand constructor

`autoeif` exposes three estimand constructors. Pick the one that matches
the *form* of your parameter, not the application area.

This page is about the Python DSL. If you write a JSON specification instead, pick
an input kind from `autoeif list` and see [estimands.md](estimands.md) for each
kind; [causal-examples.md](causal-examples.md) has complete specs for causal
estimands, including the `expression` grammar for functionals the typed kinds do
not name.

## Decision tree

| Your parameter is defined as… | Use… | Pipeline path |
|---|---|---|
| `Ψ(P) = E_P[g(O, P)]` with closed-form `g` | `Estimand(E(g))` | `lower → diff → sift → refold → identities` |
| The solution `β` to `E_P[U(β, O, P)] = 0` | `ImplicitEstimand(parameter=β, equation=...)` | IFT path through `derive_implicit` |
| The score whose orthogonal projection onto a constrained tangent space gives the EIF | `EfficientScoreEstimand(parameter=..., tangent_space=..., score_expr=...)` | `tangent._derive_efficient_score` |

## `Estimand` — explicit functional

Use this when your parameter is a closed-form `E[g(O, P)]`. Examples:

- **AIPW**: `Ψ = E[E[Y | A=1, Z]]` (response missing at random).
- **Expected conditional covariance**: `Ψ = E[(Y − E[Y|Z])(X − E[X|Z])]`.
- **Mediation**: `Ψ = ∫∫ b(m, x¹, z) f(m | x⁰, z) f(z) dm dz`.
- **Average derivative effect (Powell)**: `Ψ = E[w(X, Z) ∂_X E[Y | X, Z]]` (the DSL derives a candidate; there is no typed kind or verdict for it, see [estimand corpus §3](estimand-corpus.md#3-blocked-with-a-named-cause)).

```python
import autoeif as ae
import sympy as sp
from autoeif import E, Estimand, Nuisance, Prob

with ae.model() as m:
    Y = m.RV("Y"); A = m.RV("A", continuous=False); Z = m.RV("Z")
    Yv, Av, Zv = Y.symbol(), A.symbol(), Z.symbol()
    mu1 = Nuisance("mu1", E(Y | (sp.Eq(Av, 1), Zv)))
    pi  = Nuisance("pi",  Prob(sp.Eq(Av, 1), given=(Zv,)))
    fZ  = Nuisance("fZ",  ("marginal", (Z,)))
    psi = Estimand(E(E(Y | (sp.Eq(Av, 1), Zv)), over=(Z,)))
    res = ae.derive(psi, nuisances=[mu1, pi, fZ])
print(res.raw)
```

Conditions are SymPy relations on the RVs' `.symbol()` (not on the `RV`
objects), and `over` is a tuple of RVs: `over=Z` raises `TypeError`. `over`
cannot be combined with `given` in one `E(...)`; write the inner conditional
expectation explicitly, as above (`E(Y, given=..., over=...)` raises
`NotImplementedError` at `derive`).

## `ImplicitEstimand` — solution to a moment equation

Use this when `β` solves `E_P[U(β, O, P)] = 0`. Examples:

- **The Cox partial-likelihood root** in proportional hazards. The typed Cox route
  (`cox_score_root`) is stated on the hazard-ratio scale w = e^β by default: its
  certificate is for w, not for β (φ_w = w·φ_β). The coefficient β = log w is the
  `scale: "log"` option of the same kind (see [estimand-corpus.md](estimand-corpus.md));
  the literature-benchmark row C01 uses that option.
- **Z-estimators** more generally (M-estimators, GMM with one moment).
- Any parameter whose definition is via a first-order condition rather
  than an explicit functional.

The IFT reduction `EIF_β = -[∂_β E[U]]^{-1} EIF_{U(β)}` is automated:
`derive` calls `derive_implicit`, which derives the EIF for the moment
itself and divides by the Jacobian.

```python
from autoeif import ImplicitEstimand

with ae.model() as m:
    Y = m.RV("Y")
    beta = sp.Symbol("beta")
    psi_mean = ImplicitEstimand(parameter=beta, equation=E(Y.symbol() - beta))
    res = ae.derive(psi_mean)
print(res.raw)   # Y_star - beta
```

A Cox partial-likelihood score is written the same way, with a risk-set
conditional expectation in `equation` (sketch in the
`ImplicitEstimand` docstring).

## `EfficientScoreEstimand` — tangent-space projection

Use this when the model is *constrained* (e.g., partially linear,
symmetric-location, additive) and you want the projection of an
ordinary score onto the constrained tangent space. The projection
*is* the efficient score.

Provide either:
- `score_expr=` — the unconstrained score function, plus a required
  `parameter=` and a `tangent_space=` argument holding a tangent-space
  instance (of one of
  `NonparametricConditionalTangent`, `SymmetricLocationTangent`,
  `ConditionalMomentTangent`, `AdditiveTangent`,
  `IntersectionTangent`); or
- `log_density=` — the log-density; `autoeif` differentiates to obtain
  the score.

Exactly one of `score_expr` or `log_density` must be passed (a runtime
validator enforces this).

```python
from autoeif import EfficientScoreEstimand
from autoeif.symbols import SymmetricFunction
from autoeif.tangent import SymmetricLocationTangent

with ae.model() as m:
    X = m.RV("X"); x = X.symbol()
    theta = sp.Symbol("theta", real=True)
    eta = SymmetricFunction("eta")
    score = -sp.diff(eta(x - theta), x) / eta(x - theta)
    psi_loc = EfficientScoreEstimand(
        parameter=theta,
        tangent_space=SymmetricLocationTangent(var=x, center=theta, density=eta),
        score_expr=score,            # or pass log_density instead
    )
    res = ae.derive(psi_loc)
print(res.raw)
```

See {mod}`autoeif.tangent` for details on each tangent-space class.

## When in doubt

If the parameter is a single `E[…]` expression you can paste into
Python, start with `Estimand`. If you find yourself pre-computing a
moment and setting it to zero, switch to `ImplicitEstimand`. Reach
for `EfficientScoreEstimand` only when you are explicitly working
with a constrained semiparametric model and need the tangent-space
projection.
