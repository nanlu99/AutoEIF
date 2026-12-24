# Numerical verification

AutoEIF runs **two** numerical layers. Neither proves anything. Both exist to
*refute* the candidate, and both are written directly against the typed spec so
that a bug in the symbolic pipeline shows up as disagreement rather than being
reproduced on both sides.

| | Layer 1 | Layer 2 |
|---|---|---|
| module | `autoeif.numeric` | `autoeif.numeric_continuous` |
| laws | finite discrete | densities on a box |
| arithmetic | exact `Fraction` | floating point |
| paths | point mass, model scores | affine, exponential tilt |
| identity tested | `dΨ/dt\|₀ = φ(o*)` | `dΨ/dt\|₀ = ∫ φ·s dP` |
| can report exact zero | yes | **no** |

## Why two, and why different identities

The discrete layer's workhorse is point-mass contamination:

```
P_t = (1 − t)·P + t·δ_{o*}
```

On a **finite discrete nonparametric** model every such mixture is still in the
model, so this is a genuine submodel, its score `δ_{o*}/P − 1` is bounded, and the
von Mises identity reads `d/dt Ψ(P_t)|₀ = φ(o*)`. For a restricted model the
mixture can leave the model, and the layer uses only the declared score
directions.

On a model **dominated by Lebesgue measure** that path leaves the model:
`δ_{o*}` has no density with respect to `P`, so `P_t` has no density and
`Ψ(P_t)` is not defined by the same formula. Adding quadrature to point-mass
contamination would produce numbers, and they would not be evidence about a
continuous model.

So layer 2 perturbs along paths the model actually contains:

```
affine     dP_t/dP = 1 + t·s          (a density while t·s > −1)
exp_tilt   dP_t/dP = e^{t·s} / E_P[e^{t·s}]
```

Both have score `s` at `t = 0`, so pathwise differentiability gives the
inner-product form `dΨ/dt|₀ = ⟪φ, s⟫ = ∫ φ·s dP`. Both layers also check
`E_P[φ] = 0`.

The two checks catch different errors, which is why both are run:

* a **constant offset** breaks mean-zero;
* a **scaling error** preserves mean-zero and is visible only to the von Mises
  identity.

## Where the score directions come from

From `spec.model.tangent`, never invented by the verifier.

A model declaring `T = span{Y − E[Y]}` is probed along exactly that one
direction. Perturbing it along anything else would be testing a *different*
statistical problem, and a "pass" there would say nothing about the declared
model. A test asserts the restricted model receives one direction while the
nonparametric model receives many.

For the nonparametric model the spanning family is deliberately mixed: low-order
monomials, cross terms, a trigonometric direction, and one discontinuous
direction (a half-space indicator) so the test is not confined to analytic
scores.

## Statuses

### Layer 1 (discrete)

`PASS` · `FAIL` · `ERROR` · `UNSUPPORTED`

`UNSUPPORTED` is structural, not a fault: the question has no meaning on a
finitely supported law. The case that produces it is a candidate whose
derivative contains a marginal density — a quantile's `f_Y(q)` — because such
a law has no Lebesgue density and the functional is not pathwise
differentiable on it. The reason is recorded, and the adjudicator then weighs
the continuous layer on its own: its `PASS` gives `NUMERICALLY_VERIFIED_ONLY`
with a warning that only one layer could run; anything less leaves the
candidate uncorroborated. A smooth estimating equation keeps this layer, with
its root counted by a Sturm sequence and, when irrational, isolated to a
certified interval in exact rational arithmetic — and `exact_arithmetic` is
then reported `False`, with the interval width, rather than rounded away.

Exact rational arithmetic throughout, so `max |E_P[φ]|` and
`max |dΨ/dt − φ|` are genuinely `0.000e+00` for a correct candidate, not
"small".

Central differences are used wherever both `±h` stay inside the model: the
truncation error is then `O(h²)`, and exactly zero for functionals quadratic in
`P` such as the variance. A plain forward difference has `O(h)` error — around
1e−4 at these step sizes — which would produce a spurious variance FAIL. Central
differences, **not** a looser tolerance, avoid that.

The comparison tolerance is not a flat constant. On each law it is scaled by the
size of the target derivative itself, measured from finite differences of Ψ and
never from the candidate, and it is never looser than the nominal `1e−6`. An
absolute threshold would accept a candidate wrong by less than it: the zero
function passes as the EIF of `1e−7·E[Y]`.

### Layer 2 (continuous)

`PASS` · `FAIL` · `UNSTABLE` · `INVALID_PATH` · `NUMERICAL_ERROR` ·
`UNSUPPORTED`

This layer is floating point, and it reports that:

* `exact_arithmetic` is hard-wired `False`, and a test asserts it.
* **The quadrature is validated before any comparison.** The law's mass must be
  1, and Ψ must agree between a 24-node and a 40-node tensor Gauss–Legendre
  rule. If it does not, the status is `UNSTABLE` — never `PASS`. A test forces a
  3-node rule and asserts the verifier declines.
* **Finite-difference behaviour is classified, not thresholded:**

  | classification | meaning | consequence |
  |---|---|---|
  | `converged` | at or below tolerance | fine |
  | `falling` | still decreasing — consistent with truncation | `UNSTABLE` if it never converges |
  | `roundoff` | small and wobbling: the float noise floor | warning, "not exactly zero" |
  | `plateau` | stuck above tolerance as `h` shrinks | **`FAIL`** |

  A plateau is the signature of a wrong candidate: the error settles on the
  constant offset between the true derivative and the candidate. What counts
  as round-off is bounded by what the quadrature itself can explain: its
  measured drift between the two rules, amplified by the finite difference,
  plus the float noise floor. A flat error above that bound is a plateau, not
  round-off, so a candidate scaled by 1.001 is refuted. The tolerance is also
  scaled by the size of the target derivative on each law, as in layer 1.
* A law that carries its own density is rebuilt on the finer rule from that
  density. A law that carries no density and is not one of the reference laws
  has no finer counterpart; convergence cannot be established, so the verifier
  returns `NUMERICAL_ERROR` rather than assuming.

## Reference laws are chosen by the model

Three per problem: flat, smooth unimodal, and genuinely **dependent** — a
candidate wrong only for dependent coordinates (the covariance failure mode)
would slip past product-form laws.

One case needs more than the default symmetric box. `ratio_of_means` carries the
model assumption `E[denominator] ≠ 0`, and on a box symmetric about the origin
*every* reference law has `E[Z] = 0` exactly, so the ratio functional is
undefined there. The reference laws therefore put the denominator coordinate on
a strictly positive interval: the test runs inside the model, not outside it.
Nothing about the candidate enters that choice.

### A law outside the estimand's domain is not a counterexample

The same problem reappears in the discrete layer, and more sharply, once the
denominator is a *covariance* rather than a coordinate mean: the uniform product
law makes every covariance exactly zero, so a Wald ratio `Cov(Y,W)/Cov(X,W)` is
undefined there. No box shift fixes that.

Such a law is **skipped**, with the reason recorded in `warnings`. The
important half of the rule is the other one: if *no* law was usable the verdict
is `ERROR`, not `PASS`: a run in which no law was usable tested nothing, so it
is not reported as a pass. Callers who know the domain can supply their own laws
with `run(..., laws=[...])`; they are checked **in addition to** the default laws
and never replace them, so membership that holds only at the caller's laws
cannot cause a projection to be skipped.

A related rule governs the tangent-space membership check on a restricted
model: if any reference law was skipped (Ψ or a law-dependent scalar undefined
there), membership is `NOT_CHECKED`, not `IN_TANGENT`. Membership on a subset of
the battery is numerical evidence; a witnessed failure on a law that did run
still wins.

## How the layers affect the verdict

* Either layer reporting `FAIL` gives `NUMERICAL_VERIFICATION_FAILED`.
* If Lean *also* passed, that becomes `INCONSISTENT_VERIFICATION_RESULTS`. A
  disagreement is a system fault and is never resolved in favour of the nicer
  answer.
* Layer 1 reporting `ERROR` while Lean passed gives
  `REQUIRED_CHECKS_INCOMPLETE` (CLI exit 24) and the candidate is withheld: the
  pipeline's contract is that every certified candidate has *also* been
  independently stress-tested, and an uncorroborated proof could be hiding a
  translation bug between the IR and the numerical layer. Nothing contradicts
  the proof, so this is an incomplete check, not an inconsistency;
  `INCONSISTENT_VERIFICATION_RESULTS` is reserved for genuine contradictions.
  See [status-axes.md](status-axes.md).
* Layer 2 reporting `UNSTABLE` / `NUMERICAL_ERROR` / `INVALID_PATH` becomes a
  **warning**, because those are statements about the integration rather than
  about the candidate; the warning appears in the report.
* `UNSUPPORTED` is reported too. `mar_mean` has no continuous evaluator (its
  indicator coordinate makes the law mixed discrete/continuous); the report says
  so rather than omitting the section.

## Mutation testing

The test suite corrupts candidates and asserts refusal: each supported family
is mutated by `+offset`, `×4/3` and `×(−1)`, and every mutation must be caught by
each layer that runs for that family.

## Running them directly

```python
from autoeif.numeric import verify_candidate
from autoeif.numeric_continuous import verify_candidate_continuous

r1 = verify_candidate(spec, candidate)
r2 = verify_candidate_continuous(spec, candidate)
print(r1.status, r1.to_dict())
print(r2.status, r2.to_dict())
```

From the pipeline, `skip_continuous=True` suppresses layer 2 — useful in tests
where only the symbolic result matters. There is no flag to suppress layer 1.
