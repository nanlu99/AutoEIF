# Adding an IR primitive

Many families that are not supported need a canonical-IR primitive that does not
exist yet. This page is the checklist for adding one, two completed instances
(`Step`, `Density`), and the gaps that remain for the primitives that block the
most estimands.

## The rule

> **Do not introduce a node that has symbolic syntax but no semantics.**

A primitive that parses and renders but cannot be evaluated, differentiated, or
translated to Lean turns an `UNSUPPORTED` result into a silent gap. Every
item below is required before a primitive is considered added.

## Checklist

| # | Requirement | Where |
|---|---|---|
| 1 | typed IR node with `serialize()` and `children()` | `src/autoeif/ir.py` |
| 2 | conversion from SymPy, whitelisted | `ir.from_sympy` / `_convert` |
| 3 | safe input syntax — structure, never expression text | `src/autoeif/spec.py` |
| 4 | discrete evaluation semantics | `numeric.eval_ir` |
| 5 | continuous evaluation semantics | `numeric_continuous.eval_ir_continuous` |
| 6 | symbolic derivative rule | `_pipeline/engine.py`, `_pipeline/sifter.py` |
| 7 | Lean rendering | `formal/lean_codegen.lean_expr` |
| 8 | ω-dependence classification | `formal/integral_linearity.is_omega_free` |
| 9 | formal side conditions, stated | `formal/routes.py` assumptions |
| 10 | normalisation behaviour | `normalize.py` |
| 11 | report rendering | `report.py`, `report_pdf.py` |
| 12 | positive test, negative test, round-trip, mutation | `tests/` |

Item 8 is easy to miss and fails loudly: `is_omega_free` raises
`LinearityError` on an unknown node rather than guessing, which is the correct
behaviour — guessing wrong would generate an unsound linearity lemma.

## `Step`

`Step` is the IR node for the CDF indicator and lives in `src/autoeif/ir.py`:

```python
class Step(IRNode):
    """``1{arg >= 0}`` — a threshold (order) event."""
```

It is deliberately kept separate from `Indicator`, which is an *equality* event
on a discrete coordinate: the two render differently in Lean and carry different
measurability side conditions. It is reached from a spec through the `cdf`
estimand kind, as data (`of`, `at`), never as free expression syntax — and `at`
must be an exact rational.

`Step` fills in every row of the checklist:

| # | Where `Step` discharges it |
|---|---|
| 1 | `ir.Step`, with `serialize()` = `(step …)` and `children()` |
| 2 | `ir._convert`: `Heaviside(x, 1)` becomes `Step`, `Heaviside(x, 0)` the separate `StrictStep` (`1{x > 0}`); any other value at zero is refused rather than coerced: `Heaviside with value 1/2 at zero is a third function, distinct from Step (1{arg >= 0}) and StrictStep (1{arg > 0}); …` |
| 3 | `spec.py`'s `cdf` kind — structure, not text |
| 4 | `numeric.eval_ir`: `1` if `arg ≥ 0` else `0`, in exact rationals |
| 5 | `numeric_continuous.eval_ir_continuous`, vectorised |
| 6 | the ordinary Gâteaux path — `pipeline` lowers the CDF to `E[Heaviside(q − Y, 1)]` and the engine and sifter differentiate it |
| 7 | `formal.lean_codegen`, as `(if (0:ℝ) ≤ … then 1 else 0)` — a branch rather than `Set.indicator`, so `ring` can treat it as an atom and the measurability rides on the `MemLp` hypothesis |
| 8 | `formal.integral_linearity.is_omega_free` |
| 9 | route assumptions, via the `cdf` representer in `formal/routes.py` |
| 10 | nothing needed — `normalize.py` works on SymPy and is generic over `Expectation` |
| 11 | `report.py` prints the serialised canonical node |
| 12 | `tests/test_cdf.py`, including a `#print axioms` check and refused mutations |

**`Step` alone does not reach survival functionals.** `Step` is also the at-risk
indicator `1{T ≥ t}`, and there the *threshold convention* matters. A Cox derivation produces both conventions:
`_pipeline/compiler._heaviside_weight` writes a non-strict order relation with
the closed convention `Heaviside(·, 1)`, but on a continuous coordinate (where the
boundary is null) uses SymPy's bare `Heaviside(T − t)`, i.e.
`Heaviside(T − t, 1/2)`, while the CDF path constructs `Heaviside(q − Y, 1)`
explicitly. Those are different
functions on the boundary and the IR refuses to conflate them. Reconciling it
needs a continuity-aware normalisation step, not a wider IR. (The typed Cox
kinds have their own routes; see the [estimand corpus](estimand-corpus.md).)

## Known gaps

### Conditional expectation: row 8 open

`CondExp` is supported:

```
ir.CondExp(ir.Obs("Y"), ("Z",))          serialize → (E| (Z) (obs Y))
ir.from_sympy(Expectation(Y, Z_star))                → (E| (Z) (obs Y))
lean_codegen.lean_expr(CondExp)
    → ((P[fun ω' => (Y ω') | (MeasurableSpace.comap (fun ω' => (Z ω')) inferInstance)]) ω)
```

`CondExp` is a separate constructor from `Expectation` on purpose: `E_P[Y]` is a
number and `E_P[Y | σ(Z)]` is a random function, and a node that conflates them
turns a function into a scalar somewhere downstream with a plausible-looking
formula on the other side. `given` names **coordinates**, so it denotes a
sigma-algebra; conditioning on an *event* is still refused by name —

```
unsupported construct Expectation (Expectation(Y, Eq(R, 1))): conditioning on
the event Eq(R, 1) is not a sigma-algebra
```

— the distinction between a coordinate and an event.

Rows discharged: 1, 2, 4 (`numeric.eval_ir`), 5
(`numeric_continuous.eval_ir_continuous`), 7 (above), 12
(`tests/test_conditional_expectation_node.py`, `tests/test_hand_proofs.py`).

**Row 8 is not discharged, and it fails by design:**

```python
>>> is_omega_free(ir.CondExp(ir.Obs("Y"), ("Z",)))
LinearityError: unknown IR node for ω-dependence: CondExp
```

That refusal is the correct behaviour — guessing would generate an unsound
linearity lemma — but it means a candidate containing a `CondExp` cannot reach
any route that decomposes through `integral_linearity`. Closing the gap needs
an ω-dependence rule for `CondExp`, not a new node.

Row 3 is partly discharged: `expected_conditional_variance` is a
`SUPPORTED_ESTIMANDS` kind (`Ψ(P) = E_P[(Y − E_P[Y | Z])²]`). What the gap
blocks:

* the **covariate-adjusted** LATE/Wald ratio — a ratio of *conditional* moments
  (see the next section);
* symbolic projection onto a compiled factorised tangent space, whose blocks are
  `E[f | v₁…v_j] − E[f | v₁…v_{j−1}]`. `project_symbolic` returns this node
  (via `project_factorized`) for the retained unrestricted blocks of a
  `factorized` tangent (see [adding-a-model.md](adding-a-model.md)); a
  `CondExp` still cannot reach a route that decomposes through
  `integral_linearity` (row 8);
* a **generic** per-stage MDP derivation through `CondExp` (`Q`, `V_t`, the
  Bellman operator); the typed off-policy kinds below have their own routes and do
  not go through it.

See [limits and planned work](ROADMAP.md).

### Ratios

**Unconditional ratios certify.** Both `ratio_of_means` and
`ratio_of_polynomials` reach the `representer_full_tangent` route: the
representer is the quotient rule applied to the two polynomial representers, and
no new IR primitive is needed.

That reaches several named estimands directly, including the unconditional
Wald/LATE ratio `Cov(Y,W)/Cov(X,W)`, the least-squares projection slope
`Cov(X,Y)/Var(X)`, and the squared coefficient of variation. They are pinned in
`tests/test_ratio_of_polynomials.py` and referenced in
[estimand-corpus.md](estimand-corpus.md).

What remains: the **covariate-adjusted** Wald ratio, which is a ratio
of conditional-moment contrasts and so waits on the conditional-expectation
atom above; and **density as a first-class nuisance** with its own regularity
conditions, which is what `∫f²` needs (see [limits and planned work](ROADMAP.md)).

A ratio is not a linear functional, so its core certificate is
representer-only: on its own it does not prove that the candidate is the EIF of
the declared functional (the end-to-end certificate, on by default, does; see
[formal-verification.md](formal-verification.md) and [trust-model.md](trust-model.md)).
The symbolic derivative Ψ→DΨ is a formal calculation by the compiler; the core
certificate starts at the compiled derivative. The end-to-end certificate
(requested by default in the CLI) proves the step in Lean along the bounded
affine score paths where it is obtained (15 basic cases and further `expression` programs; proof-task cases with an
accepted proof); where it is requested and not obtained, the report says "requested, NOT obtained" with
the reason and the step is checked numerically, with the Lean certificate starting
from the compiled derivative; see [trust-model.md](trust-model.md).

### `Density` — rows 7 and 9 discharged by refusal and by assumption

`Density(coord, at)` is the marginal Lebesgue density of ONE coordinate at a point, a functional of `P` and
therefore evaluated **from the law** by every backend, never read from a
nuisance. The `DiracDelta` itself is refused by name — a delta in a
candidate means the functional has no L² influence function — and what the
quantile actually needs is what the sifter leaves *after* the delta is
integrated against the joint density: `f_Y(q)`.

| # | Where `Density` discharges it |
|---|---|
| 1 | `ir.Density`, `(density Y (param q))` |
| 2 | `ir._convert` via an explicit `density_names` mapping; a two-argument density (a joint density at a point) and a bare `DiracDelta` are refused with reasons |
| 3 | `spec.py`'s `estimating_equation` kind — a score declared as structure; the density is never named by the user, it is produced by differentiating a threshold that moves with the parameter |
| 4 | **refused**: `numeric.eval_ir` raises `DiscreteLayerInapplicable` — a finitely supported law has no density, and the verifier reports `UNSUPPORTED` with that reason rather than a number |
| 5 | `ContinuousLaw.marginal_density`: the other coordinates integrated out of the law's own density with its rule |
| 6 | the implicit-function path in `implicit.derive_implicit`: the denominator `∂_θ E_P[U]` is passed through the same Dirac sifter as the numerator (not `simplify`, which does not preserve the closed threshold convention), and the recogniser names the surviving partial marginal |
| 7 | **refused by name**: `lean_codegen` raises `LeanRenderError` (a `RouteRefusal`, code `LEAN_RENDER_UNSUPPORTED_MARGINAL_DENSITY_AT_POINT`) — rendering it as an opaque function would hide the density-positivity hypothesis the functional needs. The one route that reaches a `Density`, `scalar_estimating_equation_threshold`, spells it as the CDF's slope at the threshold and binds it by a hypothesis. Otherwise, in `pipeline.run` this is the ordinary no-proof-route outcome (`formal_unsupported_code`), never an exception |
| 8 | `integral_linearity.is_omega_free`: free iff its point is |
| 9 | `EstimandSpec.assumptions()`: identification, `∂_θ E_P[U] ≠ 0`, and density positivity where a threshold moves — printed in every report |
| 10 | nothing needed |
| 11 | rendered as `f_Y(q)`, the registry's own spelling |
| 12 | `tests/test_estimating_equation.py`: published forms, 13 refused mutants with accepted controls, six unseen perturbations |

**The proof route, and what it leaves open.** `scalar_estimating_equation_threshold`
certifies the quantile score `c1·1{Y ≤ θ} + c0` relative to the compiled
derivative: `∂_θ E_P[U]` is bound by a `HasDerivAt` hypothesis with `A ≠ 0` (Lean
totalises `x/0`, so a certificate that omitted it would establish nothing), and
`f_Y(θ)` is spelled as the slope of the CDF of `Y` at `θ`. Not proved: the
implicit-function step (that `−L/A` is the pathwise derivative of the root) and
local identification of the root.

### Trajectory estimands

A trajectory can be the i.i.d. sampling unit: `n` independent trajectories drawn
from one MDP are `n` i.i.d. draws from the trajectory law. The dependence is
*inside* one observation, between its stages, which is the ordinary situation for
a multi-coordinate semiparametric model and is what
`model_compiler.compile_factorized` handles for `p(v₁…v_n) = ∏_j p(v_j | v₁…v_{j−1})`.

The typed kinds `trajectory_policy_value` (models `mdp` and `nmdp`, one to three
stages; one stage also on `nonparametric`) and `discounted_policy_value` (a
declared `factorized` model, Kallus and Uehara's M_3 or M_3b; the discounted
infinite horizon) each have a registered Lean route. The Markov model `mdp` conditions
`π^b(a_t | s_t)` and `p(s_{t+1} | s_t, a_t)` on a strict subset of the preceding
coordinates, which is a declared conditional independence; its tangent space is
compiled from that factorisation (see [declared DAG
models](system-generality/dag-models.md) and [models and tangent
spaces](models-and-tangent-spaces.md)), and the efficient influence function is
the projection of the unrestricted gradient onto it.

What is not covered: the average-reward case, which is refused, and Markov
models with four or more stages. In a generic derivation, per-stage conditional
expectations (`Q`, `V_t` and the Bellman operator) depend on the
conditional-expectation gap above; the typed kinds do not.
See [limits and planned work](ROADMAP.md).

## Verifying you actually added it

```bash
PYTHONPATH=src python scripts/stress_matrix.py
```

The probe for your family should move from `IR: UNSUPPORTED` to `ok`, and the
blocker line should disappear. Then run the full suite, including the mutation
tests — a new primitive that makes a wrong candidate certifiable is a
regression, not a feature.
