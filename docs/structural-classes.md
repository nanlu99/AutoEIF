# Structural classes: what triggers them, and what the compiler sees

AutoEIF recognises four structural classes. Each has a stated mathematical
criterion and a recognition rule that reads dependency structure rather than
names, and each has tests with members the literature corpus does not contain and
near-misses that must not trigger. This page states the criterion and the
structure for each; the tests named under each heading are the executable form of
the same statements.

No recognition rule consults a benchmark identifier, an expected formula or the
name of a paper. `scripts/audit_hardcoding.py` scans `src/autoeif` for case
identifiers and benchmark names in code; the identifiers that remain appear in
documentation strings, comments and explanatory messages, never in a condition.

## 1. Fixed versus P-dependent objects (provenance)

**Criterion.** Every node of a lowered estimand depends on a *set of sources*:
the law `P` (through a perturbed density atom or a registered P-functional),
a declared fixed object, or an undeclared opaque head. The pathwise derivative
acts on the first and annihilates the second. The third is not known to be
either.

**Structure read.** `autoeif.provenance.provenance_of` walks the SymPy AST.
An applied head contributes `law` if it carries a perturbation rule, `fixed:name`
if it was declared with `autoeif.Fixed`, `unknown:name` otherwise; symbols and
numbers contribute nothing; an `Expectation` atom contributes `law` whatever
its body. A node's set is the union of its children's.

**What it decides.**

* `D_P Fixed = 0` is a consequence of the declaration, not the differentiator's
  fallthrough. The engine records or refuses an *undeclared* head instead:
  permissive mode appends an explicit assumption, strict/audit/formal modes
  raise `UndeclaredProvenance`.
* The fixed-measure class -- an integral over a *continuous* coordinate whose
  integrand varies with `P` but whose measure in that coordinate does not
  (declared weight, or Lebesgue alone) -- is read off the source sets and the
  structural density degree in the coordinate. It attaches the justification
  statement of Luedtke, Carone and van der Laan (2015) to the result as a typed
  condition whose subject is the applied fixed object itself (`p_0(X)`, compared
  as data by any grader), or `Lebesgue` when no declared object supplies the
  weight.

**Members and near-misses.** `tests/test_provenance.py`: renamed weights, two
fixed objects, mixed fixed/perturbed ratios, the direct Lebesgue spelling, a
propensity in place of the regression; the near-miss in which the "fixed"
density is the law's own covariate density (the MAR mean: different
derivative, no statement), a smooth function of the data, a discrete
coordinate.

## 2. The held-parameter conditional expectation (semantic refolding)

**Criterion.** An integral whose integrand factors as `g · rho`, with `rho` a
density call whose bound positions are the integration variables, folds to
`f_C(c) · E[g(V, m) | C = c]`. Coordinates of `g` that the measure does not
carry are *parameters* of the atom -- neither integrated nor conditioned on --
and are recorded as `Held(m)`.

**Structure read.** `identities.expectation_recognition._rewrite_one`:
the measure is the density call covering the integration variables (largest
coordinate set among covering candidates); every other factor is `g`; the
held set is the registered coordinates free in `g` minus those the measure
lists. A position of the measure that is neither bound nor the coordinate's
own symbol is a *level* the density is evaluated at, and the fold conditions
on it -- but only when that level is fixed from the integral's point of view:
free of every registered coordinate and of every integration variable. A
shifted argument such as `f_{A,L}(A - delta, L)` is a *weight* the integrand
carries, never the measure; the recogniser records the position as such,
still integrates the call's bound positions out (`int f(y', a - delta, l) dy'`
is `f_{A,L}(a - delta, l)`), and refuses to condition on it. Any condition
that SymPy has already decided (`Eq(A, A - delta)` is `False` for signed
`delta`) refuses the fold outright. Two further guards: a coordinate is never held while another density in the
same integrand still carries it (that measure would be buried); and when no
single density covers the variables, the coordinates a density claims
*exclusively* are integrated first (product measures), one measure at a time,
only after every user identity has had the whole integral.

**Why it matters.** `E[g(V,m) | C]` and `E[g(V,M) | C, M]` are different
numbers whenever `V` and `M` are dependent given `C`; the tests measure that
difference on an exact finite law and on a continuous law by quadrature.

**Members and near-misses.** `tests/test_held_parameter_refolding.py`. On the
literature corpus ([estimand corpus](estimand-corpus.md)): the transported
interventional effect component (E04) folds to the published nested cross-world
form, stochastic interventional mediation (E03) to zero residual integrals, and
the two-stage incremental propensity intervention (D02) folds with the same rule
and no case-specific code.

## 3. Implicit estimating equations with P-dependent nuisances

**Criterion.** `theta(P)` is the root of `M(P, theta) = E_P[U(O, theta, eta_P)] = 0`
where `eta_P` is a collection of P-dependent, possibly parameterised, nuisance
functionals. The class is entered when the lowered score varies with `P`
(provenance), never by the name of a model.

**Two derivatives, kept apart.** `-(d_theta M)^{-1} D_P M` with

* `d_theta M` at fixed `P`, through every `theta` including those inside
  `eta_P`;
* `D_P M` at fixed `theta`, assembled by construction as `u(o*) + E_P[ D_P u ] evaluated at o*`:
  the defining relation `E_P[u] = 0` drops the centring term as a stated
  structural assumption, and the second term is the perturbation propagated
  through the nuisances, which exists only in this class.

**Structure read.** `autoeif.implicit.derive_implicit`. Parameterised nuisances
(`Nuisance(name, expr, params=(t,))`) are unfolded at call sites with
capture-avoiding renaming of the body's integration variables, and named back
structurally -- up to alpha-equivalence with the parameters as wildcards -- by
`_pipeline.refolder.name_parameterised_nuisances`.

**Members and near-misses.** `tests/test_implicit_pdependent_nuisances.py`:
the Cox score through the public surface; the unseen inverse-propensity
weighted mean, whose influence function is the augmented (AIPW) form exactly
on a finite law and whose frozen twin is the IPW form; a Jacobian test in which
`theta` inside the nuisance changes `d_theta M`; the near-miss fixed-weight
M-estimator, which leaves the class.

## 4. Sequential (longitudinal) interventions

**Criterion.** Stages `t = 1..T`, histories `H_t`, actions `A_t`, a terminal
outcome, and regimes `d_t(a_t, h_t)` (maps) or `q_t(a | h_t)` (kernels) that
may look only at the natural value and the history observed before `A_t`. The
target is the sequential regression `m_t(a_t, h_t) = E[m_{t+1}(d_{t+1}(A_{t+1},
H_{t+1}), H_{t+1}) | A_t = a_t, H_t = h_t]`, `m_{T+1} = Y`,
`theta = E[m_1(d_1(A_1, H_1), H_1)]`.

**Structure read.** `autoeif.sequential.sequential_intervention_model` checks
every regime against the coordinates observed at its stage (a map or kernel
that mentions a later covariate, a later action or the outcome is refused; a
kernel that mentions the natural value is refused; `markov=True` is sent to
the MDP constructor) and emits the recursion literally: each `m_t` is a
parameterised nuisance whose body calls `m_{t+1}` at every level of the next
action weighted by `1{d_{t+1} = a}` or `q_{t+1}(a | h)`. The treatment
mechanisms `g_t` are declared so a kernel may be a functional of them.

**Members and near-misses.** `tests/test_sequential_intervention.py`:
`T = 1, 2, 3`; static and dynamic regimes; a stochastic (incremental
propensity) kernel, shown to give exactly the same values as the corpus's
direct DSL spelling; refusals for future-looking maps and kernels.

## Verification status vocabulary

* **FORMALLY_VERIFIED** -- a Lean certificate accepted by the kernel and the
  runner audit, with the numerical layers corroborating it; what it certifies is
  stated by the proof scope.
* **NUMERICALLY_VERIFIED_ONLY** -- the independent numerical layers (exact on
  finite laws, floating point along continuous model-valid paths) did not refute
  the candidate; no certificate.
* **structurally supported** (in this page's sense; [coverage.md](coverage.md)
  uses the term in a narrower, record-based sense) -- the class is expressible and derives through
  the public route; correctness is checked as above but the verification IR
  has no constructor for the objects involved (held-parameter atoms,
  parameterised nuisances), so no formal route exists. A class that has a
  typed kind with a registered route (the Cox score, incremental propensity,
  modified treatment policy, mediation and policy-value families; see
  [formal-verification.md](formal-verification.md#proof-routes)) is certified
  through that kind instead, so the status of a class is the status of the typed
  kind it lifts to, not of its DSL spelling. The certificate is for the typed
  kind's own target and scale: the Cox score root reports the hazard ratio
  w = e^β, so its certificate is not a certificate for the coefficient β.
