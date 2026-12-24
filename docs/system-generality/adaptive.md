# Predictable finite-horizon sampling

The public Python path is
`autoeif.sampling_predictable.evaluate_predictable_functional`. It constructs
an exact score-space representer for arithmetic compositions of fixed-policy
means in a finite experiment with known predictable assignments. Assignment
probabilities may depend on every previous context, action and outcome and on
the current context. They remain the same functions of those arguments as the
population law varies. A table containing a fitted or current-law-dependent
probability does not satisfy that assumption merely because it contains numbers.

The exact supported experiment is

```text
L(h) = product_t p(x_t) pi_t(a_t | h_before_t, x_t) q(y_t | x_t, a_t).
```

The unknown `p` and `q` are shared across every round and history. Contexts are
fresh iid draws from `p`, outcomes have stable conditional law `q`, all declared
finite kernel cells have positive mass, and every assignment exceeds the
explicit exploration lower bound. The deterministic horizon is fixed before
observation. The declared assumptions describe a statistical model; the
software cannot establish that a real sampling mechanism obeys them.

## Modules

* `sampling_finite_contract.py` validates complete, immutable, past-only policy
  and nuisance tables.
* `sampling_finite.py` checks that the pseudo-outcome increments of the
  fixed-horizon estimator are conditionally centered. Centering conditions on
  the complete past **before** the next context is revealed; centering
  additionally on that context generally fails. The nuisance table may be
  inaccurate, but cannot depend on future observations.
* `sampling_experiment.py` constructs the legal shared-kernel directions, sums
  their scores across rounds, and solves the full finite information system for
  one fixed-policy mean.
* `sampling_predictable.py` composes named source targets arithmetically and
  provides the exact Riesz solve `solve_predictable_riesz(experiment,
  target_actions)`. That primitive checks an algebraic representation relative
  to its supplied action vector; only the evaluator binds actions to the
  original source functionals. It accepts no expected EIF and no reference
  answer as a derivative.

For each source component `k`, the original target is

```text
Psi_k(p,q) = sum_x,a,y p(x) eta_k(a|x) q(y|x,a) y.
```

The fixed target policies `eta_k` may differ. The components must have the same
actual experiment, level order, kernel roles, known behavior mapping and
horizon. Their past nuisance tables can differ because those tables affect the
fixed-horizon estimator, not this likelihood or its tangent. Observational assignment
masses in the supplied population carrier identify `q`; they never replace
`pi_t` in the experiment likelihood.

The composition is a native immutable `target.Node` with operators `const`,
`ref`, `add`, `sub`, `mul`, `div`, and bounded integer `pow`. References name
components. Symbolic arithmetic and chain differentiation are explicitly
**SymPy steps whose results are checked numerically** (see the
[trust model](../trust-model.md)).
Every original source, composition, law, score order, action vector, Gram
matrix, coefficient and candidate value is retained in the report. Division
requires a nonzero denominator at the supplied law; even a syntactically
cancelled `0/0` is refused.

## Example

Run this in the project environment. It supplies no population EIF, regression
truth or derivative formula.

```python
from fractions import Fraction as F
from itertools import product

from autoeif.numeric import DiscreteLaw
from autoeif.sampling_experiment import FiniteExperimentBudget
from autoeif.sampling_predictable import (
    PredictableComponent, PredictableFunctional,
    evaluate_predictable_functional, replay_predictable_functional,
)
from autoeif.spec import ProblemSpec
from autoeif.target import Node

cells = tuple(product((0, 1), repeat=3))


def source(horizon, eta):
    behavior, nuisance = [], []
    for t in range(1, horizon + 1):
        for past in product(cells, repeat=t - 1):
            # Outcome-adaptive: probability changes with the previous outcome.
            pi = F(1, 2) if not past else F(1, 4) + F(past[-1][2], 2)
            for x in (0, 1):
                behavior.append({"round": t, "history": list(map(list, past)),
                                 "x": x, "probabilities": [str(1-pi), str(pi)]})
            nuisance.append({"round": t, "history": list(map(list, past)),
                             "values": [{"x": x, "a": a, "value": "0"}
                                        for x, a in product((0, 1), repeat=2)]})
    return ProblemSpec.from_dict({
        "estimand": {"kind": "trajectory_policy_value", "stages": [["X", "A", "Y"]],
                     "policy": "eta", "state_measure": "counting"},
        "model": {"kind": "nonparametric", "observation": ["X", "A", "Y"]},
        "sampling_design": {
            "kind": "adaptive", "observation_unit": "round",
            "history": ["past_X", "past_A", "past_Y"], "filtration": ["past", "current"],
            "reveal_order": ["X", "A", "Y"],
            "policy": {"kind": "adaptive", "predictable": True, "definition": {
                "kind": "finite_history_v1",
                "roles": {"context": "X", "action": "A", "outcome": "Y"},
                "levels": {k: [0, 1] for k in ("context", "action", "outcome")},
                "regime": {"contexts": "fresh_iid", "outcomes": "stable_conditional"},
                "target_policy": {"id": "eta", "rows": [
                    {"x": x, "probabilities": [str(1-eta[x]), str(eta[x])]}
                    for x in (0, 1)]},
                "behavior": behavior, "nuisance": nuisance}},
            "propensity": {"knowledge": "known", "recorded": True},
            "positivity": {"declared": True, "lower_bound": "1/4"},
            "stationarity": "stationary", "horizon": {"kind": "fixed", "value": horizon},
            "stopping": {"kind": "fixed_horizon"}}})


budget = FiniteExperimentBudget(max_leaves=1024, max_basis=16, max_gram_work=30000)
expression = Node("div", (
    Node("pow", (Node("ref", name="left"),), power=2),
    Node("ref", name="right")))
for horizon in (1, 2, 3):
    for px1 in (F(1, 3), F(3, 5)):
        masses = []
        for x, a, y in cells:
            q1 = F(1+x+a, 4)
            masses.append((px1 if x else 1-px1) * F(1, 2) * (q1 if y else 1-q1))
        law = DiscreteLaw(("X", "A", "Y"), cells, tuple(masses), "example")
        functional = PredictableFunctional((
            PredictableComponent("left", source(horizon, (F(1, 3), F(2, 3)))),
            PredictableComponent("right", source(horizon, (F(3, 4), F(1, 4)))),
        ), expression)
        result = evaluate_predictable_functional(functional, law, budget=budget)
        report = result.to_dict()
        replayed = replay_predictable_functional(report, budget=budget)
        assert result.ok and replayed.representation == result.representation
        print(horizon, px1, result.target, report["verification_status"])
```

The budget bounds the **sum** of leaf and Gram work across components, not just
each individual source. Replay may use a larger adequate budget and returns the
caller's execution provenance. Saved derived values are recomputed, and editing
the candidate, source, derivative action, expression or success flags is
rejected even when a record carries plausible hashes.

## Why the experiment score and candidate differ from iid formulas

A legal local shared-kernel path has `p_e=p(1+e*u)` and `q_e=q(1+e*v)`, with
`E_p[u]=0` and `E_q[v|x,a]=0`. Full support gives a positive two-sided
neighborhood. Its trajectory score is

```text
S(h) = sum_t (u(x_t) + v(x_t,a_t,y_t)).
```

There is no assignment-policy derivative because the entire predictable
mapping is held fixed along this path. History probabilities still change;
freezing the realized histories or replacing the mapping by a marginal action
probability changes the experiment. Independent kernel parameters for each
history also change the model and its tangent.

Reference-cell contrasts span the finite centered kernel directions. With
trajectory scores `S_i`, source-derived actions `d_i` and Gram matrix
`G_ij=E_L[S_i S_j]`, the code solves `G beta=d` and constructs
`phi=sum_i beta_i S_i`. It checks centering and all action pairings exactly.
Rank deficiency is refused explicitly. In a genuinely iid specialization the
information scales by the horizon and the representer reduces to an average;
for adaptive policies the average of the pseudo-outcome increments need not
solve this system.

## Refusals and scope

Unknown or estimated assignment probabilities, nonpredictable policies,
law-dependent policy expressions, nonstationary kernels, missing exploration,
unsupported stopping times, mismatched experiments, restricted population
models and zero-support kernel faces are refused. The concrete table grammar
cannot certify that a user has honestly labeled a law-dependent or estimated
number as known and fixed. Resource exhaustion is an engineering refusal,
separate from statistical nonidentification or mathematical failure.

`PASS` here is `NUMERICALLY_VERIFIED_ONLY`, at the finite shared-kernel
experiment and source-bound action scope. It is not a sequential asymptotic EIF,
iid EIF, CLT, variance estimator, confidence interval, optional-stopping result
or evidence of true sampling assumptions. The fixed-time concentration
interval (`autoeif fixed-time-interval`) is a separate estimator and API; no
interval for a composed functional is inferred from this representation.

`predictable_score_contract(result)` and `predictable_score_artifact(result)`
provide the optional source-bound declared-score-span route. Before
generation, strict replay recomputes every original source, law, design and
derived field. The retained derivative is computed independently of the Gram
solution: each primitive uses the horizon average of
`eta(A|X)/pi_t(A|past,X)*Y - Psi`, and the composition uses its SymPy chain
partials (a compiler step checked numerically). Conditional centering and score-increment orthogonality explain its
shared-kernel derivative pairings. The candidate and this retained derivative
are generally different functions.

The adapter encodes the actual trajectory as centered one-hot coordinates,
with covariance `diag(w)-w*w^T`, and separately retains candidate and derivative
IR. It binds source, model, population point, trajectory order, score order and
coefficient arrays. `lean/proofs/FiniteScoreLift.lean` uses the projection
library for representation and membership relative to these independently
retained terms and the declared common score span. Covariance and statistical
model identification remain explicit conditional hypotheses; the Lean theorem
does not infer them from a Python numerical PASS. Generation alone is not a
kernel result. The engineering caps are 64 trajectory coordinates, 16
output coordinates, 32 scores and 200,000 covariance-pairing terms. For the
binary context/action/outcome example above, horizon two fits; horizon three is
supported numerically and the formal adapter refuses it by resource limit.

A theorem identifying the declared span with the shared-kernel
experiment tangent must retain the same kernels across histories. The
retained-block projection theorem explicitly leaves score attainability open
and does not discharge that obligation. The public report says
`FORMAL_VERIFICATION_UNSUPPORTED` for a full predictable-experiment model
certificate, and separately names the optional conditional-span artifact as
`NOT_RUN`. Numerical enumeration never upgrades either label. The chain
calculation from target to derivative is a compiler step checked numerically;
it has no Lean source-differentiation proof.

## Checks

The evaluator is tested against an independent original-target formula and
complete trajectory probabilities, not against the production evaluator:
horizons 1, 2 and 3, three context/outcome distributions and two genuinely
history-dependent policies; nonlinear composition, legal-path derivatives, all
score pairings, invariance under observational assignment masses, the iid
reduction, arbitrary past nuisance errors, replay and unsupported assumptions
(`tests/test_sampling_predictable.py`). Dropping the denominator chain term
changes the candidate and violates the independently computed original-target
pairing; a constant-shift candidate fails centering. A Lean test (opt-in, needs
the pinned Lean environment) covers an adaptive two-round experiment with 16
leaves, a positive conditional-span certificate, and independent
candidate-sign and retained-derivative-sign controls.
