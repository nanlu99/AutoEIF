"""Case checks of g-formula stratum handling for the literature cases A10-A13, B02, B03.

Checked here: confounded heterogeneous-effect laws, nonconstant propensity,
positivity failure, swapped arms, missing residual term, wrong conditioning
law, and the tower identity with a nontrivial inner expectation.
Each is pinned here against a law built to make it bite, with a property test
that the law really has the feature (a confounded law that is not confounded
would make every check below vacuous).

Checks covered elsewhere are not repeated: MAR sign/denominator/plug-in/constant
mutants (numeric and Lean) live in ``test_verification_mar.py``; contrast
dropped-arm/sign/scale/offset Lean attacks and the binding equations in
``test_aipw_arms_contrasts.py``; the B02 lift in ``test_lift.py``.
"""
from __future__ import annotations

from fractions import Fraction

import pytest
from _adversarial import DERIVATIVE, assert_numerically_refuted

from autoeif.ir import (
    Add,
    CondExp,
    Const,
    Expectation,
    Indicator,
    IRNode,
    Mul,
    Nuisance,
    Obs,
    Pow,
    ScalarParam,
)
from autoeif.numeric import DiscreteLaw, EstimandUndefined, psi_evaluator
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec

H = Fraction(1, 2)


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


def _arm_spec(level):
    return {"estimand": {"kind": "potential_outcome_mean", "outcome": "Y",
                         "treatment": "X", "covariate": "Z", "level": level},
            "model": {"kind": "nonparametric", "observation": ["Y", "X", "Z"]}}


ATE = {"estimand": {"kind": "ate", "outcome": "Y", "treatment": "X",
                    "covariate": "Z", "levels": [1, 0]},
       "model": {"kind": "nonparametric", "observation": ["Y", "X", "Z"]}}
MAR = {"estimand": {"kind": "mar_mean", "outcome": "Y", "indicator": "X",
                    "covariate": "Z"},
       "model": {"kind": "nonparametric", "observation": ["Y", "X", "Z"]}}
TOWER = {"estimand": {"kind": "iterated_mean", "of": "Y", "given": "Z"},
         "model": {"kind": "nonparametric", "observation": ["Y", "Z"]}}

# ---------------------------------------------------------------------------
# The audit law: confounded, heterogeneous effect, nonconstant propensity
# ---------------------------------------------------------------------------
#: P(Z = z), P(X = 1 | Z = z), and the two outcome values (each w.p. 1/2) of Y
#: given (X, Z). Z raises both the treatment probability and the outcome, so
#: the naive contrast is confounded; the effect m1 - m0 = 1, 2, 3 grows with z.
P_Z = {0: Fraction(3, 10), 1: Fraction(4, 10), 2: Fraction(3, 10)}
PI = {0: Fraction(1, 5), 1: Fraction(1, 2), 2: Fraction(4, 5)}
Y_GIVEN = {(0, 0): (0, 1), (1, 0): (1, 2),
           (0, 1): (0, 2), (1, 1): (2, 4),
           (0, 2): (1, 3), (1, 2): (4, 6)}


def _law(pi=PI, p_z=P_Z, y_given=Y_GIVEN, label="confounded-heterogeneous"):
    support, probs = [], []
    for z, pz in p_z.items():
        for x in (0, 1):
            px = pi[z] if x == 1 else 1 - pi[z]
            for y in y_given[(x, z)]:
                if pz * px == 0:
                    continue
                support.append((Fraction(y), Fraction(x), Fraction(z)))
                probs.append(pz * px * H)
    return DiscreteLaw(("Y", "X", "Z"), tuple(support), tuple(probs), label)


LAW = _law()


def _m(x, z):
    a, b = Y_GIVEN[(x, z)]
    return Fraction(a + b, 2)


def test_the_audit_law_has_every_feature_it_is_used_for():
    """If any of these failed, the mutation checks below would test nothing."""
    assert len(set(PI.values())) == 3                       # nonconstant propensity
    assert all(0 < p < 1 for p in PI.values())              # overlap
    tau = {z: _m(1, z) - _m(0, z) for z in P_Z}
    assert len(set(tau.values())) == 3                      # heterogeneous effect
    ate = sum(P_Z[z] * tau[z] for z in P_Z)
    p1 = sum(P_Z[z] * PI[z] for z in P_Z)
    naive = (sum(P_Z[z] * PI[z] * _m(1, z) for z in P_Z) / p1
             - sum(P_Z[z] * (1 - PI[z]) * _m(0, z) for z in P_Z) / (1 - p1))
    assert naive != ate                                      # confounded
    assert psi_evaluator(_spec(ATE))(LAW) == ate
    # And the arm functionals are the g-formula, not the observed arm means.
    assert psi_evaluator(_spec(_arm_spec(1)))(LAW) == sum(P_Z[z] * _m(1, z) for z in P_Z)


# ---------------------------------------------------------------------------
# The derived candidates pass on it
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("label,d", [("A11_arm1", _arm_spec(1)), ("arm0", _arm_spec(0)),
                                     ("A12_ate", ATE), ("A10_mar", MAR)])
def test_the_derived_candidate_passes_on_the_audit_law(label, d, tmp_path):
    r = run(_spec(d), artifact_dir=tmp_path, skip_formal=True, laws=[LAW])
    assert r.numerical.status == "PASS", (label, r.numerical.failures, r.numerical.reason)
    assert r.numerical.n_directions > 0


# ---------------------------------------------------------------------------
# Mutants, built from the arm formula rather than by surgery on a derived form
# ---------------------------------------------------------------------------
def _ind(a):
    return Indicator(Obs("X"), Fraction(a))


def _arm_phi(a, *, pi=None, m=None, residual=True, names=("pi{}", "m{}", "psi_{}")):
    pi = pi if pi is not None else Nuisance(names[0].format(a), (Obs("Z"),))
    m = m if m is not None else Nuisance(names[1].format(a), (Obs("Z"),))
    psi = ScalarParam(names[2].format(a))
    terms = [m, Mul((Const(Fraction(-1)), psi))]
    if residual:
        terms = [Mul((_ind(a), Add((Obs("Y"), Mul((Const(Fraction(-1)), m)))),
                      Pow(pi, -1)))] + terms
    return Add(tuple(terms))


def _neg(g):
    return Mul((Const(Fraction(-1)), g))


def _ate(phi1, phi0):
    return Add((phi1, _neg(phi0)))


#: P(X = a), the propensity under the WRONG conditioning law (no Z).
def _marginal_pi(a):
    return Expectation(_ind(a))


#: E[Y | X = a], the outcome regression under the WRONG conditioning law.
def _marginal_m(a):
    return Mul((Expectation(Mul((_ind(a), Obs("Y")))), Pow(Expectation(_ind(a)), -1)))


_MAR_NAMES = ("pi", "mu1", "psi_plug")

MUTANTS = {
    # spec, honest (for the sanity check), mutant, obligation it breaks
    "ate_swapped_arms": (ATE, _ate(_arm_phi(1), _arm_phi(0)),
                         _ate(_arm_phi(0), _arm_phi(1)), DERIVATIVE),
    "ate_missing_residual": (ATE, _ate(_arm_phi(1), _arm_phi(0)),
                             _ate(_arm_phi(1, residual=False), _arm_phi(0, residual=False)),
                             DERIVATIVE),
    "ate_wrong_propensity_law": (ATE, _ate(_arm_phi(1), _arm_phi(0)),
                                 _ate(_arm_phi(1, pi=_marginal_pi(1)),
                                      _arm_phi(0, pi=_marginal_pi(0))), DERIVATIVE),
    "ate_wrong_regression_law": (ATE, _ate(_arm_phi(1), _arm_phi(0)),
                                 _ate(_arm_phi(1, m=_marginal_m(1)),
                                      _arm_phi(0, m=_marginal_m(0))), DERIVATIVE),
    "arm1_missing_residual": (_arm_spec(1), _arm_phi(1),
                              _arm_phi(1, residual=False), DERIVATIVE),
    "arm1_wrong_propensity_law": (_arm_spec(1), _arm_phi(1),
                                  _arm_phi(1, pi=_marginal_pi(1)), DERIVATIVE),
    "mar_wrong_propensity_law": (MAR, _arm_phi(1, names=_MAR_NAMES),
                                 _arm_phi(1, pi=_marginal_pi(1), names=_MAR_NAMES),
                                 DERIVATIVE),
    "mar_wrong_regression_law": (MAR, _arm_phi(1, names=_MAR_NAMES),
                                 _arm_phi(1, m=_marginal_m(1), names=_MAR_NAMES),
                                 DERIVATIVE),
}


@pytest.fixture(scope="module")
def honest_runs(tmp_path_factory):
    out = {}
    for name, (d, honest, _mut, _v) in MUTANTS.items():
        r = run(_spec(d), artifact_dir=tmp_path_factory.mktemp(name), skip_formal=True,
                laws=[LAW], candidate_override=honest)
        assert r.numerical.status == "PASS", (name, r.numerical.failures)
        out[name] = r
    return out


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_each_mutant_is_refuted_on_the_audit_law(name, honest_runs, tmp_path):
    d, _honest, mutant, violates = MUTANTS[name]
    r = run(_spec(d), artifact_dir=tmp_path, skip_formal=True, laws=[LAW],
            candidate_override=mutant)
    assert_numerically_refuted(r, honest_runs[name], name, violates)


def test_the_wrong_propensity_law_is_invisible_without_confounding_of_treatment(tmp_path):
    """Why the audit law's propensity must vary: under a CONSTANT propensity
    P(X=1|Z) = P(X=1), the marginal-propensity mutant IS the honest candidate,
    and no law of that kind can refute it."""
    flat = _law(pi={z: H for z in P_Z}, label="randomised")
    mutant = _arm_phi(1, pi=_marginal_pi(1))
    r = run(_spec(_arm_spec(1)), artifact_dir=tmp_path, skip_formal=True,
            laws=[flat], candidate_override=mutant)
    assert r.numerical.status == "PASS", r.numerical.failures


# ---------------------------------------------------------------------------
# Positivity failure: the law is outside the estimand's domain
# ---------------------------------------------------------------------------
#: At z = 2 everyone is treated: P(X = 0 | Z = 2) = 0 with P(Z = 2) > 0.
NO_OVERLAP = _law(pi={0: Fraction(1, 5), 1: H, 2: Fraction(1)}, label="no-overlap")


@pytest.mark.parametrize("d", [ATE, _arm_spec(0)])
def test_positivity_failure_is_refused_not_given_a_value(d, tmp_path):
    with pytest.raises(EstimandUndefined, match="positivity fails at Z = 2"):
        psi_evaluator(_spec(d))(NO_OVERLAP)
    r = run(_spec(d), artifact_dir=tmp_path, skip_formal=True, laws=[NO_OVERLAP])
    assert r.numerical.status != "PASS"
    assert "undefined at every law" in r.numerical.reason


def test_the_treated_arm_is_still_identified_without_control_overlap(tmp_path):
    """Positivity is per arm: Ψ_1 needs P(X=1|Z) > 0 only."""
    assert psi_evaluator(_spec(_arm_spec(1)))(NO_OVERLAP) > 0
    r = run(_spec(_arm_spec(1)), artifact_dir=tmp_path, skip_formal=True,
            laws=[NO_OVERLAP])
    assert r.numerical.status == "PASS", r.numerical.failures


def test_mar_positivity_failure_is_refused():
    no_response = _law(pi={0: Fraction(1, 5), 1: H, 2: Fraction(0)}, label="never-observed")
    with pytest.raises(EstimandUndefined, match="positivity fails at Z = 2"):
        psi_evaluator(_spec(MAR))(no_response)


# ---------------------------------------------------------------------------
# Tower identity with a nontrivial inner expectation (A13)
# ---------------------------------------------------------------------------
#: E[Y | Z] = 1/2, 3/2, 3 is nonconstant, and Var(Y | Z) > 0 in every stratum.
TOWER_LAW = DiscreteLaw(
    ("Y", "Z"),
    tuple((Fraction(y), Fraction(z)) for z, ys in ((0, (0, 1)), (1, (1, 2)), (2, (2, 4)))
          for y in ys),
    tuple(Fraction(1, 6) for _ in range(6)), "tower")


def test_the_tower_law_has_a_nontrivial_inner_expectation():
    inner = {z: Fraction(sum(y for y, zz in TOWER_LAW.support if zz == z), 2)
             for z in (0, 1, 2)}
    assert len(set(inner.values())) == 3
    assert all(len({y for y, zz in TOWER_LAW.support if zz == z}) == 2 for z in inner)


def test_the_tower_collapses_and_the_inner_only_candidate_is_refuted(tmp_path):
    """E[E[Y|Z]] = E[Y]: the EIF is Y − ψ. A derivation that kept only the
    inner expectation, E[Y|Z] − ψ, is still mean-zero; only the derivative
    identity on a law with within-stratum variation catches it."""
    spec = _spec(TOWER)
    honest = run(spec, artifact_dir=tmp_path / "ok", skip_formal=True, laws=[TOWER_LAW])
    assert honest.numerical.status == "PASS", honest.numerical.failures
    node: IRNode = honest.candidate_node
    assert Obs("Y") in _atoms(node) and not any(isinstance(a, CondExp) for a in _atoms(node))
    inner_only = Add((CondExp(Obs("Y"), ("Z",)), _neg(Expectation(Obs("Y")))))
    r = run(spec, artifact_dir=tmp_path / "bad", skip_formal=True, laws=[TOWER_LAW],
            candidate_override=inner_only)
    assert_numerically_refuted(r, honest, "tower_inner_only", DERIVATIVE)


def _atoms(node):
    out = [node]
    for c in node.children():
        out.extend(_atoms(c))
    return out
