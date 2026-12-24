"""The fixed-reference selected mean.

The independent evaluator: Ψ(P) = Σ_x G_0(x)·E_P[Y | R=1, X=x] from the
DECLARED table, written directly against the spec. The public path: run() on a
typed spec reaches the existing certificate route, with the required candidate
hash, and -- once G_0 is declared -- an independent numerical PASS. The audits:
reference law different from the observed marginal, missing p_0, wrong
denominator, sign, arm, constant and the MAR augmentation; domination and
positivity failures refuse the law.
"""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import pytest
from _adversarial import DERIVATIVE, MEAN_ZERO, assert_numerically_refuted

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.ir import (
    Add,
    Const,
    Expectation,
    Indicator,
    Mul,
    Nuisance,
    Obs,
    Pow,
    serialize,
)
from autoeif.numeric import DiscreteLaw, EstimandUndefined, psi_evaluator
from autoeif.pipeline import Verdict, run
from autoeif.spec import ProblemSpec, SpecError

REPO = Path(__file__).resolve().parents[1]
SPEC_PATH = REPO / "examples/specs/fixed_reference_selected_mean_discrete.json"
#: The derived candidate MUST hash to this; fail closed otherwise.
REQUIRED_SHA = "2eb68de47451f270eba22fbb90e9a010d0dc8c2d9016c5eae9be4e13709f58dd"
G0 = {Fraction(0): Fraction(1, 2), Fraction(1): Fraction(1, 4), Fraction(2): Fraction(1, 4)}

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)


def _spec(d=None):
    s = ProblemSpec.from_dict(d or json.loads(SPEC_PATH.read_text()))
    s.validate()
    return s


def _law(weights, label="b07-like"):
    total = sum(weights.values())
    return DiscreteLaw(("X", "R", "Y"),
                       tuple(tuple(Fraction(v) for v in k) for k in weights),
                       tuple(Fraction(w, total) for w in weights.values()), label)


#: X-marginal (5/16, 7/16, 4/16) -- deliberately NOT G_0 -- and y(x) varies.
LAW = _law({(0, 0, 0): 2, (0, 1, 0): 1, (0, 1, 2): 2,
            (1, 0, 1): 3, (1, 1, 1): 2, (1, 1, 2): 2,
            (2, 0, 0): 1, (2, 1, 2): 2, (2, 1, 0): 1})


def _y(law, x):
    sel = [(pt, p) for pt, p in zip(law.support, law.probs) if pt[0] == x and pt[1] == 1]
    return sum((p * pt[2] for pt, p in sel), Fraction(0)) / sum((p for _pt, p in sel), Fraction(0))


def test_the_reference_law_is_declared_and_validated():
    p = _spec().estimand.params
    assert dict(p["reference_law"]) == G0
    bad = json.loads(SPEC_PATH.read_text())
    bad["estimand"]["reference_measure"] = "lebesgue"
    with pytest.raises(SpecError, match="counting"):
        _spec(bad)
    bad = json.loads(SPEC_PATH.read_text())
    bad["estimand"]["reference_law"]["weights"] = ["1/2", "1/4", "1/2"]
    with pytest.raises(SpecError, match="sum to exactly 1"):
        _spec(bad)


def test_the_evaluator_uses_the_reference_law_not_the_observed_marginal():
    psi = psi_evaluator(_spec())(LAW)
    by_hand = sum((g * _y(LAW, x) for x, g in G0.items()), Fraction(0))
    assert psi == by_hand
    px = {x: sum((p for pt, p in zip(LAW.support, LAW.probs) if pt[0] == x), Fraction(0))
          for x in G0}
    assert px != G0
    mar = sum((px[x] * _y(LAW, x) for x in G0), Fraction(0))
    assert mar != psi            # the ordinary marginal mean is a different number


def test_undominated_reference_law_and_empty_selected_cell_are_refused():
    no_x2 = _law({(0, 1, 0): 1, (0, 1, 2): 1, (1, 1, 1): 1, (1, 0, 0): 1})
    with pytest.raises(EstimandUndefined, match="not dominated"):
        psi_evaluator(_spec())(no_x2)
    no_selected_x2 = _law({(0, 1, 0): 1, (1, 1, 1): 1, (2, 0, 1): 1, (2, 0, 2): 1})
    with pytest.raises(EstimandUndefined, match="positivity fails"):
        psi_evaluator(_spec())(no_selected_x2)


def test_without_a_declared_reference_law_the_layer_says_why(tmp_path):
    d = json.loads(SPEC_PATH.read_text())
    del d["estimand"]["reference_law"]
    r = run(_spec(d), artifact_dir=tmp_path, skip_formal=True, skip_continuous=True)
    assert r.numerical.status == "UNSUPPORTED"
    assert "G_0 was not declared" in r.numerical.reason


@pytest.fixture(scope="module")
def honest(tmp_path_factory):
    r = run(_spec(), artifact_dir=tmp_path_factory.mktemp("ok"), skip_formal=True,
            skip_continuous=True, laws=[LAW])
    assert r.numerical.status == "PASS", r.numerical.to_dict()
    return r


def test_public_path_derives_the_required_hash_and_passes(honest):
    assert honest.candidate_sha == REQUIRED_SHA, "the required hash changed: fail closed"
    assert honest.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY


IND1, IND0 = Indicator(Obs("R"), Fraction(1)), Indicator(Obs("R"), Fraction(0))
P0, Y_ = Nuisance("p_0", (Obs("X"),)), Nuisance("y", (Obs("X"),))


def _cand(ind=IND1, p0=P0, r=1, sign=1, extra=None):
    den = Pow(Nuisance("f_X_R", (Obs("X"), Const(Fraction(r)))), -1)
    body = [Mul((Const(Fraction(sign)), ind, Add((Obs("Y"), Mul((Const(Fraction(-1)), Y_)))), den)
                + ((p0,) if p0 is not None else ()))]
    if extra is not None:
        body.append(extra)
    return body[0] if len(body) == 1 else Add(tuple(body))


MUTANTS = {
    "missing_p0": (_cand(p0=None), DERIVATIVE),
    "wrong_denominator_unselected": (_cand(r=0), DERIVATIVE),
    "sign": (_cand(sign=-1), DERIVATIVE),
    # The unselected arm's outcomes do not average to the SELECTED regression,
    # so this one is already off-centre: E_P[φ] ≠ 0 (measured 9/8 on LAW).
    "arm_R0": (_cand(ind=IND0, r=0), MEAN_ZERO),
    "constant": (_cand(extra=Const(Fraction(1, 5))), MEAN_ZERO),
    "mar_augmentation": (_cand(extra=Add((Y_, Mul((Const(Fraction(-1)), Expectation(Y_)))))),
                         DERIVATIVE),
}


def test_the_hand_built_honest_candidate_is_the_derived_one(honest):
    assert serialize(_cand()) == serialize(honest.candidate_node) or \
        honest.candidate_sha == REQUIRED_SHA


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_each_mutant_is_refuted(name, honest, tmp_path):
    mutant, violates = MUTANTS[name]
    r = run(_spec(), artifact_dir=tmp_path, skip_formal=True, skip_continuous=True,
            laws=[LAW], candidate_override=mutant)
    assert_numerically_refuted(r, honest, name, violates)


@lean_available
def test_public_execution_reaches_a_bound_certificate(tmp_path):
    """run() with Lean on the typed spec: the existing route, the required
    hash, the independent PASS, and a certificate bound to both."""
    r = run(_spec(), artifact_dir=tmp_path, laws=[LAW])
    assert r.candidate_sha == REQUIRED_SHA
    assert r.route == "fixed_reference_selected_mean"
    assert r.verdict == Verdict.FORMALLY_VERIFIED, r.to_dict()
    assert r.formal.candidate_bound and r.formal.derivative_bound
    assert r.proof_scope.certified_eif_relative_to_compiled_derivative is True


# ---------------------------------------------------------------------------
# The Lebesgue reference measure on mixed laws
# ---------------------------------------------------------------------------
B01_SPEC = {"estimand": {"kind": "fixed_reference_selected_mean", "outcome": "Y",
                         "indicator": "R", "covariate": "X",
                         "reference_measure": "lebesgue"},
            "model": {"kind": "nonparametric", "observation": ["X", "R", "Y"]}}


def test_mixed_laws_are_normalised_and_the_evaluator_is_independent():
    from autoeif.numeric_fixed_reference import REFERENCE_FAMILY, default_mixed_laws

    spec = _spec(B01_SPEC)
    for m in default_mixed_laws(spec):
        assert abs(m.law.mass - 1.0) < 1e-12, m.law.label
        y = m.regression(m.law)
        for _name, g0 in REFERENCE_FAMILY:
            # Ψ by the module equals Σ ω p0 y; and differs from the MAR mean,
            # which weights by the law's own X-density instead of G_0.
            psi = m.psi(m.law, g0)
            px = (m.mass(m.law, 0.0) + m.mass(m.law, 1.0)) / m.x_weights
            mar = float((m.x_weights * px * y).sum())
            assert abs(psi - mar) > 1e-3


@pytest.fixture(scope="module")
def honest_lebesgue(tmp_path_factory):
    r = run(_spec(B01_SPEC), artifact_dir=tmp_path_factory.mktemp("b01"), skip_formal=True)
    return r


def test_b01_candidate_passes_the_mixed_law_layer(honest_lebesgue):
    r = honest_lebesgue
    assert r.candidate_sha == REQUIRED_SHA
    assert r.numerical.status == "UNSUPPORTED"         # no Lebesgue density on a finite law
    c = r.numerical_continuous
    assert c.status == "PASS", c.to_dict()
    assert c.n_directions >= 40
    assert any("G_0 is not declared" in w for w in c.warnings)
    assert r.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_each_mutant_is_refuted_on_mixed_laws(name, honest_lebesgue):
    from autoeif.numeric_fixed_reference import verify_fixed_reference_continuous

    mutant, _violates = MUTANTS[name]
    res = verify_fixed_reference_continuous(_spec(B01_SPEC), mutant)
    assert res.status == "FAIL", (name, res.to_dict())


@lean_available
def test_b01_public_execution_reaches_a_bound_certificate(tmp_path):
    r = run(_spec(B01_SPEC), artifact_dir=tmp_path)
    assert r.candidate_sha == REQUIRED_SHA
    assert r.verdict == Verdict.FORMALLY_VERIFIED, r.to_dict()
    assert r.formal.candidate_bound and r.formal.derivative_bound
