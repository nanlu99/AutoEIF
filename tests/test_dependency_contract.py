"""What a derivation depended on must be reachable from its result.

``provenance`` records which sources the target
varies with and which head contributed each; ``density_bindings`` records what
every generated density head MEANS -- coordinate order, which coordinates were
integrated out, the base density, the dominating measure; ``conditions``
records the typed obligations. If none of it is reachable from the result, a
measurement can report that a formula matched its reference while saying nothing
about what the formula is a function of.

``EIFResult.dependency_contract`` exposes this record. These tests pin
that it reports what the derivation actually found and does not invent
dependence, and -- the part that matters for honesty -- that an absent contract
reads as absent rather than as "nothing depends on P".

Scope, stated because a complete contract is easy to over-read: declared
provenance is visible bookkeeping, not proved exogeneity or independence, and
says nothing about path admissibility, integrability or model efficiency.
"""
from __future__ import annotations

import sympy as sp

from autoeif import RV, E, Estimand, Nuisance, Prob, derive
from autoeif.result import EIFResult


def mean_contract():
    Y = RV("Y", continuous=True)
    return derive(Estimand(E(Y))).dependency_contract()


def test_a_real_derivation_reports_a_contract():
    c = mean_contract()
    assert c["available"] is True
    assert c["schema"] == EIFResult.CONTRACT_SCHEMA


def test_the_mean_varies_with_the_law_and_says_which_head_carried_it():
    c = mean_contract()
    assert c["varies_with_P"] is True
    assert any(s.startswith("law:") for s in c["sources"]), c["sources"]
    # by_head attributes the dependence to a named head rather than asserting
    # it globally, which is what makes the record checkable.
    assert c["by_head"], "no head was credited with the dependence"


def test_a_result_with_no_provenance_reports_unavailable_not_independent():
    """The distinction that matters: 'we did not record it' must never render
    as 'it does not depend on P'."""
    empty = EIFResult(raw=sp.Symbol("x"), estimand=None, nuisances=[])
    c = empty.dependency_contract()
    assert c["available"] is False
    assert c["varies_with_P"] is False
    assert c["sources"] == []


def test_unresolved_obligations_are_listed_separately_from_assumptions():
    """An obligation nobody discharged is not the same object as a sentence in
    the assumptions list, and a grader must be able to read them apart."""
    c = mean_contract()
    assert "unresolved_obligations" in c
    assert isinstance(c["unresolved_obligations"], list)
    assert isinstance(c["assumptions"], list)


def test_the_contract_is_json_serialisable():
    """It is written into shards and reports, so it cannot carry SymPy
    objects that only repr() usefully."""
    import json

    json.dumps(mean_contract())


def test_a_conditional_estimand_records_its_density_bindings():
    """A derivation that synthesises density heads must say what they mean:
    the names alone (f_X_R, f_R, ...) do not recover coordinate order, the
    integrated-out coordinates, the base density or the dominating measure."""
    Y = RV("Y", continuous=True)
    R = RV("R", continuous=False)
    Z = RV("Z", continuous=True)
    Rs, Zs = R.symbol(), Z.symbol()
    psi = Estimand(E(E(Y | (sp.Eq(Rs, 1), Zs)), over=(Z,)))
    res = derive(psi, nuisances=[
        Nuisance("mu", E(Y | (sp.Eq(Rs, 1), Zs))),
        Nuisance("pi", Prob(sp.Eq(Rs, 1), given=(Zs,))),
    ])
    c = res.dependency_contract()
    assert c["available"] is True
    assert c["varies_with_P"] is True
    # Every binding renders to a string, so the record survives serialisation.
    assert all(isinstance(v, str) for v in c["density_bindings"].values())


def test_the_contract_makes_no_efficiency_or_integrability_claim():
    """Guard against the contract being read as more than bookkeeping."""
    c = mean_contract()
    for forbidden in ("efficient", "integrable", "admissible", "certified",
                      "verified", "proved"):
        assert forbidden not in set(c)


# ------------------------------------------- drivers that bypass the engine

def test_a_driver_that_bypasses_the_engine_does_not_release_a_literal():
    """Routes that do not go through the ordinary lower/diff/sift/refold pipeline
    expose no expression to take a dependency contract from. The stationary-operator
    driver (average reward, gamma = 1) is such a route: it returns no hard-coded
    literal; it is refused, so there is no result whose contract could be misread
    as independence from P."""
    import pytest

    from autoeif.mdp.average_reward import average_reward_dr_ope_model

    model = average_reward_dr_ope_model()
    with pytest.raises(ValueError, match="average-reward"):
        derive(model.estimand)


def test_f04_carries_a_dependency_contract():
    """the discounted value is derived through its Bellman fixed point, so its
    record names what it depends on -- the law and the two declared fixed objects --
    and what every introduced name denotes."""
    import sympy as sp

    from autoeif.mdp.infinite_horizon import infinite_horizon_dr_ope_model
    from autoeif.symbols import reset_registry

    reset_registry()
    model = infinite_horizon_dr_ope_model(gamma=sp.Rational(9, 10))
    c = derive(model.estimand).dependency_contract()
    assert c["available"] is True and c["varies_with_P"] is True
    assert c["sources"] == ["fixed:nu0", "fixed:pi_e", "law:P"]
    assert set(c["fixed_point_bindings"]) == {"q", "v", "d_e", "d_S", "w", "eta"}
    assert "f_S_A" in c["density_bindings"]


def test_an_unavailable_contract_says_why():
    """`available: false` with no explanation is not usable evidence.

    A reader must be able to tell "this route does not record dependence" from
    "this target genuinely depends on nothing". The second reading would be
    badly wrong for the two special drivers, so the absence carries a reason.
    """
    empty = EIFResult(raw=sp.Symbol("x"), estimand=None, nuisances=[])
    c = empty.dependency_contract()
    assert c["available"] is False
    assert c["reason"], "an unavailable contract gave no reason"
    assert "provenance" in c["reason"]


def test_an_available_contract_carries_no_spurious_reason():
    c = mean_contract()
    assert c["available"] is True
    assert c["reason"] == ""
