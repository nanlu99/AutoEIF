"""Factory-output shape tests for the MDP DR-OPE add-on.

The factory ``mdp_dr_ope_model(horizon=2)`` must produce an
``Estimand`` algebraically equal to the manual construction in
``tests/cases/test_case_mdp_dr_ope.py::_build_mdp_dr_ope`` and expose
named ``Nuisance`` handles for every nuisance the boxed
sequential-DR EIF references.
"""
import sympy as sp

from autoeif import Estimand
from autoeif.dsl import Nuisance
from autoeif.mdp import MDPModel, mdp_dr_ope_model


def test_factory_returns_mdpmodel_with_h2_estimand():
    m = mdp_dr_ope_model(horizon=2)
    assert isinstance(m, MDPModel)
    assert len(m.S_list) == 2 and len(m.A_list) == 2
    assert isinstance(m.estimand, Estimand)
    # The factory must register named handles for every nuisance the
    # Markov model's EIF references (Kallus and Uehara's Markov model at two stages,
    # Theorem 3): the behaviour policies and Markov ratios, the regressions
    # Q_t(s_t, a_t), the values V_t(s_t) (the root named U) and the projection's
    # μ_1(s_1, a_1) = E[ρ_0 ρ_1 | s_1, a_1]. The unprojected names (Q, V,
    # EV_S0A0, EV_t) are not registered.
    expected = {
        "pi_b_0", "pi_b_1",
        "rho_0", "rho_1",
        "Q_0", "Q_1",
        "U", "V_1",
        "mu_1",
    }
    assert set(m.nuisances) == expected, (
        f"missing: {expected - set(m.nuisances)}; "
        f"unexpected: {set(m.nuisances) - expected}"
    )
    for v in m.nuisances.values():
        assert isinstance(v, Nuisance)


def test_factory_estimand_matches_existing_test_construction():
    """Factory output must equal the manual construction at
    tests/cases/test_case_mdp_dr_ope.py:37-119::_build_mdp_dr_ope."""
    from cases.test_case_mdp_dr_ope import _build_mdp_dr_ope

    *_rvs, _pi_e, manual_psi = _build_mdp_dr_ope()
    factory_psi = mdp_dr_ope_model(horizon=2).estimand
    diff = sp.simplify(factory_psi.expr - manual_psi.expr)
    assert diff == 0, f"factory diverges from manual construction: {diff}"


def test_public_surface_exports_mdp_factory():
    import autoeif
    assert autoeif.mdp_dr_ope_model is mdp_dr_ope_model
    assert autoeif.MDPModel is MDPModel
    assert hasattr(autoeif, "mdp_dr_ope_identities")
    assert hasattr(autoeif, "mdp_dr_ope_textbook_form")


def test_identity_bundle_is_a_list_of_ModelIdentity():
    from autoeif import ModelIdentity
    from autoeif.mdp._identities import (
        mdp_dr_ope_identities,
        mdp_dr_ope_textbook_form,
    )

    m = mdp_dr_ope_model(horizon=2)
    bundle = mdp_dr_ope_identities(model=m)
    textbook = mdp_dr_ope_textbook_form(model=m)
    assert isinstance(bundle, list)
    assert all(isinstance(x, ModelIdentity) for x in bundle)
    assert isinstance(textbook, list)
    assert all(isinstance(x, ModelIdentity) for x in textbook)

    # MDPModel.identities() returns the concatenation. ModelIdentity is a
    # frozen dataclass holding a closure, so two independent factory
    # calls produce non-`==` instances; the comparison is structural on the
    # description / assumptions metadata instead.
    combined = m.identities()
    assert len(combined) == len(bundle) + len(textbook)
    expected_descs = [i.description for i in (*bundle, *textbook)]
    assert [i.description for i in combined] == expected_descs
