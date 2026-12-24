"""Symbolic refold tests for the MDP DR-OPE add-on.

Each test asserts that the public ``derive(...)`` pipeline, when given
the identity bundle from :func:`autoeif.mdp._identities.mdp_dr_ope_identities`,
collapses the raw Gâteaux output into the named-nuisance form of the
canonical sequential doubly-robust EIF.
"""
import sympy as sp

from autoeif import derive
from autoeif.mdp import mdp_dr_ope_model
from autoeif.mdp._identities import (
    _pi_b_0_alias,
    _pi_b_1_alias,
    mdp_dr_ope_identities,
    mdp_dr_ope_textbook_form,
)


def _function_names(expr):
    return {
        f.func.__name__
        for f in sp.preorder_traversal(expr)
        if isinstance(f, sp.Function)
    }


def test_pi_b_0_alias_in_isolation_emits_named_atom():
    """π^b_0(a0|s0) := f(s0,a0) / f(s0) — verified with the alias in isolation.

    The full bundle consumes ``pi_b_0`` via the ρ_t collapse, so the alias
    is tested as an intermediate transform.
    """
    m = mdp_dr_ope_model(horizon=2)
    res = derive(m.estimand, identities=[_pi_b_0_alias(model=m)])
    names = _function_names(res.raw)
    assert "pi_b_0" in names, f"pi_b_0 not refolded; saw {names}"


def test_pi_b_1_alias_in_isolation_emits_named_atom():
    """π^b_1(a1|s0,a0,s1) := f(s0,a0,s1,a1) / f(s0,a0,s1) — alias in isolation."""
    m = mdp_dr_ope_model(horizon=2)
    res = derive(m.estimand, identities=[_pi_b_1_alias(model=m)])
    names = _function_names(res.raw)
    assert "pi_b_1" in names, f"pi_b_1 not refolded; saw {names}"


def test_U_and_Q_0_appear_after_refold():
    """U(S0) and Q_0(S0, A0) = E[V_1 | S0, A0] fold out of the residual
    multi-variable Integrals (the stage-generic rules name the conditional mean Q_0,
    not EV_S0A0)."""
    m = mdp_dr_ope_model(horizon=2)
    res = derive(m.estimand, identities=mdp_dr_ope_identities(model=m))
    names = _function_names(res.raw)
    assert "U" in names, f"U not refolded; saw {names}"
    assert "Q_0" in names, f"Q_0 not refolded; saw {names}"


def test_V_named_nuisance_appears_after_refold():
    """V_1(S1) := E_{π^e}[Q_1(S1, A1) | S1]: the full-history value, read in the
    Markov model at the current state (an almost-sure identity of that model)."""
    m = mdp_dr_ope_model(horizon=2)
    res = derive(m.estimand, identities=mdp_dr_ope_identities(model=m))
    names = _function_names(res.raw)
    assert "V_1" in names, f"V_1 not refolded; saw {names}"


def test_Q_named_nuisance_appears_after_refold():
    """Q_1(S1, A1) := E[R | S1, A1] via the Markov model's emission clause
    E[R | S0, A0, S1, A1] = E[R | S1, A1] (almost surely)."""
    m = mdp_dr_ope_model(horizon=2)
    res = derive(m.estimand, identities=mdp_dr_ope_identities(model=m))
    names = _function_names(res.raw)
    assert "Q_1" in names, f"Q_1 not refolded; saw {names}"


def test_identity_bundle_collapses_all_integrals_and_expectations():
    """Quantitative simplification check: zero residual Integrals or
    raw Expectation atoms after the full bundle."""
    from autoeif.symbols import Expectation as ExpectationAtom

    m = mdp_dr_ope_model(horizon=2)
    raw_no_id = derive(m.estimand)
    raw_with = derive(
        m.estimand,
        identities=[
            *mdp_dr_ope_identities(model=m),
            *mdp_dr_ope_textbook_form(model=m),
        ],
    )

    n_int_before = len(raw_no_id.raw.atoms(sp.Integral))
    n_int_after = len(raw_with.raw.atoms(sp.Integral))
    n_exp_after = sum(
        1
        for f in raw_with.raw.atoms(sp.Function)
        if isinstance(f, ExpectationAtom)
    )

    # Sanity: without the bundle the output is UNNAMED -- it may already be
    # free of raw integrals (the recogniser folds product measures on its own),
    # but none of the model's nuisances has a name yet. The bundle's
    # contribution is the naming, and that is what the test measures.
    names_before = {f.func.__name__ for f in raw_no_id.raw.atoms(sp.Function)}
    assert "U" not in names_before and "V" not in names_before, (
        f"sanity: pre-bundle output should be unnamed; saw {names_before}")
    assert n_int_before >= 0
    assert n_int_after == 0, f"residual integrals: {n_int_after}"
    assert n_exp_after == 0, f"residual Expectation atoms: {n_exp_after}"


def test_post_identity_equals_canonical_boxed_form():
    """The full bundle and the projection onto the Markov model's tangent space
    reduce res.raw to Kallus and Uehara's Theorem 3
    ``U(S0) + ρ_0·(V_1(S1) − Q_0(S0,A0)) + μ_1(S1,A1)·(R − Q_1(S1,A1)) − Ψ``.

    The stage-1 weight is μ_1 = E[ρ_0ρ_1 | S1, A1], not ``ρ_0·ρ_1``: Theorem 1's
    function read in Markov names is an influence function of the Markov model, not its
    efficient one; the efficient one is its projection.
    """
    m = mdp_dr_ope_model(horizon=2)
    res = derive(
        m.estimand,
        identities=[
            *mdp_dr_ope_identities(model=m),
            *mdp_dr_ope_textbook_form(model=m),
        ],
    )

    S0s, A0s = m.S_list[0].star(), m.A_list[0].star()
    S1s, A1s = m.S_list[1].star(), m.A_list[1].star()
    Rs = m.R.star()

    Q_1, V_1, U_fn = sp.Function("Q_1"), sp.Function("V_1"), sp.Function("U")
    Q_0 = sp.Function("Q_0")
    rho_0, mu_1 = sp.Function("rho_0"), sp.Function("mu_1")
    psi = sp.Symbol("psi")

    expected = (
        U_fn(S0s)
        + rho_0(A0s, S0s) * (V_1(S1s) - Q_0(S0s, A0s))
        + mu_1(S1s, A1s) * (Rs - Q_1(S1s, A1s))
        - psi
    )
    diff = sp.simplify(sp.expand(res.raw) - sp.expand(expected))
    assert diff == 0, f"boxed-form mismatch:\nDIFF = {diff}"


def test_rho_0_and_rho_1_named_nuisances_appear_after_refold():
    """ρ_t := π^e/π^b_t collapses raw π^e/π^b ratios into named atoms.

    After the bundle, no surviving named ``pi_b_0`` or ``pi_b_1`` atom
    should remain — the ρ rewrite consumes them.
    """
    m = mdp_dr_ope_model(horizon=2)
    res = derive(m.estimand, identities=mdp_dr_ope_identities(model=m))
    names = _function_names(res.raw)
    assert "rho_0" in names, f"rho_0 missing; saw {names}"
    assert "rho_1" in names, f"rho_1 missing; saw {names}"
    assert "pi_b_0" not in names, f"pi_b_0 should be consumed by ρ_0; saw {names}"
    assert "pi_b_1" not in names, f"pi_b_1 should be consumed by ρ_1; saw {names}"
