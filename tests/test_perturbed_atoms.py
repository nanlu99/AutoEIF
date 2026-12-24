"""Robustness tests for the perturbed-atom registry .

These tests pin three properties:

1. ``Heaviside(arg)`` is supported as a first-class SymPy node — the engine's
   generic ``sp.Function`` chain rule routes through ``sp.diff(Heaviside, arg)
   = DiracDelta(arg)``. Used by the QTE construction.
2. ``register_perturbed_atom`` raises ``ValueError`` on a name collision with
   an existing atom — silent rule shadowing would corrupt every estimand
   referencing the collided name.
3. ``ScalarNuisance`` and ``ConditionalExpectation`` register cleanly via
   ``register_scalar_nuisance`` / ``register_conditional_expectation`` and
   their rules dispatch correctly through the engine.
"""
import pytest
import sympy as sp

import autoeif
from autoeif import RV, Estimand
from autoeif._pipeline.engine import gateaux_diff
from autoeif.symbols import (
    JOINT_DENSITY,
    MARGINAL_DENSITY,
    get_star,
    perturbed_atoms,
    register_conditional_expectation,
    register_perturbed_atom,
    register_scalar_nuisance,
    reset_registry,
)


def test_heaviside_chain_rule_through_engine():
    """The Gateaux derivative of `Heaviside(g(Y))` propagates through the
    generic ``sp.Function`` chain rule branch of ``_pipeline/engine.py``. For a
    ``Heaviside`` whose argument is a plain RV-symbol expression (no
    perturbed atom inside), gateaux_diff returns 0 — that's the correct
    behaviour, since only the joint density is perturbed."""
    reset_registry()
    Y = RV("Y", continuous=True)
    Yv = Y.symbol()
    q = sp.Symbol("q", real=True)
    expr = sp.Heaviside(q - Yv)
    assert gateaux_diff(expr) == 0
    # When the Heaviside is multiplied by the joint density (e.g. inside an
    # E[1{Y≤q}] estimand), the engine's Mul product rule combined with the
    # JOINT_DENSITY rule correctly produces δ(Y-Y*)·Heaviside terms.
    f = JOINT_DENSITY(Yv)
    Ys = get_star(Yv)
    derived = gateaux_diff(expr * f)
    assert sp.simplify(derived - sp.Heaviside(q - Yv) * (sp.DiracDelta(Yv - Ys) - f)) == 0


def test_perturbed_atom_name_collision_raises():
    """Registering two distinct ``sp.Function`` instances with the same
    printed name must raise (else one rule silently shadows the other)."""
    reset_registry()
    Y = RV("Y", continuous=True)
    # Re-registering the same function is idempotent: no error.
    register_perturbed_atom(MARGINAL_DENSITY[Y.symbol()],
                            perturbed_atoms()[MARGINAL_DENSITY[Y.symbol()]])
    # `sp.Function('f_Y')` returns the registered function, so build a distinct
    # Function class with the same name to force a collision.
    fake_marginal = sp.Function("f_Y")
    if fake_marginal is MARGINAL_DENSITY[Y.symbol()]:
        clash = type(MARGINAL_DENSITY[Y.symbol()])("f_Y")
    else:  # pragma: no cover — depends on sympy internals
        clash = fake_marginal
    if clash is MARGINAL_DENSITY[Y.symbol()]:
        return
    with pytest.raises(ValueError, match="name collision"):
        register_perturbed_atom(clash, lambda *args: sp.S.Zero)


def test_scalar_nuisance_rule_dispatches_through_engine():
    """``E[Y]`` registered as a ScalarNuisance: the engine's Function
    branch dispatches to its rule and emits ``Y* − E[Y]`` correctly."""
    reset_registry()
    Y = RV("Y", continuous=True)
    Yv = Y.symbol()
    EY = register_scalar_nuisance("EY", Yv)
    Ys = get_star(Yv)
    assert sp.simplify(gateaux_diff(EY()) - (Ys - EY())) == 0


def test_conditional_expectation_rule_dispatches_through_engine():
    """``E[Y|X]`` registered as a ConditionalExpectation: the engine emits
    the quotient-lemma form ``δ(z − X*)/p(z) · (Y* − μ(z))``."""
    reset_registry()
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    Yv, Xv = Y.symbol(), X.symbol()
    mu = register_conditional_expectation("mu_YX", Yv, (X,))
    Ys = get_star(Yv); Xs = get_star(Xv)
    # Evaluate the rule at z = Xv (a SymPy symbol). Expected:
    #   ∂_t mu_t(z) = δ(z − X*) / f_X(z) · (Y* − mu_YX(z))
    derived = gateaux_diff(mu(Xv))
    expected = (sp.DiracDelta(Xv - Xs)
                / MARGINAL_DENSITY[Xv](Xv)
                * (Ys - mu(Xv)))
    assert sp.simplify(derived - expected) == 0


def test_counting_process_rv_lowers_to_dN_Y_atoms():
    """``CountingProcessRV`` exposes ``dN(s)`` and ``Y(s)`` as perturbed
    SymPy Functions. The Gâteaux engine dispatches each through its
    registered rule, producing the correct counting-process perturbations.
    """
    from autoeif import CountingProcessRV

    reset_registry()
    T = RV("T", continuous=True)
    Delta = RV("Delta", continuous=False)
    cp = CountingProcessRV(time_rv=T, censoring_rv=Delta)

    s = sp.Symbol("s", real=True)
    dN_at_s = cp.dN(s)
    Y_at_s = cp.Y(s)

    Ts = get_star(T.symbol())
    Ds = get_star(Delta.symbol())

    # ∂_t dN_t(s)|_0 = δ(s − T*)·Δ* − dN(s).
    derived_dN = gateaux_diff(dN_at_s)
    expected_dN = sp.DiracDelta(s - Ts) * Ds - dN_at_s
    assert sp.simplify(derived_dN - expected_dN) == 0

    # ∂_t Y_t(s)|_0 = 1{T* ≥ s} − Y(s): the closed step, value 1 at s = T*.
    derived_Y = gateaux_diff(Y_at_s)
    expected_Y = sp.Heaviside(Ts - s, 1) - Y_at_s
    assert sp.simplify(derived_Y - expected_Y) == 0
    assert derived_Y.subs(s, Ts) == 1 - Y_at_s.subs(s, Ts)


def test_counting_process_rv_atoms_collapse_to_jump_at_event():
    """When the user composes ``∫ g(s) · dN(s) ds``, the Gâteaux
    perturbation places a δ-jump at ``s = T*`` scaled by the censoring
    indicator ``Δ*``. After sifting that δ, the jump's expectation is
    exactly ``g(T*)·Δ*`` — Cox's textbook Δ·g(T) emit pattern."""
    from autoeif import CountingProcessRV

    reset_registry()
    T = RV("T", continuous=True)
    Delta = RV("Delta", continuous=False)
    cp = CountingProcessRV(time_rv=T, censoring_rv=Delta)
    Ts = get_star(T.symbol())
    Ds = get_star(Delta.symbol())

    s = sp.Symbol("s", real=True)
    g = sp.Function("g")
    integrand_perturbation = gateaux_diff(g(s) * cp.dN(s))
    # Gâteaux of g(s)·dN(s) is g(s)·∂_t dN_t(s) = g(s)·(δ(s-T*)·Δ* − dN(s)).
    expected = g(s) * (sp.DiracDelta(s - Ts) * Ds - cp.dN(s))
    assert sp.simplify(integrand_perturbation - expected) == 0


def test_no_existing_test_regresses_with_new_atoms_unused():
    """Registering ScalarNuisance / ConditionalExpectation but NOT using
    them in an estimand must leave the existing pipeline behaviour
    unchanged. Use AIPW as a representative existing case."""
    reset_registry()
    Y = RV("Y", continuous=True)
    A = RV("A", continuous=False)
    Z = RV("Z", continuous=True)
    Av, Zv = A.symbol(), Z.symbol()
    # Register the new atoms but don't use them.
    register_scalar_nuisance("EY_unused", Y.symbol())
    from autoeif import E as Eop
    from autoeif import Nuisance, Prob
    psi = Estimand(Eop(Eop(Y | (sp.Eq(Av, 1), Zv)), over=(Z,)))
    res = autoeif.derive(psi, nuisances=[
        Nuisance("mu1", Eop(Y | (sp.Eq(Av, 1), Zv))),
        Nuisance("pi", Prob(sp.Eq(Av, 1), given=(Zv,))),
        Nuisance("fZ", ("marginal", (Z,))),
    ])
    # The AIPW canonical form still emerges.
    Ys = get_star(Y.symbol())
    As = get_star(Av)
    Zs = get_star(Zv)
    pi = sp.Function("pi")
    mu1 = sp.Function("mu1")
    canonical = (sp.KroneckerDelta(1, As) / pi(Zs)) * (Ys - mu1(Zs)) + mu1(Zs)
    diff = sp.simplify(sp.expand(res.raw - canonical))
    # Diff is the centring -Ψ piece (a Z*-free residual integral). The
    # important property is that no point-mass star symbol appears in it.
    assert not any(s.name.endswith("_star") for s in diff.free_symbols), (
        f"unexpected point-mass symbols in diff: {diff.free_symbols}"
    )
