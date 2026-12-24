"""Example 5 — Potential outcome mean (AIPW) and its ATE corollary.

Reference: Hines, Dukes, Diaz-Ordaz and Vansteelandt (2022), "Demystifying statistical
learning based on efficient influence functions", The American Statistician 76(3).

    Ψ_a(P) = E_Z[ E[Y | X = a, Z] ]
    EIF    = 1{x̃=a}/π_a(z̃) · {ỹ − m_a(z̃)} + m_a(z̃) − Ψ_a(P)

ATE corollary (Ψ_2 = Ψ_1 − Ψ_0):
    EIF_ATE = φ_1(O;P) − φ_0(O;P) − Ψ_2(P),
    where φ_a is the un-centred AIPW influence
        φ_a(O;P) = 1{X=a}/f(a|Z) · (Y − m(a,Z)) + m(a,Z).
"""
import sympy as sp
from _eif_equiv import assert_canonical

import autoeif
from autoeif import RV, E, Estimand, Nuisance, Prob
from autoeif.symbols import get_star, reset_registry


def _build_arm(a_value: int):
    """Return (Y, X, Z, psi_arm, mu_arm, pi_arm, fz)."""
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=False)
    Z = RV("Z", continuous=True)
    Yv, Xv, Zv = Y.symbol(), X.symbol(), Z.symbol()

    mu = Nuisance(f"m{a_value}", E(Y | (sp.Eq(Xv, a_value), Zv)))
    pi = Nuisance(f"pi{a_value}", Prob(sp.Eq(Xv, a_value), given=(Zv,)))
    fz = Nuisance("fZ", ("marginal", (Z,)))
    psi = Estimand(E(E(Y | (sp.Eq(Xv, a_value), Zv)), over=(Z,)))
    return Y, X, Z, psi, mu, pi, fz


def _canonicalise(raw: sp.Expr, psi_sym: sp.Symbol) -> sp.Expr:
    """Replace the residual centring Integral with the scalar ``Ψ``.

    The post-refold expression has at most ONE
    residual Integral that is point-mass-free (∫ m(Z)·f_Z(Z) dZ = Ψ).
    The engine emits it with a leading ``-`` (i.e. ``-Integral(...)`` to
    play the role of ``-Ψ``). The bare Integral is substituted with
    ``+psi_sym`` so the surrounding minus sign carries through to the
    textbook ``-Ψ`` centring.
    """
    leftover = [
        it for it in raw.atoms(sp.Integral)
        if not any(s.name.endswith("_star") for s in it.free_symbols)
    ]
    assert len(leftover) <= 1, f"more than one centring Integral: {leftover}"
    if not leftover:
        return raw
    return raw.xreplace({leftover[0]: psi_sym})


def test_ex5_treated_arm_matches_textbook():
    reset_registry()
    Y, X, Z, psi, mu, pi, fz = _build_arm(1)
    res = autoeif.derive(psi, nuisances=[mu, pi, fz])
    Xs, Ys, Zs = get_star(X.symbol()), get_star(Y.symbol()), get_star(Z.symbol())

    psi_sym = sp.Symbol("psi", real=True)
    pi_fn = sp.Function("pi1"); mu_fn = sp.Function("m1")
    expected = (sp.KroneckerDelta(Xs, 1) / pi_fn(Zs)) * (Ys - mu_fn(Zs)) + mu_fn(Zs) - psi_sym

    derived = _canonicalise(res.raw, psi_sym)
    assert_canonical(derived, expected, msg="Ex5 treated arm")


def test_ex5_control_arm_matches_textbook():
    reset_registry()
    Y, X, Z, psi, mu, pi, fz = _build_arm(0)
    res = autoeif.derive(psi, nuisances=[mu, pi, fz])
    Xs, Ys, Zs = get_star(X.symbol()), get_star(Y.symbol()), get_star(Z.symbol())

    psi_sym = sp.Symbol("psi", real=True)
    pi_fn = sp.Function("pi0"); mu_fn = sp.Function("m0")
    expected = (sp.KroneckerDelta(Xs, 0) / pi_fn(Zs)) * (Ys - mu_fn(Zs)) + mu_fn(Zs) - psi_sym

    derived = _canonicalise(res.raw, psi_sym)
    assert_canonical(derived, expected, msg="Ex5 control arm")


def test_ate_corollary_matches_aipw():
    """ATE = ψ1 - ψ0; EIF = φ1 - φ0 - Ψ_ATE in the textbook."""
    # Treated arm
    reset_registry()
    Y1, X1, Z1, psi1, mu1, pi1, fz1 = _build_arm(1)
    eif1 = autoeif.derive(psi1, nuisances=[mu1, pi1, fz1]).raw
    psi1_sym = sp.Symbol("psi1", real=True)
    eif1_canon = _canonicalise(eif1, psi1_sym)

    # Control arm — keep registry shared via second build
    reset_registry()
    Y0, X0, Z0, psi0, mu0, pi0, fz0 = _build_arm(0)
    eif0 = autoeif.derive(psi0, nuisances=[mu0, pi0, fz0]).raw
    psi0_sym = sp.Symbol("psi0", real=True)
    eif0_canon = _canonicalise(eif0, psi0_sym)

    derived = sp.expand(eif1_canon - eif0_canon)

    # Build the textbook ATE EIF using the same star-symbol identities.
    Xs, Ys, Zs = get_star(X0.symbol()), get_star(Y0.symbol()), get_star(Z0.symbol())
    pi1_fn, pi0_fn = sp.Function("pi1"), sp.Function("pi0")
    m1_fn, m0_fn = sp.Function("m1"), sp.Function("m0")
    psi_ate = psi1_sym - psi0_sym
    expected = (
        sp.KroneckerDelta(Xs, 1) / pi1_fn(Zs) * (Ys - m1_fn(Zs))
        - sp.KroneckerDelta(Xs, 0) / pi0_fn(Zs) * (Ys - m0_fn(Zs))
        + m1_fn(Zs) - m0_fn(Zs)
        - psi_ate
    )
    assert_canonical(derived, expected, msg="ATE corollary EIF")
