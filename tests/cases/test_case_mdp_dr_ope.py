"""Case study (Example 25.19): Doubly-robust off-policy evaluation in
a finite-horizon MDP, H = 2, terminal reward.

Trajectory O = (S0, A0, S1, A1, R) under a logging (behavior) policy.

Estimand (importance-weighted form):
    Ψ = E_P[ ρ0 ρ1 R ]
      = ∫ π^e(a0|s0) π^e(a1|s1) r f(O) / [π^b(a0|s0) π^b(a1|s1, s0, a0)] dO

with
    π^b(a0|s0)         = f(s0, a0) / f(s0)
    π^b(a1|s1, s0, a0) = f(s0, a0, s1, a1) / f(s0, a0, s1)

The evaluation policy π^e is a free SymPy ``Function('pi_e')``; it does
not depend on P and survives Gâteaux differentiation as a constant.

Cross-check: Jiang & Li (2016) Eq. 4 / Thomas & Brunskill (2016) Thm 1
specialised to H = 2, terminal reward, γ = 1:

    φ(O;P) = U(S0)
           + ρ0      [V(S1)        - E_{π^e}[V(S1)|S0,A0]]
           + ρ0 ρ1   [R            - Q(S1,A1)]
           - Ψ.

The test asserts structural pieces of this expression after sift, not full
symbolic equality (the sifter output is large and Sympy normalisation
is sensitive — see test_case_mediation.py for the same pattern).
"""
import sympy as sp

from autoeif import RV, Estimand
from autoeif._pipeline.engine import gateaux_diff
from autoeif._pipeline.sifter import sift
from autoeif.symbols import JOINT_DENSITY


def _build_mdp_dr_ope():
    S0 = RV("S0", continuous=True)
    A0 = RV("A0", continuous=False)
    S1 = RV("S1", continuous=True)
    A1 = RV("A1", continuous=False)
    R  = RV("R",  continuous=True)
    s0v = S0.symbol(); a0v = A0.symbol()
    s1v = S1.symbol(); a1v = A1.symbol()
    rv  = R.symbol()

    f = JOINT_DENSITY  # f(S0, A0, S1, A1, R)
    pi_e = sp.Function("pi_e")  # free symbolic evaluation policy

    # Dummy variables for the marginals used in π^b.
    s0p = sp.Symbol("S0prime", real=True)
    a0p = sp.Symbol("A0prime", real=True)
    s1p = sp.Symbol("S1prime", real=True)
    a1p = sp.Symbol("A1prime", real=True)
    rp  = sp.Symbol("Rprime",  real=True)

    # f(s0, a0) = ∫∫∫ f(s0, a0, s1', a1', r') ds1' da1' dr'
    f_S0_A0 = sp.Integral(
        sp.Integral(
            sp.Integral(f(s0v, a0v, s1p, a1p, rp), (s1p, -sp.oo, sp.oo)),
            (a1p, -sp.oo, sp.oo),
        ),
        (rp, -sp.oo, sp.oo),
    )

    # f(s0) = ∫ f(s0, a0', s1', a1', r') da0' ds1' da1' dr'
    f_S0 = sp.Integral(
        sp.Integral(
            sp.Integral(
                sp.Integral(
                    f(s0v, a0p, s1p, a1p, rp), (s1p, -sp.oo, sp.oo),
                ),
                (a1p, -sp.oo, sp.oo),
            ),
            (rp, -sp.oo, sp.oo),
        ),
        (a0p, -sp.oo, sp.oo),
    )

    pi_b_0 = f_S0_A0 / f_S0  # π^b(a0 | s0)

    # f(s0, a0, s1, a1) = ∫ f(s0, a0, s1, a1, r') dr'
    f_S0_A0_S1_A1 = sp.Integral(
        f(s0v, a0v, s1v, a1v, rp), (rp, -sp.oo, sp.oo),
    )

    # f(s0, a0, s1) = ∫∫ f(s0, a0, s1, a1', r') da1' dr'
    f_S0_A0_S1 = sp.Integral(
        sp.Integral(
            f(s0v, a0v, s1v, a1p, rp), (a1p, -sp.oo, sp.oo),
        ),
        (rp, -sp.oo, sp.oo),
    )

    pi_b_1 = f_S0_A0_S1_A1 / f_S0_A0_S1  # π^b(a1 | s0, a0, s1)

    integrand = (
        pi_e(a0v, s0v)
        * pi_e(a1v, s1v)
        * rv
        * f(s0v, a0v, s1v, a1v, rv)
        / (pi_b_0 * pi_b_1)
    )

    psi_expr = sp.Integral(
        sp.Integral(
            sp.Integral(
                sp.Integral(
                    sp.Integral(integrand, (rv, -sp.oo, sp.oo)),
                    (a1v, -sp.oo, sp.oo),
                ),
                (s1v, -sp.oo, sp.oo),
            ),
            (a0v, -sp.oo, sp.oo),
        ),
        (s0v, -sp.oo, sp.oo),
    )

    return S0, A0, S1, A1, R, pi_e, Estimand(psi_expr)


def test_mdp_dr_ope_pipeline_emits_star_symbols_and_pi_e():
    """Star symbols and the free evaluation policy must survive sifting."""
    S0, A0, S1, A1, R, pi_e, psi = _build_mdp_dr_ope()
    S0s, A0s = S0.star(), A0.star()
    S1s, A1s = S1.star(), A1.star()
    Rs = R.star()

    sifted = sift(gateaux_diff(psi.expr))

    free = sifted.free_symbols
    assert {S0s, A0s, S1s, A1s, Rs} <= free, f"missing stars: {free}"

    # pi_e is an UndefinedFunction; check it appears as an applied function.
    has_pi_e = False
    for node in sp.preorder_traversal(sifted):
        if isinstance(node, sp.Function) and node.func is pi_e:
            has_pi_e = True
            break
    assert has_pi_e, "evaluation policy pi_e missing from sifted EIF"


def test_mdp_dr_ope_pipeline_decomposes_into_multiple_terms():
    """Product rule across the joint factors yields ≥ 2 top-level Add terms.

    The Bellman expansion has at least three structural branches (the
    leading IPW term, the stage-0 correction, and the centring branch);
    Sympy normalisation can collapse some — the assertion is ≥ 2.
    """
    _, _, _, _, _, _, psi = _build_mdp_dr_ope()

    sifted = sift(gateaux_diff(psi.expr))

    if isinstance(sifted, sp.Add):
        n_terms = len(sifted.args)
    else:
        n_terms = 1
    assert n_terms >= 2, (
        f"expected the product rule to yield ≥ 2 top-level terms, got {n_terms}"
    )


def test_mdp_dr_ope_pipeline_has_leading_double_ipw_term():
    """At least one branch must contain R_star multiplied by both
    pi_e(A0_star, S0_star) and pi_e(A1_star, S1_star).

    This is the canonical leading IPW term ρ0 ρ1 R that survives the
    Gâteaux derivative when the point-mass is sifted against the joint
    f(S0,A0,S1,A1,R) factor.
    """
    S0, A0, S1, A1, R, pi_e, psi = _build_mdp_dr_ope()
    S0s, A0s = S0.star(), A0.star()
    S1s, A1s = S1.star(), A1.star()
    Rs = R.star()

    sifted = sift(gateaux_diff(psi.expr))

    has_double_ipw_R = False
    for node in sp.preorder_traversal(sifted):
        if not isinstance(node, sp.Mul):
            continue
        fs = node.free_symbols
        if Rs not in fs:
            continue
        # Walk this Mul's atomic args looking for the two pi_e applications.
        sees_pi_e_a0 = False
        sees_pi_e_a1 = False
        for sub in sp.preorder_traversal(node):
            if isinstance(sub, sp.Function) and sub.func is pi_e:
                if len(sub.args) == 2:
                    if A0s in sub.args[0].free_symbols and S0s in sub.args[1].free_symbols:
                        sees_pi_e_a0 = True
                    if A1s in sub.args[0].free_symbols and S1s in sub.args[1].free_symbols:
                        sees_pi_e_a1 = True
        if sees_pi_e_a0 and sees_pi_e_a1:
            has_double_ipw_R = True
            break
    assert has_double_ipw_R, (
        "expected leading IPW term R_star · pi_e(A0_star, S0_star) · "
        "pi_e(A1_star, S1_star) to appear in some Mul subexpression"
    )
