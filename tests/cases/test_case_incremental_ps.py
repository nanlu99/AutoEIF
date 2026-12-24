"""Case study (Example 10): Incremental Propensity Score Intervention.

Estimand:
    Ψ = Σ_{x∈{0,1}} ∫ m(x, z) · g_P(x|z) · f(z) dz

with stochastic intervention
    g_P(1|z) = ε π(z) / [ε π(z) + 1 − π(z)]
    g_P(0|z) = 1 − g_P(1|z)

The lowered SymPy AST is built by hand. Crucially, π(z) := f(1, z)/f_Z(z) is
a function of the joint density, so SymPy's chain rule (via the engine's
``Pow`` and ``Mul`` rules) recovers Kennedy (2019)'s odds-ratio shift EIF.
"""
import sympy as sp

from autoeif import RV, Estimand
from autoeif._pipeline.engine import gateaux_diff
from autoeif._pipeline.sifter import sift
from autoeif.symbols import JOINT_DENSITY


def _build_ipsi():
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=False)  # binary treatment
    Z = RV("Z", continuous=True)
    Yv, Xv, Zv = Y.symbol(), X.symbol(), Z.symbol()
    eps = sp.Symbol("epsilon", positive=True)

    f = JOINT_DENSITY  # f(Y, X, Z) — three RVs registered.

    Yp = sp.Symbol("Yprime", real=True)
    Xp = sp.Symbol("Xprime", real=True)

    # f_Z(z) = ∫∫ f(y, x, z) dy dx
    fZ = sp.Integral(
        sp.Integral(f(Yp, Xp, Zv), (Yp, -sp.oo, sp.oo)),
        (Xp, -sp.oo, sp.oo),
    )
    # π(z) = f(X=1, z) / f_Z(z) = ∫ f(y, 1, z) dy / f_Z(z)
    pi_z = sp.Integral(f(Yp, 1, Zv), (Yp, -sp.oo, sp.oo)) / fZ

    # m(x, z) = ∫ y f(y, x, z)/f(x, z) dy
    f_x_z = sp.Integral(f(Yp, Xv, Zv), (Yp, -sp.oo, sp.oo))  # f(X=Xv, z)

    def m_at(x_val):
        # m(x_val, z) = ∫ y f(y, x_val, z) / f(x_val, z) dy
        f_xval_z = sp.Integral(f(Yp, x_val, Zv), (Yp, -sp.oo, sp.oo))
        return sp.Integral(Yv * f(Yv, x_val, Zv) / f_xval_z, (Yv, -sp.oo, sp.oo))

    # g_P(1|z) and g_P(0|z) as algebraic functions of π(z), eps.
    g_1 = eps * pi_z / (eps * pi_z + 1 - pi_z)
    g_0 = (1 - pi_z) / (eps * pi_z + 1 - pi_z)

    # Ψ = ∫ m(1,z) g_P(1|z) f(z) dz + ∫ m(0,z) g_P(0|z) f(z) dz
    psi_expr = sp.Integral(m_at(1) * g_1 * fZ, (Zv, -sp.oo, sp.oo)) + sp.Integral(
        m_at(0) * g_0 * fZ, (Zv, -sp.oo, sp.oo)
    )
    return Y, X, Z, eps, Estimand(psi_expr)


def test_ipsi_pipeline_emits_chain_rule_structure():
    Y, X, Z, eps, psi = _build_ipsi()
    Ys, Xs, Zs = Y.star(), X.star(), Z.star()

    sifted = sift(gateaux_diff(psi.expr))

    free = sifted.free_symbols
    # All star symbols must remain.
    assert {Ys, Xs, Zs} <= free, f"missing star symbols: {free}"
    # The intervention parameter ε must remain.
    assert eps in free, f"ε missing from EIF: {free}"


def test_ipsi_pipeline_has_pi_chain_rule_term():
    """When ∂_t hits g_P(x|z), the chain rule pulls out ∂π/∂P. That
    derivative branch keeps ε in the *coefficient* multiplying the
    propensity-residual (X_star − π(z)) — so the sifted EIF must contain
    a term that depends on both ε and X_star non-trivially."""
    Y, X, Z, eps, psi = _build_ipsi()
    Xs = X.star()

    sifted = sift(gateaux_diff(psi.expr))

    # Pragmatic structural fact: at least one Mul-or-Add subexpression of
    # the EIF involves ε raised to power ≥ 1 AND X_star simultaneously —
    # this is the chain-rule branch that came from differentiating g_P
    # through π(z) = f(1,z)/f_Z(z).
    has_eps_xstar_coupling = False
    for node in sp.preorder_traversal(sifted):
        if isinstance(node, (sp.Mul, sp.Add, sp.Pow)):
            fs = node.free_symbols
            if eps in fs and Xs in fs:
                has_eps_xstar_coupling = True
                break
    assert has_eps_xstar_coupling, (
        "expected ε and X_star to co-occur in some sub-term (chain-rule branch through π)"
    )
