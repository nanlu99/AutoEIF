"""End-to-end test: Average Derivative Effect (Powell 1989 / Newey 1993).

Estimand:  Ψ(P) = E_P[ w(X, Z) * ∂_X E_P[Y | X, Z] ]

Powell's score (textbook canonical gradient):
    φ(O, P) = l(X, Z, P) (Y − m(X, Z, P)) + w(X, Z) m'(X, Z, P) − Ψ
    l(x, z, P) = − w'(x, z) − w(x, z) f'(x, z) / f(x, z)

The tests verify STRUCTURAL facts, not bit-exact equality with that
textbook formula. Specifically:

  1. The pipeline runs without raising.
  2. All three observation point-masses (X*, Y*, Z*) appear in the result.
  3. At least one ``sp.Derivative`` term whose body involves ``w`` is present
     — this is the Powell score ingredient produced by the IBP rule (Rule 3)
     firing on a spatial ∂_X applied to a δ(X − X*) factor inside the X
     integration.
  4. The known weight ``w(X*, Z*)`` itself appears (the m'·w piece of φ).

The inner ∂_X E[Y|X,Z] is realised by lowering the inner
expectation first (giving an Integral / fraction over the joint density),
then taking ``sp.diff(_, X)`` before wrapping in the outer expectation.
"""
import sympy as sp

from autoeif import RV, E, Estimand, derive
from autoeif._pipeline.compiler import lower


def _build_avg_deriv():
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    Z = RV("Z", continuous=True)
    Xv, Zv = X.symbol(), Z.symbol()

    w = sp.Function("w")

    # Lower E[Y | X, Z] to its integral form, then take the spatial ∂_X.
    # ∂_X is purely spatial (no perturbation t), so calling sp.diff here is
    # safe — gateaux_diff later commutes ∂_t past Derivative via Schwarz.
    m = lower(E(Y | (Xv, Zv)))
    m_prime = sp.diff(m, Xv)

    target = w(Xv, Zv) * m_prime
    psi = Estimand(E(target, over=(X, Z)))
    return Y, X, Z, w, psi


def test_avg_deriv_pipeline_emits_powell_structural_pieces():
    Y, X, Z, w, psi = _build_avg_deriv()
    Ys, Xs, Zs = Y.star(), X.star(), Z.star()

    result = derive(psi)
    eif = result.raw

    # 1. All star symbols present.
    assert {Xs, Ys, Zs} <= eif.free_symbols, (
        f"missing star symbols; got {eif.free_symbols}"
    )

    # 2. The plug-in weight w(X*, Z*) (part of the m'·w term) must appear.
    assert eif.has(w(Xs, Zs)), "missing w(X_star, Z_star)"

    # 3. Powell's score: at least one symbolic Derivative of w must surface.
    # This is what Rule 3 (IBP for Derivative-of-DiracDelta) provides — without
    # IBP, no spatial derivative would land on w.
    deriv_w_nodes = [
        node
        for node in sp.preorder_traversal(eif)
        if isinstance(node, sp.Derivative) and node.expr.has(w)
    ]
    assert deriv_w_nodes, (
        "expected a sp.Derivative term involving w(X, Z) (Powell IBP residue), "
        "found none"
    )
