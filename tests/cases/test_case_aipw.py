"""Golden end-to-end test: AIPW for E[Y] under Y MAR.

Estimand: Ψ = E_Z[ E[Y | R=1, Z] ]
Expected EIF (raw, before refolding):
    EIF = (R* == 1)/[f(1, Z*)/f_Z(Z*)] * (Y* - μ_1(Z*)) + μ_1(Z*) - Ψ
where μ_1(Z*) = ∫ y f(y, 1, Z*) / f(1, Z*) dy
      f_Z(Z*) = ∫∫ f(y, r, Z*) dy dr
"""
import sympy as sp

from autoeif import RV, E, Estimand, Nuisance, Prob
from autoeif._pipeline.compiler import lower
from autoeif._pipeline.engine import gateaux_diff
from autoeif._pipeline.refolder import refold
from autoeif._pipeline.sifter import sift


def _build_aipw():
    Y = RV("Y", continuous=True)
    R = RV("R", continuous=False)
    Z = RV("Z", continuous=True)
    psi = Estimand(E(E(Y | (sp.Eq(R.symbol(), 1), Z.symbol())), over=(Z,)))
    return Y, R, Z, psi


def test_aipw_pipeline_emits_textbook_structural_pieces():
    Y, R, Z, psi = _build_aipw()
    Ys, Rs, Zs = Y.star(), R.star(), Z.star()

    sifted = sift(gateaux_diff(lower(psi.expr)))

    # Star symbols all present
    free = sifted.free_symbols
    assert {Ys, Rs, Zs} <= free, f"missing star symbols: {free}"

    # The R==1 indicator must appear as a KroneckerDelta after sifting.
    assert sifted.has(sp.KroneckerDelta), "missing R==1 indicator after sift"

    # The IPW factor 1/f(1, Z_star) must appear: i.e. an Integral over Y of f(Y, 1, Z_star) in a denominator.
    has_pi_denom = False
    for node in sp.preorder_traversal(sifted):
        if isinstance(node, sp.Integral):
            body = node.function
            for sub in sp.preorder_traversal(body):
                if (
                    isinstance(sub, sp.Function)
                    and sub.func.__name__ == "f"
                    and 1 in tuple(sub.args)
                    and Zs in sub.free_symbols
                ):
                    has_pi_denom = True
                    break
    assert has_pi_denom, "missing f(Y, 1, Z_star) marginal that becomes π(Z_star)"


def test_aipw_eif_refolds_to_named_nuisances():
    Y, R, Z, psi = _build_aipw()
    Yv, Rv, Zv = Y.symbol(), R.symbol(), Z.symbol()

    fz = Nuisance(name="fZ", expr=("marginal", (Z,)))
    pi = Nuisance(name="pi", expr=Prob(sp.Eq(Rv, 1), given=(Zv,)))
    mu1 = Nuisance(name="mu1", expr=E(Y | (sp.Eq(Rv, 1), Zv)))

    raw = sift(gateaux_diff(lower(psi.expr)))
    # Order matters: μ_1 first (it matches a complete raw nested-integral form),
    # then π (its numerator/denominator are simpler), then f_Z (catches leftover marginals).
    folded = refold(raw, [mu1, pi, fz])

    names = {
        f.func.__name__
        for f in sp.preorder_traversal(folded)
        if isinstance(f, sp.Function)
    }
    assert "pi" in names, f"propensity not refolded; saw {names}"
    assert "mu1" in names, f"outcome mean not refolded; saw {names}"
    assert "fZ" in names, f"f_Z not refolded; saw {names}"
