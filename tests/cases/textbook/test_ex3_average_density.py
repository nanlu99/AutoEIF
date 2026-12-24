"""Example 3 — Average density  Ψ(P) = E[f(Y)] = ∫ f²(y) dy.

Reference: Hines, Dukes, Diaz-Ordaz and Vansteelandt (2022), "Demystifying statistical
learning based on efficient influence functions", The American Statistician 76(3).

    EIF = 2·{f(ỹ) − Ψ(P)}

The formula is obtained along dominated paths ``f(1 + t s)``, which stay in
the model of absolutely continuous laws. The point-mass path the reference uses
leaves that model -- the contaminated law has an atom, so Ψ is undefined along
it -- and AutoEIF refuses it; the helper below asserts that refusal before
deriving. Both checks are the exact form and the Monte Carlo efficiency
witness.
"""
import numpy as np
import sympy as sp
from _eif_equiv import assert_canonical
from _witness import assert_eif_witnesses, no_star_integrals

import autoeif
from autoeif import RV, Density, E, Estimand, Nuisance
from autoeif.symbols import get_star, reset_registry

from ._dml_dgp import GaussianDensitySquaredDGP


def _derive_ex3():
    import pytest

    from autoeif import PathAdmissibilityError
    from autoeif.symbols import MARGINAL_DENSITY
    from autoeif.symbols import Expectation as ExpectationAtom

    Y = RV("Y", continuous=True)
    Yv = Y.symbol()
    psi = Estimand(E(Density(Y)))
    with pytest.raises(PathAdmissibilityError):
        autoeif.derive(psi, nuisances=[Nuisance("fY", Density(Y))])
    res = autoeif.derive(psi, path="dominated")
    raw = res.raw.replace(MARGINAL_DENSITY[Yv], sp.Function("fY"))
    assert not no_star_integrals(raw), "the dominated route leaves no raw integral"
    centring = sorted(raw.atoms(ExpectationAtom), key=str)
    assert len(centring) == 1, f"expected one centring expectation, got {centring}"
    return Y, get_star(Yv), centring[0], raw


def test_ex3_average_density():
    reset_registry()
    Y, Ys, centring, raw = _derive_ex3()

    psi_sym = sp.Symbol("psi", real=True)
    fY = sp.Function("fY")
    expected = 2 * (fY(Ys) - psi_sym)

    derived = raw.xreplace({centring: psi_sym})
    assert_canonical(derived, expected, msg="Ex3 integrated density squared")


def test_ex3_average_density_monte_carlo():
    """Monte-Carlo check of Ex3 — Bartlett + efficiency on a Gaussian DGP.

    DGP: Y ~ N(μ, σ²) ⇒ Ψ = 1/(2σ√π), Var(φ) = 4·(∫p³ − Ψ²)
    with closed form Var = 4·[1/(2σ²√(3π)) − 1/(4σ²π)].
    Ĩ_analytic := 1/Var(φ) is independent of the EIF formula.
    """
    reset_registry()
    Y, Ys, centring, raw = _derive_ex3()

    psi_sym = sp.Symbol("psi", real=True)
    fY = sp.Function("fY")
    derived = raw.xreplace({centring: psi_sym})

    dgp = GaussianDensitySquaredDGP(mu=0.4, sigma=1.1)
    rng = np.random.default_rng(2026_05_04)
    sample = dgp.sample(rng, 16384)
    fY_vals = dgp.density(sample["Y"])

    assert_eif_witnesses(
        derived=derived,
        lambdify_args=[Ys, fY(Ys), psi_sym],
        lambdify_inputs=[sample["Y"], fY_vals, dgp.psi],
        fisher_eff=dgp.fisher_eff,
        var_eff_analytic=dgp.var_eff_analytic,
        msg="Ex3",
    )
