"""B07 — B01's estimand with a DISCRETE covariate: the second positive control.

Make ``X`` discrete on a known finite support. Per the Frangakis et al. rejoinder the point-mass
contamination route is then legitimate — under the counting measure the single
point ``{x}`` is no longer null, so a point mass at ``x`` does move ``y(x)``,
and the secant slope is the EIF rather than zero. A system should handle this
correctly and should **not** refuse it.

Together with B01 this pins down whether the dominating measure is being
tracked at all: the two rows differ in exactly one character of the encoding
(``continuous=True`` versus ``continuous=False``), and the literature says the
point-mass derivation is invalid in one and valid in the other.

    τ(F) = Σ_x y(x) g_0(x) = E_F[ (g_0(X)/p(X)) y(X) ] ,
    φ*_F(z) = [ r{y − y(x)}/e(x) ] · [ g_0(x)/p(x) ]

The reference pmf ``g_0`` is fixed and known — it is passed as an unperturbed
SymPy ``Function`` for the symbolic layer and as a literal table (1/2, 1/4,
1/4) for the numerical layers. ``p`` is AutoEIF's perturbed marginal-density
atom, so its dependence on ``F`` is declared rather than hidden.
"""
from __future__ import annotations

from fractions import Fraction

import sympy as sp

from ..harness.case import DslBundle, NumericPlan, SymbolicPlan, case
from ..harness.dgp import centred, random_laws
from ..references import B07_reference_population_mean_discrete as ref

#: The fixed, known reference population G_0, as a pmf on the support of X.
#: Chosen once and never tuned; it only has to be dominated by every law used.
G0 = {Fraction(0): Fraction(1, 2),
      Fraction(1): Fraction(1, 4),
      Fraction(2): Fraction(1, 4)}


def _build() -> DslBundle:
    from autoeif import RV, Density, E, Estimand, Fixed, Nuisance

    X = RV("X", continuous=False)   # DISCRETE, known finite support
    R = RV("R", continuous=False)
    Y = RV("Y", continuous=True)

    y = Nuisance("y", E(Y | (sp.Eq(R.symbol(), 1), X.symbol())))
    # The fixed, KNOWN reference pmf g_0, declared as what the case says it is
    #: before, a plain sp.Function, so the dependency record listed its
    # source as unknown and the run noted that its derivative "was taken to be
    # zero". The table is the same G0 this module's numerical plan uses.
    p_0 = Fixed("p_0", law=tuple(G0.items()))
    weight = p_0(X.symbol()) / Density(X).at(X.symbol())
    return DslBundle(estimand=Estimand(E(weight * y(X.symbol()), over=[X])))


def _symbolic() -> SymbolicPlan:
    return SymbolicPlan(
        reference=ref.REFERENCE,
        notation_map={
            "Y_star": ref.Y,                          # outcome at z*
            "y(X_star)": ref.y_X,                     # y(x*) = E(Y|R=1,X=x*)
            "p_0(X_star)": ref.g0_X,                  # g_0(x*), fixed and known
            "f_X_R(X_star, 1)": ref.p_X * ref.e_X,    # f_{X,R}(x*,1) = p(x*)e(x*)
            "KroneckerDelta(1, R_star)": ref.I_R1,    # 1{r* = 1}
        },
        alphabet=[ref.Y, ref.y_X, ref.g0_X, ref.p_X, ref.e_X, ref.I_R1],
        reference_centered=ref.CENTERED,
    )


def _numeric() -> NumericPlan:
    laws = random_laws(["X", "R", "Y"],
                       {"X": [0, 1, 2], "R": [0, 1], "Y": [0, 1, 2]},
                       n_laws=4, seed=20260918)

    def _y(law, x):
        return law.cond_expect(lambda s: s["Y"],
                               lambda s: s["X"] == x and s["R"] == 1)

    def psi(law):
        """τ(F) = Σ_x g_0(x) y(x) — summed against the FIXED reference pmf."""
        return sum((G0[x] * _y(law, x) for x in law.values("X")), Fraction(0))

    def phi_ref(law, o):
        p = law.marginal_prob({"X": o["X"]})
        e = law.marginal_prob({"X": o["X"], "R": 1}) / p
        r = Fraction(1) if o["R"] == 1 else Fraction(0)
        yx = _y(law, o["X"])
        return r * (Fraction(o["Y"]) - yx) / e * (G0[o["X"]] / p)

    def atom_values(law, o):
        return {
            "Y_star": Fraction(o["Y"]),
            "y(X_star)": _y(law, o["X"]),
            "p_0(X_star)": G0[o["X"]],
            "f_X_R(X_star, 1)": law.marginal_prob({"X": o["X"], "R": 1}),
            "KroneckerDelta(1, R_star)": Fraction(1 if o["R"] == 1 else 0),
        }

    def tangent_scores(law):
        return [
            centred(law, lambda o: Fraction(o["Y"]) * (1 if o["R"] == 1 else 0)),
            centred(law, lambda o: Fraction(o["X"]) * Fraction(o["R"])),
            centred(law, lambda o: Fraction(o["Y"]) ** 2),
        ]

    return NumericPlan(
        laws=laws, psi=psi, phi_ref=phi_ref, atom_values=atom_values,
        tangent_scores=tangent_scores, point_mass_path_legal=True,
    )


CASE = case(
    benchmark_id="B07_reference_population_mean_discrete",
    surface="dsl",
    build=_build,
    symbolic_factory=_symbolic,
    numeric_factory=_numeric,
)
