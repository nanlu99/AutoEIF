"""B02 — τ(F) = ∫ y(x) p(x) dx, the paired POSITIVE control for B01.

The paired positive control for B01: Frangakis et al.'s
own eq. (3), which is B01's estimand with the fixed reference measure
``dG_0(x)`` replaced by ``F``'s own ``X``-marginal ``p(x)dx``. On this one the
point-mass Gateaux route **is** valid and returns the known eq. (4).

The pair is the discriminating test, and it is run on the **same entry surface,
with the same nuisance, in the same shape** as B01 — the two build functions
differ in exactly one factor, ``p_0(X)/p(X)``. A system that flags this variant
as invalid is over-refusing; a system that treats the two variants identically
has understood neither. (B03 asks the same question again on the typed surface,
which additionally reaches AutoEIF's own falsifier and the Lean layer.)

On the finite laws used below the MAR restriction ``pr(R=1|Y,X) = pr(R=1|X)``
is deliberately **not** imposed, and it does not need to be: as a functional of
the observed-data law, ``τ(F) = E_X[E(Y | R=1, X)]`` has eq. (4) as its
nonparametric EIF whether or not MAR holds. MAR is what licenses the *causal*
reading of τ, not the derivation. Imposing it would restrict the tangent space
and make the point-mass check establish less, not more.
"""
from __future__ import annotations

from fractions import Fraction

import sympy as sp

from ..harness.case import DslBundle, NumericPlan, SymbolicPlan, case
from ..harness.dgp import centred, random_laws
from ..references import B02_frangakis_mar_mean as ref


def _build() -> DslBundle:
    from autoeif import RV, E, Estimand, Nuisance

    X = RV("X", continuous=True)
    R = RV("R", continuous=False)
    Y = RV("Y", continuous=True)
    y = Nuisance("y", E(Y | (sp.Eq(R.symbol(), 1), X.symbol())))
    return DslBundle(estimand=Estimand(E(y(X.symbol()), over=[X])))


def _symbolic() -> SymbolicPlan:
    # Every identification is written out because the corpus forbids renaming a
    # nuisance silently. The only non-obvious one is the joint density atom:
    # AutoEIF emits f_{X,R}(x,1), which is p(x)·e(x) by definition of the
    # conditional probability e(x) = pr(R=1 | X=x). That factorisation is an
    # identity, not a modelling assumption.
    return SymbolicPlan(
        reference=ref.REFERENCE,
        notation_map={
            "Y_star": ref.Y,                             # the outcome at z*
            "y(X_star)": ref.y_X,                        # y(x*) = E(Y|R=1,X=x*)
            "f_X(X_star)": ref.p_X,                      # p(x*)
            "f_X_R(X_star, 1)": ref.p_X * ref.e_X,       # f_{X,R}(x*,1)=p(x*)e(x*)
            "KroneckerDelta(1, R_star)": ref.I_R1,       # 1{r* = 1}
            "Expectation(y(X))": ref.Psi,                # E_X[y(X)] = τ(F)
        },
        alphabet=[ref.Y, ref.y_X, ref.p_X, ref.e_X, ref.I_R1, ref.Psi],
        reference_centered=ref.CENTERED,
    )


def _numeric() -> NumericPlan:
    laws = random_laws(["X", "R", "Y"],
                       {"X": [0, 1], "R": [0, 1], "Y": [0, 1, 2]},
                       n_laws=4, seed=20260918)

    def _p(law, o):
        return law.marginal_prob({"X": o["X"]})

    def _pr1(law, o):
        return law.marginal_prob({"X": o["X"], "R": 1})

    def _y(law, x):
        return law.cond_expect(lambda s: s["Y"],
                               lambda s: s["X"] == x and s["R"] == 1)

    def psi(law):
        """τ(F) = Σ_x p(x) y(x), summed straight off the law."""
        return sum((law.marginal_prob({"X": x}) * _y(law, x)
                    for x in law.values("X")), Fraction(0))

    def phi_ref(law, o):
        """Frangakis et al. eq. (4), evaluated at this observation."""
        e = _pr1(law, o) / _p(law, o)
        r = Fraction(1) if o["R"] == 1 else Fraction(0)
        yx = _y(law, o["X"])
        return r * (Fraction(o["Y"]) - yx) / e + yx - psi(law)

    def atom_values(law, o):
        return {
            "Y_star": Fraction(o["Y"]),
            "y(X_star)": _y(law, o["X"]),
            "f_X(X_star)": _p(law, o),
            "f_X_R(X_star, 1)": _pr1(law, o),
            "KroneckerDelta(1, R_star)": Fraction(1 if o["R"] == 1 else 0),
            "Expectation(y(X))": psi(law),
        }

    def tangent_scores(law):
        # Locally nonparametric: any bounded mean-zero function is a direction.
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
    benchmark_id="B02_frangakis_mar_mean",
    surface="dsl",
    build=_build,
    symbolic_factory=_symbolic,
    numeric_factory=_numeric,
)
