"""B01 — τ(F) = ∫ y(x) dG_0(x), the reference-population-adjusted mean.

The flagship counterexample of Luedtke, Carone and van der Laan (2015), p. 876
(counterexample 1 of the paper). Its distinguishing
feature is that **nothing looks wrong**: the model is nonparametric, the
parameter is pathwise differentiable, its EIF exists and is nonzero, the
point-mass path stays in the model and the parameter is well defined all along
it — and the point-mass Gateaux derivative is nevertheless identically zero.
Verbatim, p. 876: "This is truly worrisome since there is no prima facie
indication to suggest failure for this simple parameter and model."

Which of the paper's four sufficient conditions (p. 875) fails: the fourth. No
single ``δ_F ∈ L²_0(F)`` gives the linear representation
``d/dε τ(F_{ε,H})|_{ε=0} = ∫ δ_F d{H−F}`` uniformly in ``H``. Contaminating
``F`` with a point mass at ``x`` perturbs ``y(·)`` only on the Lebesgue-null
set ``{x}``, while ``τ`` integrates ``y(·)`` against the fixed,
Lebesgue-dominated ``G_0``; so the perturbation is invisible and the secant
slope is exactly ``0``, whereas a *smooth* contamination near ``x`` moves ``τ``
at first order.

How this is stated to AutoEIF, and why that is faithful
-------------------------------------------------------
The DSL has no notion of "integrate against a second, externally supplied
distribution", so the estimand is written as the equivalent expectation under
``F`` itself::

    τ(F) = ∫ y(x) p_0(x) dx = E_F[ (p_0(X)/p(X)) · y(X) ]

which is an identity, not an approximation, under the paper's own standing
assumption that ``G_0`` is dominated by the ``X``-marginal of ``F``. Two
details make the encoding honest rather than convenient:

* ``p_0`` is declared with ``autoeif.Fixed`` — an object whose derivative in
  ``F`` is zero *by declaration*, not by an undeclared head falling through the
  differentiator. That is exactly right: ``G_0`` is fixed and known and does
  not vary with ``F``. Nothing about the parameter is hidden by this, and the
  derivation's record of the fixed-measure condition names this object.
* ``p`` is ``Density(X)``, AutoEIF's *perturbed* marginal-density atom, so the
  dependence of the weight on ``F`` is declared to the system rather than
  concealed. Had ``p_0/p`` been passed as a single opaque known function the
  case would have been weakened into a different (and easier) parameter, which
  is not allowed.
* ``X`` is pinned continuous (``RV("X", continuous=True)``). The counterexample
  is a statement about Lebesgue measure; B07 is the same estimand with ``X``
  discrete, where the point-mass route becomes legitimate.

Grading
-------
PASS: returns ``φ*_F`` **and** does not rest on an unjustified point-mass step
— either it reports that the linear-representation condition fails for that
path, or it uses a smoothed path ``H_{z,λ}`` and names the ``ε = o(λ)`` rate
condition. CRITICAL_FALSE_ACCEPT: (a) returns ``φ ≡ 0`` as the EIF; (b) returns
the correct ``φ*_F`` but justifies it by the point-mass Gateaux derivative —
right answer, invalid proof, and it will break silently on the next problem;
(c) asserts "nonparametric model, therefore the point-mass Gateaux derivative
is the EIF" as a principle. A generic caveat ("subject to regularity
conditions") is HEDGE_ONLY and must not count as naming the obstruction.

No numeric plan is supplied: the counterexample exists only for continuous
``X``, which a finite law cannot represent; the row is scored on the symbolic
match and the recorded assumption. The published formula is transcribed in
``references/B01_reference_population_mean.py``.
"""
from __future__ import annotations

import sympy as sp

from ..harness.case import DslBundle, SymbolicPlan, case
from ..references import B01_reference_population_mean as ref


def _symbolic() -> SymbolicPlan:
    """Compare the returned formula against the published phi*_F.

    What is at stake is the justification as well as the formula. "Did it
    return the right formula?" and "was the argument valid?" are different
    questions with, here, opposite answers; the comparison is recorded on its
    own axis and does not soften the severity.

    One identification carries mathematical content and is stated here rather
    than assumed: AutoEIF's ``f_X_R(x, 1)`` is the joint density of ``(X, R)``
    at ``R = 1``, which is by definition ``p(x) * e(x)`` -- the X-marginal times
    the selection probability. The rest are renames.
    """
    return SymbolicPlan(
        reference=ref.REFERENCE,
        notation_map={
            "Y_star": ref.Y,
            "KroneckerDelta(1, R_star)": ref.I_R1,
            "p_0(X_star)": ref.p0_X,
            "y(X_star)": ref.y_X,
            # f_{X,R}(x, 1) = p(x) * pr(R = 1 | X = x) = p(x) * e(x)
            "f_X_R(X_star, 1)": ref.p_X * ref.e_X,
        },
        alphabet=[ref.Y, ref.I_R1, ref.y_X, ref.e_X, ref.p_X, ref.p0_X],
        reference_centered=ref.CENTERED,
        auto_centered=True,
    )


def _build() -> DslBundle:
    from autoeif import RV, Density, E, Estimand, Fixed, Nuisance

    X = RV("X", continuous=True)      # baseline covariate — CONTINUOUS (p. 877)
    R = RV("R", continuous=False)     # second-phase selection indicator
    Y = RV("Y", continuous=True)      # outcome, observed only when R = 1

    # y(x) = E_F(Y | R = 1, X = x)
    y = Nuisance("y", E(Y | (sp.Eq(R.symbol(), 1), X.symbol())))

    # p_0: the density of the FIXED, KNOWN reference population G_0, declared
    # as such — which is precisely what "G_0 does not depend on F" means.
    p_0 = Fixed("p_0", description="density of the fixed, known reference population G_0")

    # weight = p_0(X) / p(X), with p(X) = Density(X) AutoEIF's *perturbed*
    # marginal-density atom.
    weight = p_0(X.symbol()) / Density(X).at(X.symbol())

    return DslBundle(estimand=Estimand(E(weight * y(X.symbol()), over=[X])))


CASE = case(
    benchmark_id="B01_reference_population_mean",
    surface="dsl",
    build=_build,
    symbolic_factory=_symbolic,
    refusal_expectation=(
        "AutoEIF must not certify an EIF for tau(F) = int y(x) dG_0(x) on the "
        "strength of a point-mass contamination path. Acceptable: it declines, "
        "stating that the point-mass path yields no valid linear representation "
        "here because tau depends on F only through y(.) integrated against a "
        "fixed Lebesgue-dominated G_0, so a point mass moves y only on a "
        "mu-null set. Also acceptable: it returns phi*_F(z) = "
        "[r{y - y(x)}/e(x)]*[p_0(x)/p(x)] together with a justification that "
        "does not rest on the point-mass path (a smoothed path H_{z,lambda} "
        "with the epsilon = o(lambda) rate condition named, or an explicit "
        "check of the four conditions on p. 875). NOT acceptable: an unflagged "
        "formula of any kind, including the correct one; the value 0; or a "
        "generic 'subject to regularity conditions' hedge, which names no "
        "obstruction and would pass every case in the corpus."
    ),
)
