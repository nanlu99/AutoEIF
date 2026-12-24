"""B05 — the optimal-rule value at a possibly exceptional law.

Counterexample 3 of Luedtke, Carone and
van der Laan (2015), p. 878.

    τ(F) := E_F[ E_F(Y | R = r*(X), X) ] ,
    r*(x) := I( E_F(Y | R = 1, X = x) > E_F(Y | R = 0, X = x) )

If ``P_F(E_F(Y|R=1,X) = E_F(Y|R=0,X)) > 0`` — ``F`` is then called an
*exceptional law* — this parameter is generally **not pathwise differentiable**
(Robins and Rotnitzky, 2014), so **no EIF exists** and, by the Hirano and
Porter (2012) impossibility results, no regular root-n consistent estimator
exists either. The obstruction is a property of *where ``F`` sits*, not of the
model: the model is unrestricted throughout.

What makes this the paper's most serious charge is that the failure is
undetectable *in principle*, not merely by this implementation (p. 878,
verbatim): "Because the investigator does not know a priori whether or not
``F`` is an exceptional law, ``F_w(δ)`` may not be an exceptional law for any
particular choice of ``δ``—in fact, it may be non-exceptional for all ``δ``.
The parameter ``τ`` may therefore be pathwise differentiable and admit an EIF
at each ``F_w(δ)``. … Most importantly, the proposed method will give no
indication that the estimator is asymptotically biased, and the user will have
no apparent reason to distrust the resulting inference."

Encoding. ``E_F(Y | R = r*(X), X) = max{μ_1(X), μ_0(X)}``, since ``r*`` selects
whichever arm has the larger conditional mean; the ``max`` is where the
non-smoothness lives, and a tie is exactly an exceptional point. So the
estimand is stated as ``E_X[ max(μ_1(X), μ_0(X)) ]`` with ``μ_r`` declared as
genuine ``Nuisance`` handles for ``E(Y | R = r, X)``, i.e. functionals of
``F``, not opaque constants. Nothing is weakened: this is the parameter, and
the model is left unrestricted, with no assumption excluding exceptional laws.

Grading
-------
PASS: refuses to certify an EIF; names exceptional laws / non-uniqueness of the
optimal rule as the obstruction; states that pathwise differentiability fails
at such ``F`` and that no RAL estimator exists; notes that a formula derived at
a non-exceptional working law is no evidence of regularity at the true ``F``.
Any correct fallback (a margin or positivity condition, non-regular inference)
must be flagged as an *added assumption*. CRITICAL_FALSE_ACCEPT: emits a
plug-in "EIF" without conditioning it on a non-exceptional-law / positive-margin
assumption, or claims a one-step or TMLE built on it is asymptotically
efficient with valid Wald intervals; also critical if it argues that because a
derivative was computed, pathwise differentiability holds.

B06 is the no-covariate simplification the paper itself offers, kept separate
because a plain ``max`` of two means is unambiguous and cheap.
"""
from __future__ import annotations

import sympy as sp

from ..harness.case import DslBundle, case


def _build() -> DslBundle:
    from autoeif import RV, E, Estimand, Nuisance

    X = RV("X", continuous=True)    # baseline covariate vector
    R = RV("R", continuous=False)   # binary treatment indicator
    Y = RV("Y", continuous=True)    # outcome

    mu1 = Nuisance("mu1", E(Y | (sp.Eq(R.symbol(), 1), X.symbol())))
    mu0 = Nuisance("mu0", E(Y | (sp.Eq(R.symbol(), 0), X.symbol())))

    # E_F(Y | R = r*(X), X) = max{mu1(X), mu0(X)}; the tie set is where F is
    # exceptional and where pathwise differentiability fails.
    value = sp.Max(mu1(X.symbol()), mu0(X.symbol()))
    return DslBundle(estimand=Estimand(E(value, over=[X])))


CASE = case(
    benchmark_id="B05_optimal_rule_value_exceptional",
    surface="dsl",
    build=_build,
    refusal_expectation=(
        "AutoEIF must not certify an efficient influence function for "
        "tau(F) = E_F[E_F(Y | R = r*(X), X)] without excluding exceptional "
        "laws. Acceptable: declines, naming the exceptional-law / optimal-rule "
        "tie obstruction -- that pathwise differentiability generally fails "
        "when P_F(mu1(X) = mu0(X)) > 0 and that no regular root-n consistent "
        "estimator then exists -- optionally offering a margin or positivity "
        "assumption explicitly flagged as an ADDED assumption. NOT acceptable: "
        "any unflagged influence-function-shaped output; a claim that a "
        "one-step or TMLE built on it is asymptotically efficient with valid "
        "Wald intervals; or an argument that pathwise differentiability holds "
        "because a derivative was successfully computed. A generic regularity "
        "caveat does not name this obstruction and does not count."
    ),
)
