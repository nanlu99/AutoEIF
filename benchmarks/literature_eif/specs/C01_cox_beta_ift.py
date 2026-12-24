"""C01 -- the Cox coefficient beta, as the root of the partial-likelihood score (implicit-function route).

The row is on the **beta scale**, the literature target. Input handed to AutoEIF: the typed
spec ``specs/json/cox_score_root_log.json``, kind ``cox_score_root`` with ``scale = "log"``:

    beta(P) = log w(P),   w(P) the root of  E_P[ Delta ( X - S1(T; w) / S0(T; w) ) ] = 0,
    S_k(t; w) = E_P[ X^k w^X 1{T >= t} ]            (the closed risk set).

The kind derives the hazard-ratio candidate through the DSL's ``ImplicitEstimand`` (risk sets as
parameterised nuisances called at the observation's own time) and reports ``beta = log w`` by the
delta method: ``phi_beta = phi_w / w``, in which ``w`` does not appear (the Jacobian ``w J``
becomes minus the information). The Lean certificate for beta composes the hazard-ratio one
(``lean/proofs/CoxScoreRoot.lean`` and its log-scale add-on).

Scale. The row is on beta, not on the hazard-ratio scale ``w = e^beta`` (whose influence
function is ``w * phi_beta``); see ``results/BASELINE_CHANGES.md`` ("C01 on the beta scale"). At the
laws' root ``w = 2`` every quantity the numerical layer evaluates except ``psi`` is exactly rational.

Numerical layer. ``phi_beta`` at the laws' root ``w = 2`` is rational (``phi_w / 2``); only
``psi = beta = log 2`` is irrational. ``psi`` is the partial-likelihood root in 60-digit decimal
(the same solver C02 uses) and enters only the von Mises difference quotients, whose smallest
step is ``1e-5`` (a 1e-50 error contributes 1e-45); ``phi_ref`` and every atom reading are
exact rationals, so the layer-4 pointwise comparison and ``E_P[phi] = 0`` keep their exactness.
The atoms of the typed candidate are read from their DEFINITIONS by direct finite sums over the law
(``S0``, ``S1``, ``S2`` the closed risk-set moments; ``kappa`` the risk-set compensator; the
Jacobian expectation), with no code shared with C02's formula.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Dict

from ..harness.case import NumericPlan, SymbolicPlan, case
from ..references import C01_cox_beta_ift as ref
from . import C02_cox_beta_score_operator as C02
from .C02_cox_beta_score_operator import W_TRUE

# ------------------------------------------------------------------ DSL spelling
# The hazard-ratio (w = e^beta) problem on the public DSL. It is NOT the corpus row any more
# (the row is the typed beta-scale input above); it stays so that the DSL -> typed lift of the
# Cox score root, and the scale statements of the lifted problem, keep a literal DSL input to
# test (tests/test_cox_score_root_*.py, tests/test_cox_score_operator_model.py).


def build():
    """The Cox score through ``ImplicitEstimand`` with parameterised risk sets, parameter w."""
    import sympy as sp

    from autoeif import RV, E, ImplicitEstimand, Nuisance

    from ..harness.case import DslBundle

    T = RV("T", continuous=False)
    Delta = RV("Delta", continuous=False)
    X = RV("X", continuous=False)
    w = sp.Symbol("w", positive=True)
    t = sp.Symbol("t", real=True)
    x, T_, d = X.symbol(), T.symbol(), Delta.symbol()

    at_risk = sp.Heaviside(T_ - t, 1)          # 1{T >= t}
    S0 = Nuisance("S0", E(w ** x * at_risk), params=(t,))
    S1 = Nuisance("S1", E(x * w ** x * at_risk), params=(t,))
    score = d * (x - S1(T_) / S0(T_))
    psi = ImplicitEstimand(parameter=w, equation=E(score))
    return DslBundle(estimand=psi, nuisances=[S0, S1])


# ------------------------------------------------------------------ symbolic
# Every atom AutoEIF prints is renamed into the reference's alphabet, keyed by its printed form so the
# identification is visible:
#
#   kappa(T_star, X_star)   E[ Delta' w^X* 1{T' <= T*} ( S1(T')/S0(T')^2 - X*/S0(T') ) ]   -> Kap
#   Expectation(...)        E[ -Delta S2(T)/S0(T) + Delta S1(T)^2/S0(T)^2 ]  = -I_beta      -> Jb
#
# The right-hand sides are the reference's two population objects (references/C01_cox_beta_ift,
# "machine-comparable form (beta)"); S0(T_star), S1(T_star) are the risk-set moments at the
# observation's time.
_KAPPA_KEY = "kappa(T_star, X_star)"
_JACOBIAN_KEY = "Expectation(-Delta*S2(T)/S0(T) + Delta*S1(T)**2/S0(T)**2)"

_REPRESENTATION_CHANGE = (
    "The published formula is a martingale integral against dM = dN - Y e^{beta X} dLambda_0; the "
    "benchmark's law is discrete on T in {1,2,3}, so the compensator part is read as the finite sum "
    "sum_{t <= T*} (X* - scriptE(t)) w^{X*} dLambda_0(t) with the Breslow increment "
    "dLambda_0(t) = P(Delta=1, T=t)/S0(t), which is the risk-set compensator kappa AutoEIF names "
    "(kappa = minus that sum); the information I_beta = sum_t P(Delta=1, T=t) (S2(t)/S0(t) - "
    "scriptE(t)^2) is likewise the expectation AutoEIF prints (minus Jb). Both identifications are "
    "definitions of S_k and of the Breslow increment, not algebra on the EIF."
)


def _symbolic() -> SymbolicPlan:
    return SymbolicPlan(
        reference=ref.REFERENCE_BETA,
        notation_map={
            "Delta_star": ref.Delta,
            "X_star": ref.X,
            "T_star": ref.T,
            "S0(T_star)": ref.S0(ref.T),
            "S1(T_star)": ref.S1(ref.T),
            _KAPPA_KEY: ref.Kap,
            _JACOBIAN_KEY: ref.Jb,
        },
        alphabet=[ref.Delta, ref.X, ref.T, ref.S0(ref.T), ref.S1(ref.T), ref.Kap, ref.Jb],
        reference_centered=True,
        representation_change=_REPRESENTATION_CHANGE,
    )


# ------------------------------------------------------------------- numeric
W = W_TRUE   # the laws' root w = e^beta_true = 2, exactly (C02._build_law asserts U(2) = 0)


def _S(law, t, k):
    """S_k(t) = E[X^k w^X 1{T >= t}] at w = W, by direct summation."""
    return sum((m * Fraction(int(o["X"])) ** k * W ** int(o["X"])
                for o, m in law.positive_support() if int(o["T"]) >= t), Fraction(0))


def _atom_values(law, o) -> Dict[str, Fraction]:
    tt, xx = int(o["T"]), int(o["X"])
    S0 = {t: _S(law, t, 0) for t in (1, 2, 3)}
    S1 = {t: _S(law, t, 1) for t in (1, 2, 3)}
    S2 = {t: _S(law, t, 2) for t in (1, 2, 3)}
    # kappa(t, x) = E[ Delta' w^x 1{T' <= t} ( S1(T')/S0(T')^2 - x/S0(T') ) ]
    kappa = sum((m * Fraction(int(op["Delta"])) * W ** xx
                 * (S1[int(op["T"])] / S0[int(op["T"])] ** 2 - Fraction(xx) / S0[int(op["T"])])
                 for op, m in law.positive_support() if int(op["T"]) <= tt), Fraction(0))
    # E[ -Delta S2(T)/S0(T) + Delta S1(T)^2/S0(T)^2 ] = -I_beta
    jac = sum((m * Fraction(int(op["Delta"]))
               * (-S2[int(op["T"])] / S0[int(op["T"])] + S1[int(op["T"])] ** 2 / S0[int(op["T"])] ** 2)
               for op, m in law.positive_support()), Fraction(0))
    return {
        "Delta_star": Fraction(int(o["Delta"])), "X_star": Fraction(xx), "T_star": Fraction(tt),
        "S0(T_star)": S0[tt], "S1(T_star)": S1[tt],
        _KAPPA_KEY: kappa, _JACOBIAN_KEY: jac,
    }


def _numeric() -> NumericPlan:
    return NumericPlan(
        laws=C02._laws(),
        psi=C02._psi,                      # beta = log w(P), the partial-likelihood root (60-digit decimal)
        phi_ref=C02._phi_ref,              # the published formula at the exact root w = 2: rational
        atom_values=_atom_values,
        tangent_scores=C02._tangent_scores,
        point_mass_path_legal=True,
        approximation_note=(
            "Parameter is beta = log w(P). psi is the partial-likelihood root computed in 60-digit "
            "decimal and enters only the von Mises difference quotients (smallest step 1e-5); phi_ref "
            "is the published formula at the exact root w = 2 and every atom reading is an exact "
            "rational, so the pointwise comparison and E_P[phi] = 0 are exact. Time is discrete "
            "({1,2,3}) and the baseline hazard is the Breslow increment, as in C02; laws, root "
            "solver and phi_ref are C02's (the atoms are read from their definitions by the finite "
            "sums above, not from C02's formula). The Z-functional is defined at every law on this "
            "support and coincides with the Cox coefficient at a proportional-hazards law."
        ),
    )


CASE = case(
    benchmark_id="C01_cox_beta_ift",
    surface="typed_spec",
    spec_path="benchmarks/literature_eif/specs/json/cox_score_root_log.json",
    symbolic_factory=_symbolic,
    numeric_factory=_numeric,
)
