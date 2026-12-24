"""The mathematics of the Cox identity bundle, and the M2 scope of the two-stage MDP helpers.

The Cox statements are checked exactly (rationals, and SymPy in β) on a discrete-time
proportional-hazards law: covariate ``Z ∈ {0, 1}``, event hazard ``λ_t·w^Z`` among those
at risk at ``t ∈ {1, 2, 3}`` (``w = exp(β_0) = 2``), independent censoring hazard ``c_t``
among the survivors (``c_3 = 1``). On it:

* ``I_β = −∂_β E[U(β)] = E[Δ·(S2/S0 − 𝓔²)(T)] = Σ_s E[(Z − 𝓔(s))²·w^Z·Y(s)]·λ_s > 0``
  (the sign, and the at-risk indicator with ``dΛ_0``);
* the compensator of one observation's ``N`` is ``Y(t)·w^Z·λ_t``; its mean is
  ``S0(t)·λ_t``;
* ``E[Δ·(Z − 𝓔(T;β_0))] = 0`` while the fixed-time ``E[Δ·(Z − 𝓔(t;β_0))]`` is not;
* ``E[w^Z]``, ``E[w^Z | Δ, T]``, ``(S0·S2 − S1²)/S0²`` at ``t`` and ``1{T* ≥ t}·w^{Z*}``
  are not ``S0(t)``, ``S0(t)``, ``I_β`` and ``Y*(t)·w^{Z*}·dΛ_0(t)``: the renaming guard
  refuses each as a definition.
"""
from fractions import Fraction

import pytest
import sympy as sp

from autoeif import RV, E, ImplicitEstimand, derive
from autoeif._pipeline.compiler import lower
from autoeif.identities import apply_identities
from autoeif.identities.cox import (
    _definitional_renames,
    bartlett_score_identity,
    cox_ph_identities,
    cox_textbook_form,
    cumulative_hazard_decomposition,
    fisher_information_alias,
)
from autoeif.identities.equality import RewriteRefused
from autoeif.symbols import Expectation, reset_registry

# --------------------------------------------------------------------------- the law
W = Fraction(2)
PZ = {0: Fraction(3, 5), 1: Fraction(2, 5)}
LAM = {1: Fraction(1, 10), 2: Fraction(1, 8), 3: Fraction(1, 6)}
CEN = {1: Fraction(1, 5), 2: Fraction(1, 4), 3: Fraction(1)}
TIMES = (1, 2, 3)


def _law():
    law, atrisk = {}, {}
    for z, pz in PZ.items():
        surv = Fraction(1)
        for t in TIMES:
            atrisk[(t, z)] = surv
            h = LAM[t] * W ** z
            law[(t, 1, z)] = pz * surv * h
            law[(t, 0, z)] = pz * surv * (1 - h) * CEN[t]
            surv *= (1 - h) * (1 - CEN[t])
    assert sum(law.values()) == 1
    return law, atrisk


LAW, ATRISK = _law()


def _S(k, t):
    return sum(m * Fraction(z) ** k * W ** z for (tt, _d, z), m in LAW.items() if tt >= t)


def _mean(g):
    return sum(m * g(t, d, z) for (t, d, z), m in LAW.items())


def _event_mass(t):
    return sum(m for (tt, d, _z), m in LAW.items() if tt == t and d == 1)


# --------------------------------------------------------------------------- the information
def test_information_is_minus_the_score_derivative():
    b = sp.Symbol("b", real=True)
    law = {k: sp.Rational(v.numerator, v.denominator) for k, v in LAW.items()}

    def S(k, t):
        return sum(m * sp.Integer(z) ** k * sp.exp(b * z)
                   for (tt, _d, z), m in law.items() if tt >= t)

    U = sum(m * d * (z - S(1, t) / S(0, t)) for (t, d, z), m in law.items())
    info = sum(m * d * (S(2, t) / S(0, t) - (S(1, t) / S(0, t)) ** 2)
               for (t, d, z), m in law.items())
    assert sp.simplify(sp.diff(U, b) + info) == 0          # I_β = −∂_β E[U(β)]
    at_root = sp.nsimplify(sp.simplify(info.subs(b, sp.log(2))))
    assert at_root > 0 and sp.nsimplify(sp.simplify(sp.diff(U, b).subs(b, sp.log(2)))) < 0

    # ... = ∫ E[(Z − 𝓔(s))²·exp(βZ)·1{T ≥ s}] dΛ_0(s), with the at-risk indicator and dΛ_0
    I0 = sum(_event_mass(t) * (_S(2, t) / _S(0, t) - (_S(1, t) / _S(0, t)) ** 2) for t in TIMES)
    assert sp.Rational(I0.numerator, I0.denominator) == at_root
    martingale_form = sum(
        _mean(lambda t, d, z, s=s: (z - _S(1, s) / _S(0, s)) ** 2 * W ** z * (t >= s)) * LAM[s]
        for s in TIMES)
    assert martingale_form == I0
    # ... and not E[(Z − 𝓔)²·exp(βZ)] at any fixed time (no at-risk indicator, no dΛ_0)
    for s in TIMES:
        assert _mean(lambda t, d, z, s=s: (z - _S(1, s) / _S(0, s)) ** 2 * W ** z) != I0


def test_information_alias_states_the_signed_definition():
    (text,) = fisher_information_alias(beta=sp.Symbol("beta")).assumptions
    assert "I_β = −∂_β E_P[U(β)]" in text
    assert "1{T≥s}] dΛ_0(s)" in text


# --------------------------------------------------------------------------- the compensator
def test_compensator_is_the_individual_intensity():
    for t in TIMES:
        assert _event_mass(t) == _S(0, t) * LAM[t]            # E[dN(t)] = S0(t)·dΛ_0(t)
        for z in PZ:
            p = sum(m for (tt, d, zz), m in LAW.items() if tt == t and d == 1 and zz == z)
            hazard = p / (PZ[z] * ATRISK[(t, z)])
            assert hazard == LAM[t] * W ** z                    # Y(t)·exp(β_0 Z)·dΛ_0(t)
            assert hazard != _S(0, t) * LAM[t]


def test_doob_meyer_entry_states_the_individual_compensator():
    reset_registry()
    T, D, Z = RV("T"), RV("Delta", continuous=False), RV("Z")
    ident = cumulative_hazard_decomposition(T=T, Delta=D, Z=Z, beta=sp.Symbol("beta"))
    text = " ".join(ident.assumptions)
    assert "Y(u)·exp(β_0 Z)·dΛ_0(u)" in text
    assert "E_P[dN(s)] = S^(0)(s,β_0)·dΛ_0(s)" in text
    assert "E[dN(s)|F_s−] = S^(0)" not in text
    x = sp.Symbol("x")
    assert ident.apply(x + 1) == x + 1                          # records only


# --------------------------------------------------------------------------- Bartlett
def test_fixed_time_estimating_function_is_not_the_cox_score():
    assert _mean(lambda t, d, z: d * (z - _S(1, t) / _S(0, t))) == 0   # event-time risk set
    fixed = [_mean(lambda t, d, z, s=s: d * (z - _S(1, s) / _S(0, s))) for s in TIMES]
    assert all(v != 0 for v in fixed)
    reset_registry()
    T, D, Z = RV("T"), RV("Delta", continuous=False), RV("Z")
    ident = bartlett_score_identity(T=T, Delta=D, Z=Z, beta=sp.Symbol("beta"),
                                    t_time=sp.Symbol("t"))
    (text,) = ident.assumptions
    assert "root of E_P[Δ·(Z − 𝓔(t;β))] = 0" in text and "β_true" not in text


# --------------------------------------------------------------------------- the renaming guard
def _rvs():
    reset_registry()
    T, D, Z = RV("T"), RV("Delta", continuous=False), RV("Z")
    return T, D, Z


def test_values_of_the_refused_renames_differ_on_the_law():
    S0 = [_S(0, t) for t in TIMES]
    assert len(set(S0)) == 3                                    # S0(t) depends on t
    assert _mean(lambda t, d, z: W ** z) == S0[0] != S0[1]      # E[w^Z] = S0(1) only
    conditional = set()
    for t in TIMES:
        for d in (0, 1):
            mass = sum(m for (tt, dd, _z), m in LAW.items() if tt == t and dd == d)
            conditional.add(sum(m * W ** z for (tt, dd, z), m in LAW.items()
                                if tt == t and dd == d) / mass)
    assert len(conditional) > 1                                 # E[w^Z | Δ, T] is random
    I0 = sum(_event_mass(t) * (_S(2, t) / _S(0, t) - (_S(1, t) / _S(0, t)) ** 2) for t in TIMES)
    for t in TIMES:
        assert (_S(0, t) * _S(2, t) - _S(1, t) ** 2) / _S(0, t) ** 2 != I0


@pytest.mark.parametrize("which", ["unconditional", "conditional", "pinned",
                                   "information", "information_factored", "doob_meyer"])
def test_guard_refuses_non_definitions(which):
    T, D, Z = _rvs()
    beta, t = sp.Symbol("beta", real=True), sp.Symbol("t_time", real=True)
    z, tv, dv = Z.symbol(), T.symbol(), D.symbol()
    S0, S1, S2 = (sp.Function(n) for n in ("S0", "S1", "S2"))
    I_beta = sp.Function("I_beta")(beta)
    mapping = {
        "unconditional": {Expectation(sp.exp(z * beta)): S0(t, beta)},
        "conditional": {Expectation(sp.exp(z * beta), dv, tv): S0(t, beta)},
        "pinned": {Expectation(sp.exp(z * beta), sp.Eq(tv, T.star()), sp.Eq(dv, D.star())):
                   S0(t, beta)},
        "information": {(S1(t, beta) ** 2 - S0(t, beta) * S2(t, beta)) / S0(t, beta) ** 2:
                        -I_beta},
        "information_factored": {S0(t, beta) * S2(t, beta) - S1(t, beta) ** 2:
                                 I_beta * S0(t, beta) ** 2},
        "doob_meyer": {sp.Heaviside(T.star() - t) * sp.exp(Z.star() * beta):
                       sp.Function("Y_T")(t) * sp.exp(Z.star() * beta)
                       * sp.Function("dLambda0")(t)},
    }[which]
    with pytest.raises(ValueError, match="is not a definition of"):
        _definitional_renames(mapping, rvs=(T, D, Z), description="", assumptions=())


def test_guard_admits_the_definitions():
    T, D, Z = _rvs()
    beta, t = sp.Symbol("beta", real=True), sp.Symbol("t_time", real=True)
    z, tv = Z.symbol(), T.symbol()
    _definitional_renames(
        {Expectation(z * sp.exp(z * beta) * sp.Heaviside(tv - t)): sp.Function("S1")(t, beta),
         sp.Function("S1")(t, beta) / sp.Function("S0")(t, beta): sp.Function("curlE")(t, beta)},
        rvs=(T, D, Z), description="", assumptions=())
    # every rename the shipped bundles build passes the guard
    cox_ph_identities(T=T, Delta=D, Z=Z, beta=beta, t_time=t)
    cox_textbook_form(T=T, Delta=D, Z=Z, beta=beta, t_time=t)


# --------------------------------------------------------------------------- end to end
def test_textbook_form_preserves_the_derived_function():
    """The textbook rules rewrite the bundled derivation into an equal expression, and
    name neither the information nor a hazard increment."""
    reset_registry()
    beta, t = sp.Symbol("beta", real=True), sp.Symbol("t_time", real=True)
    T, D, Z = RV("T", continuous=True), RV("Delta", continuous=False), RV("Z", continuous=True)
    z, tv, d = Z.symbol(), T.symbol(), D.symbol()
    num = lower(E(z * sp.exp(beta * z), given=(tv >= t,)))
    den = lower(E(sp.exp(beta * z), given=(tv >= t,)))
    psi = ImplicitEstimand(parameter=beta, equation=E(d * (z - num / den)))
    bundle = cox_ph_identities(T=T, Delta=D, Z=Z, beta=beta, t_time=t)
    textbook = cox_textbook_form(T=T, Delta=D, Z=Z, beta=beta, t_time=t)
    plain = derive(psi, identities=bundle).raw
    compact = derive(psi, identities=[*bundle, *textbook]).raw
    names = {type(f).__name__ for f in compact.atoms(sp.Function)}
    assert "curlE" in names
    assert not names & {"I_beta", "dLambda0"}
    S0, S1, curlE = sp.Function("S0"), sp.Function("S1"), sp.Function("curlE")
    unfolded = compact.replace(curlE, lambda a, b: S1(a, b) / S0(a, b))
    assert sp.simplify(unfolded - plain) == 0


# --------------------------------------------------------------------------- the M2 scope
def test_two_stage_markov_helpers_are_scoped_to_m2():
    from autoeif.mdp import mdp_dr_ope_model
    from autoeif.mdp._identities import (
        _EV_S0A0_and_U_aliases,
        _Q_alias,
        _rho_t_collapse,
        _V_alias,
    )
    from autoeif.mdp._identities.bellman import _bellman_recursion_for_horizon
    from autoeif.mdp._identities.rho import _rho_t_collapse_for_horizon

    full = mdp_dr_ope_model(horizon=2, history="full")
    assert full.estimand.statistical_model == "M1"
    helpers = [_rho_t_collapse(model=full), _Q_alias(model=full), _V_alias(model=full),
               _EV_S0A0_and_U_aliases(model=full), _rho_t_collapse_for_horizon(model=full),
               *_bellman_recursion_for_horizon(model=full)]
    x = sp.Symbol("x")
    for ident in helpers:
        assert ident.model == "M2" and ident.equality == "almost_sure", ident.description
        with pytest.raises(RewriteRefused):
            apply_identities(x, [ident], statistical_model="M1")
        with pytest.raises(RewriteRefused):
            apply_identities(x, [ident], statistical_model="")
        assert apply_identities(x, [ident], statistical_model="M2") == x
