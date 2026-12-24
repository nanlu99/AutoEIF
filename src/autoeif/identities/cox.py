"""Identity bundle for the Cox proportional-hazards model.

Notation. The observation is ``O = (T, Δ, Z)``: follow-up time ``T``, event
indicator ``Δ``, covariate ``Z``. The at-risk process is ``Y(s) = 1{T ≥ s}``, the
counting process ``N(s) = 1{T ≤ s, Δ = 1}``, and the risk-set moments and their
ratio are

    S^(k)(t;β) = E_P[Z^k·exp(βZ)·1{T ≥ t}]   (k = 0, 1, 2),
    𝓔(t;β)    = S^(1)(t;β) / S^(0)(t;β).

The Cox partial-likelihood score is ``U(O;β) = Δ·(Z − 𝓔(T;β))``, with the risk
set at the event time. Because ``∂_β S^(k) = S^(k+1)``, ``∂_β 𝓔 = S^(2)/S^(0) −
𝓔²`` and the information is

    I_β = −∂_β E_P[U(β)] = E_P[Δ·(S^(2)/S^(0) − 𝓔²)(T;β)].

Under proportional hazards with independent censoring, ``N`` has the compensator
``∫_0^s Y(u)·exp(β_0 Z)·dΛ_0(u)`` (Doob–Meyer: ``M(s) = N(s) − ∫_0^s Y·exp(β_0
Z)·dΛ_0`` is a martingale), so ``E_P[dN(s)] = S^(0)(s;β_0)·dΛ_0(s)``,
``I_β = ∫ E_P[(Z − 𝓔(s;β))²·exp(βZ)·Y(s)] dΛ_0(s)``, and the efficient influence
function of the coefficient is the martingale form

    .. math::
        \\varphi_\\beta(O) = \\mathcal{I}_\\beta^{-1}
        \\int_0^\\infty (Z - \\mathcal{E}(s; \\beta))\\, dM(s).

What the rules here do. A risk set written in the DSL as ``E(·, given=(T >= t,))``
is lowered at the time symbol ``t`` (the ``t_time`` argument of every factory), so a
derivation prints the moments as ``Expectation(Z^k·exp(βZ)·Heaviside(T − t))`` atoms.
The rules rename those atoms and the ratio, drop the estimating function's mean at
its root, and rearrange algebraically. Every rule that rewrites is an equality of its
two sides; each renaming is checked at construction to name the expression by one
function head with the free symbols of that expression (:func:`_definitional_renames`). No rule replaces an expression
by ``I_β``, ``dΛ_0`` or ``dM``: nothing a fixed-time derivation prints equals one of
them, so the rules do not turn a derivation into the martingale form above.

This module exposes

- :func:`bartlett_score_identity` -- the zero mean of the fixed-time estimating
  function ``Δ·(Z − 𝓔(t;β))`` at its root.
- :func:`risk_set_aliases` -- definitional renames to ``S^(0)``, ``S^(1)``,
  ``S^(2)`` and ``Y_at_risk``.
- :func:`cumulative_hazard_decomposition` -- records the Doob–Meyer
  decomposition ``dN(s) = Y(s)·exp(βZ)·dΛ_0(s) + dM(s)``; rewrites nothing.
- :func:`fisher_information_alias` -- records the definition of ``I_β``;
  rewrites nothing.
- :func:`cox_ph_identities` -- the assembled bundle for a given
  ``(T, Delta, Z, β, t)``. Pass directly to ``derive(..., identities=...)``.
- :func:`cox_textbook_form` -- cosmetic renames and algebra applied after it.

Usage
-----

::

    from autoeif.identities import cox_ph_identities

    bundle = cox_ph_identities(T=T, Delta=Delta, Z=Z, beta=beta,
                                t_time=t_time)
    res = derive(psi_cox, identities=bundle)
    print(res.assumptions)
    # every rule's assumption strings: the probability-density normalisation, the
    # root condition of the estimating equation, the S^(k) definitions, the
    # Doob-Meyer decomposition and the definition of I_β

The bundle is assembled at call time so it picks up the *current* RV
registration and lowering — Cox-style estimands always declare the same
three RVs but the user may use different DSL names per session.
"""
from __future__ import annotations

from typing import Iterable, List, Mapping, Set, Tuple

import sympy as sp
from sympy.core.function import AppliedUndef

from .._pipeline.compiler import lower
from ..dsl import RV, E
from ..symbols import Expectation, Held
from ._core import ModelIdentity
from .generic import probability_normalisation


def _free_symbols(expr: sp.Basic, bound: Set[sp.Symbol]) -> Set[sp.Symbol]:
    """Free symbols of ``expr``, reading an :class:`Expectation` atom as a function
    of its parameters only: the random-variable symbols in ``bound`` that it
    integrates are not free; a coordinate it conditions on (``C``), the level of a
    pinned coordinate (``Eq(C, c)``) and a held parameter are."""
    out: Set[sp.Symbol]
    if isinstance(expr, Expectation):
        out = _free_symbols(expr.args[0], bound) - bound
        for cond in expr.args[1:]:
            if isinstance(cond, Held):
                out |= set(cond.alias.free_symbols)
            elif isinstance(cond, sp.Eq):
                out |= _free_symbols(cond.rhs, bound)
            else:
                out |= set(cond.free_symbols)
        return out
    if not expr.has(Expectation):
        return set(expr.free_symbols)
    out = set()
    for arg in expr.args:
        out |= _free_symbols(arg, bound)
    return out


def _definitional_renames(
    mapping: Mapping[sp.Expr, sp.Expr],
    *,
    rvs: Iterable[RV],
    description: str,
    assumptions: Tuple[str, ...],
) -> ModelIdentity:
    """A ``substitute`` identity whose every entry names an expression.

    A definition introduces ONE name: the right-hand side must be a single applied
    function head ``F(a_1, …, a_m)`` (or a symbol), and ``F`` defined as ``g`` is a
    function of exactly the free symbols of ``g``. An entry whose right-hand side
    is a compound expression (a name times a factor, a negated name), or gains or
    loses a free symbol (an atom renamed to a function of a time it does not depend
    on, a function of ``t`` renamed to a constant, a factor dropped), is not a
    definition, and is refused here with :class:`ValueError`. The check is
    necessary, not sufficient: it does not read the definition itself.
    """
    bound = {rv.symbol() for rv in rvs}
    for lhs, rhs in mapping.items():
        if not isinstance(rhs, (AppliedUndef, sp.Symbol)):
            raise ValueError(
                f"{rhs} is not a definition of {lhs}: a definition names the expression "
                f"by one function head or symbol, not by a compound expression")
        left, right = _free_symbols(lhs, bound), _free_symbols(rhs, bound)
        if left != right:
            raise ValueError(
                f"{rhs} is not a definition of {lhs}: the left side depends on "
                f"{sorted(map(str, left))}, the right side on {sorted(map(str, right))}")
    return ModelIdentity.substitute(mapping, description=description,
                                    assumptions=assumptions)


def bartlett_score_identity(
    *,
    T: RV,
    Delta: RV,
    Z: RV,
    beta: sp.Symbol,
    t_time: sp.Symbol,
) -> ModelIdentity:
    """Bartlett's first identity for the fixed-time estimating function.

    The pattern is ``Δ·(Z − 𝓔(t;β))`` with the risk set at the time ``t = t_time``
    (what ``E(·, given=(T >= t,))`` lowers to), and the identity states

        E_P[ Δ · (Z − 𝓔(t; β)) ] = 0.

    This holds at the root ``β`` of that equation, and in general nowhere else. It
    is not the zero mean of the Cox partial-likelihood score, which evaluates the
    risk set at the event time: at the Cox coefficient ``β_0`` of a
    proportional-hazards law ``E_P[Δ·(Z − 𝓔(T;β_0))] = 0`` while ``E_P[Δ·(Z −
    𝓔(t;β_0))]`` is in general not zero. Lowering both risk-set expectations to
    nested SymPy integrals yields the integrand pattern this identity collapses to
    zero.
    """
    Zs, Ts, Ds = Z.symbol(), T.symbol(), Delta.symbol()
    risk_num = lower(E(Zs * sp.exp(beta * Zs), given=(Ts >= t_time,)))
    risk_den = lower(E(sp.exp(beta * Zs), given=(Ts >= t_time,)))
    score = Ds * (Zs - risk_num / risk_den)
    # ``linear_combination_zero`` (not ``zero_in_expectation``) is the
    # right matcher here — after Gâteaux + ``expand``, the Bartlett
    # integrand ``Δ·(Z − 𝓔(t;β))·f(*all_rvs)`` is split into a *sum* of
    # Integrals over the joint density. The single-Integral matcher
    # would miss each one; the linear-combination matcher sees them all
    # and collapses the matched sub-Add to 0.
    return ModelIdentity.linear_combination_zero(
        integrand=score,
        description="Bartlett: E_P[Δ·(Z − 𝓔(t;β))] = 0 at the root β of this equation",
        assumptions=(
            "β is the root of E_P[Δ·(Z − 𝓔(t;β))] = 0 (Bartlett's first identity for "
            "this estimating function holds at its root only)",
        ),
    )


def risk_set_aliases(
    *,
    T: RV,
    Delta: RV,
    Z: RV,
    beta: sp.Symbol,
    t_time: sp.Symbol,
) -> List[ModelIdentity]:
    """Cosmetic ``substitute`` identity naming the Cox risk-set quantities.

    ``recognise_expectations`` (see
    :mod:`autoeif.identities.expectation_recognition`) already rewrites every
    full-joint risk-set integral

        ``∫ Z^k · exp(βZ) · H(T−t_time) · f(T,Δ,Z) d(T,Δ,Z)``

    as a structured

        ``Expectation(Z^k · exp(βZ) · H(T−t_time))``

    SymPy node, without any user-declared identity. This identity only
    renames that atom to ``S^(k)(t,β)``. ``H`` is SymPy's ``Heaviside`` with
    ``H(0) = 1/2``, which agrees with ``1{T ≥ t}`` except on the event ``T = t``;
    the two readings of ``S^(k)(t,β)`` coincide when ``P(T = t) = 0``.

    Partial-marginal aliases (``f_Z``, ``f_TZ``, ``f_TZ_atrisk``) are not
    emitted, and must not be: naming the refolder's intermediate nested-Integral
    shapes would stop the recogniser from seeing the full-joint risk-set
    integrand in one go.
    """
    Tv, Zv = T.symbol(), Z.symbol()
    S0 = sp.Function("S0")
    S1 = sp.Function("S1")
    S2 = sp.Function("S2")
    Y_at_risk = sp.Function("Y_at_risk")
    H_T = sp.Heaviside(Tv - t_time)

    # Cosmetic renames over the recogniser's Expectation atoms.
    # These are plain ``substitute`` because Expectation is structurally
    # exact (no limit-order ambiguity, no integrand-permutation issue).
    expectation_renames = _definitional_renames(
        {
            Expectation(sp.exp(Zv * beta) * H_T): S0(t_time, beta),
            Expectation(Zv * sp.exp(Zv * beta) * H_T): S1(t_time, beta),
            Expectation(Zv ** 2 * sp.exp(Zv * beta) * H_T): S2(t_time, beta),
            Expectation(H_T): Y_at_risk(t_time),
        },
        rvs=(T, Delta, Z),
        description="rename Expectation(Z^k·exp(βZ)·1{T≥t}) → S^(k)(t,β)",
        assumptions=(
            "definition: S^(0)(t,β) = E_P[exp(βZ)·1{T≥t}]",
            "definition: S^(1)(t,β) = E_P[Z·exp(βZ)·1{T≥t}]",
            "definition: S^(2)(t,β) = E_P[Z²·exp(βZ)·1{T≥t}]",
            "definition: Y_at_risk(t) = P(T ≥ t)",
            "the at-risk indicator is SymPy's Heaviside(T − t) (value 1/2 at T = t); "
            "it equals 1{T≥t} when P(T = t) = 0",
        ),
    )

    return [
        expectation_renames,
        # NOTE: no partial-marginal aliases (``f_TZ``, ``f_Z``,
        # ``f_TZ_atrisk``) are emitted. Naming the refolder's *intermediate*
        # nested-Integral shapes would *prevent* the recogniser from seeing
        # the full-joint risk-set integrand in one go: with such aliases on,
        # the inner ``∫f dΔ`` collapses to ``f_TZ`` and the outer
        # ``∫H·f_TZ dT`` collapses to ``f_TZ_atrisk``, leaving an outer
        # ``∫ Z^k·exp(βZ)·f_TZ_atrisk dZ`` that the recogniser doesn't
        # understand (``f_TZ_atrisk`` is not a registered density atom).
        # Without them the recogniser sees the original full-joint form
        # ``∫ Z^k·exp(βZ)·H(T-t)·f(T,Δ,Z) d(T,Δ,Z)`` and emits the clean
        # ``Expectation(Z^k·exp(βZ)·H(T-t))`` atom that
        # ``expectation_renames`` targets.
    ]


def cumulative_hazard_decomposition(
    *,
    T: RV,
    Delta: RV,
    Z: RV,
    beta: sp.Symbol,
) -> ModelIdentity:
    """Record the Doob–Meyer decomposition of the Cox counting process.

    Under proportional hazards with independent censoring, the counting process
    ``N(s) = 1{T ≤ s, Δ = 1}`` has the compensator ``∫_0^s Y(u)·exp(β_0 Z)·dΛ_0(u)``
    with ``Y(u) = 1{T ≥ u}``, so

        dN(s) = Y(s)·exp(β_0 Z)·dΛ_0(s) + dM(s)

    with ``M`` a martingale, and ``E_P[dN(s)] = S^(0)(s;β_0)·dΛ_0(s)``. The
    compensator of one observation's ``N`` is ``Y(s)·exp(β_0 Z)·dΛ_0(s)``, not the
    population ``S^(0)(s;β_0)·dΛ_0(s)``, which is its mean.

    The rewrite is the identity map: the entry records this assumption on the
    bundle's ``assumptions`` list and rewrites nothing. A derivation in the
    raw-density representation contains no ``dN(s)`` or ``dΛ_0(s)`` node for it to
    act on.
    """
    return ModelIdentity.custom(
        lambda expr: expr,  # identity rewrite: this entry records the assumption only
        description=("records the Doob–Meyer decomposition dN(s) = "
                     "Y(s)·exp(βZ)·dΛ_0(s) + dM(s); rewrites nothing"),
        assumptions=(
            "Doob-Meyer decomposition (proportional hazards, independent censoring): "
            "N(s) = 1{T ≤ s, Δ = 1} has compensator ∫_0^s Y(u)·exp(β_0 Z)·dΛ_0(u), "
            "Y(u) = 1{T ≥ u}, and dM(s) = dN(s) − Y(s)·exp(β_0 Z)·dΛ_0(s) is a "
            "martingale increment",
            "consequence: E_P[dN(s)] = S^(0)(s,β_0)·dΛ_0(s)",
        ),
    )


def fisher_information_alias(*, beta: sp.Symbol) -> ModelIdentity:
    """Record the definition of the Cox information ``I_β``.

    ``I_β = −∂_β E_P[U(β)] = E_P[Δ·(S^(2)/S^(0) − 𝓔²)(T;β)]`` for the Cox score
    ``U(O;β) = Δ·(Z − 𝓔(T;β))``; under proportional hazards ``I_β = ∫ E_P[(Z −
    𝓔(s;β))²·exp(βZ)·1{T ≥ s}] dΛ_0(s)``, the efficient Fisher information for β.

    The rewrite is the identity map: the entry records the definition on the
    bundle's ``assumptions`` list and rewrites nothing.
    """
    return ModelIdentity.custom(
        lambda expr: expr,  # identity rewrite: this entry records the assumption only
        description="records the definition of I_β (Cox information); rewrites nothing",
        assumptions=(
            "definition: I_β = −∂_β E_P[U(β)] = E_P[Δ·(S^(2)/S^(0) − 𝓔²)(T;β)] for "
            "U(O;β) = Δ·(Z − 𝓔(T;β)); under proportional hazards I_β = "
            "∫ E_P[(Z − 𝓔(s;β))²·exp(βZ)·1{T≥s}] dΛ_0(s), the efficient Fisher "
            "information for β",
        ),
    )


def cox_ph_identities(
    *,
    T: RV,
    Delta: RV,
    Z: RV,
    beta: sp.Symbol,
    t_time: sp.Symbol,
) -> List[ModelIdentity]:
    """Identity bundle for a derivation with Cox risk sets at the time ``t_time``.

    Returns a list of identities suitable for
    ``derive(..., identities=...)``. The bundle stacks:

    1. **Probability normalisation** — ``∫f = 1`` (generic).
    2. **Bartlett** — ``E_P[Δ·(Z − 𝓔(t;β))] = 0`` at the root β of that
       equation (:func:`bartlett_score_identity`).
    3. **Risk-set aliases** — ``substitute`` rules naming
       ``S^(0)``, ``S^(1)``, ``S^(2)`` and ``Y_at_risk`` (definitional).
    4. **Doob–Meyer and the information** — two entries whose rewrite is the
       identity map; they record the Doob–Meyer decomposition and the definition
       of ``I_β`` on the ``assumptions`` list.

    The ``EIFResult.assumptions`` audit will accumulate every entry's
    assumption strings.
    """
    return [
        probability_normalisation(),
        bartlett_score_identity(T=T, Delta=Delta, Z=Z, beta=beta, t_time=t_time),
        *risk_set_aliases(T=T, Delta=Delta, Z=Z, beta=beta, t_time=t_time),
        cumulative_hazard_decomposition(T=T, Delta=Delta, Z=Z, beta=beta),
        fisher_information_alias(beta=beta),
    ]


def cox_textbook_form(
    *,
    T: RV,
    Delta: RV,
    Z: RV,
    beta: sp.Symbol,
    t_time: sp.Symbol,
) -> List[ModelIdentity]:
    """Cosmetic renames and algebra applied after :func:`cox_ph_identities`.

    Returns four rules, each an equality of the two sides it rewrites:

    1. the risk-set atoms ``Expectation(Z^k·exp(βZ)·1{T ≥ t})`` and
       ``Expectation(Z^k·exp(βZ)·Y_T(t))`` (the ``CountingProcessRV`` at-risk atom)
       → ``S^(k)(t,β)`` (definitional);
    2. a ``together`` pre-pass (algebra);
    3. ``S^(1)(t,β) / S^(0)(t,β)`` → ``𝓔(t,β)``, the risk-set ratio (definitional);
    4. ``S^(1) = S^(0)·𝓔``, then ``expand`` and ``collect`` on ``Z* − 𝓔(t,β)``
       (definitional, then algebra).

    The names follow the Andersen–Gill (1982) martingale form

    .. math::

        \\phi_\\beta(O) = \\mathcal{I}_\\beta^{-1}\\,\\int_0^{\\infty}
            \\bigl(Z - \\mathcal{E}(s;\\beta)\\bigr)\\,dM(s),

    but the rules do not rewrite into it. The at-risk variance
    ``(S^(0)·S^(2) − S^(1)²)/S^(0)²`` at the time ``t`` is ``∂_β 𝓔(t;β)``, a
    function of ``t``, not the information ``I_β = E_P[Δ·∂_β 𝓔(T;β)]``; the at-risk
    term ``1{T* ≥ t}·exp(βZ*)`` is not its compensator increment
    ``Y*(t)·exp(βZ*)·dΛ_0(t)``; and a conditional moment ``E[exp(βZ) | Δ, T]`` is a
    function of ``(Δ, T)``, not ``S^(0)(t,β)``. No rule names any of these as
    another.
    """
    Tv, Zv = T.symbol(), Z.symbol()
    S0_fn = sp.Function("S0")
    S1_fn = sp.Function("S1")
    S2_fn = sp.Function("S2")
    curlE = sp.Function("curlE")
    Y_T = sp.Function(f"Y_{Tv.name}")
    H_T = sp.Heaviside(Tv - t_time)
    Y_T_v = Y_T(t_time)

    # The recogniser's risk-set atoms in their two spellings: the Heaviside
    # at-risk indicator 1{T ≥ t}, and the CountingProcessRV at-risk atom Y_T(t).
    ident_S_aliases = _definitional_renames(
        {
            Expectation(sp.exp(Zv * beta) * H_T): S0_fn(t_time, beta),
            Expectation(Zv * sp.exp(Zv * beta) * H_T): S1_fn(t_time, beta),
            Expectation(Zv ** 2 * sp.exp(Zv * beta) * H_T): S2_fn(t_time, beta),
            Expectation(sp.exp(Zv * beta) * Y_T_v): S0_fn(t_time, beta),
            Expectation(Zv * sp.exp(Zv * beta) * Y_T_v): S1_fn(t_time, beta),
            Expectation(Zv ** 2 * sp.exp(Zv * beta) * Y_T_v): S2_fn(t_time, beta),
        },
        rvs=(T, Delta, Z),
        description="Alias Expectation(Z^k·exp(βZ)·{1{T≥t}, Y(t)}) → S^(k)(t,β)",
        assumptions=(
            "definition: S^(0)(t,β) = E[exp(βZ)·Y(t)]",
            "definition: S^(1)(t,β) = E[Z·exp(βZ)·Y(t)]",
            "definition: S^(2)(t,β) = E[Z²·exp(βZ)·Y(t)]",
        ),
    )

    # 𝓔 := S^(1)/S^(0).
    ident_curlE = _definitional_renames(
        {S1_fn(t_time, beta) / S0_fn(t_time, beta): curlE(t_time, beta)},
        rvs=(T, Delta, Z),
        description="𝓔(s,β) := S^(1)(s,β) / S^(0)(s,β) (risk-set ratio)",
        assumptions=("definition: 𝓔 is the at-risk-weighted mean covariate",),
    )
    # A pre-pass that calls ``sp.together`` on the expression: the engine's raw
    # output is an Add of Mul terms over several denominators; the collect pass
    # below works on the expression over one denominator.
    ident_factor = ModelIdentity.custom(
        lambda expr: sp.together(expr),
        description="Pre-pass: sp.together to put the expression over one "
                    "denominator",
        assumptions=(),
    )

    # Final cosmetic pass: collect ``(Z* − 𝓔(s,β))`` as a common factor to
    # expose the textbook ``(Z* − 𝓔(s))`` shape. This is done by substituting
    # ``S_1 = S_0·𝓔`` and asking SymPy to collect on ``Z* − 𝓔``.
    Zi = Z.star()

    def _collect_textbook(expr):
        # First substitute S_1 → S_0·𝓔 so the (Z* − 𝓔) factor surfaces.
        out = expr.xreplace(
            {S1_fn(t_time, beta): S0_fn(t_time, beta) * curlE(t_time, beta)}
        )
        out = sp.expand(out)
        out = sp.collect(out, [Zi - curlE(t_time, beta)])
        return out

    ident_collect = ModelIdentity.custom(
        _collect_textbook,
        description="Collect (Z* − 𝓔(s,β)) as a common factor (textbook shape)",
        assumptions=(),
    )

    return [ident_S_aliases, ident_factor, ident_curlE, ident_collect]


__all__ = [
    "bartlett_score_identity",
    "risk_set_aliases",
    "cumulative_hazard_decomposition",
    "fisher_information_alias",
    "cox_ph_identities",
    "cox_textbook_form",
]
