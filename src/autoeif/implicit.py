"""Implicit Function Theorem path for ImplicitEstimand.

For an estimand defined implicitly as the solution β to

    E[ U(β, O, P) ] = 0,

the Efficient Influence Function of β is given by

    EIF_β = − [ ∂_β E[U] ]^{-1} · EIF_{E[U]}

where the numerator is assembled as ``u(o*) + E_P[D_P u](o*)`` (the centring
term ``−E_P[u]`` vanishes at the true β by the defining relation; see
:func:`derive_implicit`), and ∂_β E[U] is plain symbolic differentiation in β
(no perturbation).

This works because β is an algebraic parameter of the estimand, not the
perturbation scalar t, so ``sympy.diff(., β)`` is safe even on the lowered
expression that contains nested ``sp.Integral`` nodes (β does not appear in
any integration limit).
"""
from __future__ import annotations

import sympy as sp

from ._pipeline.compiler import lower
from ._pipeline.engine import gateaux_diff
from ._pipeline.refolder import refold
from ._pipeline.sifter import sift
from .dsl import ImplicitEstimand
from .symbols import all_stars


class ImplicitEstimandError(Exception):
    """Raised when the IFT path for an :class:`ImplicitEstimand` is ill-posed.

    The most common trigger is ``∂_β E[U] ≡ 0``, i.e. the moment
    equation does not actually depend on the parameter ``β`` — usually a
    user typo (wrong parameter handed to ``ImplicitEstimand`` or wrong
    expression for the score).
    """


def _at_observation(expr: sp.Expr) -> sp.Expr:
    """``U(o*)``: replace every FREE registered coordinate by its star.

    Scope-aware: a coordinate bound by an ``Integral`` inside ``expr`` (the
    integration variable of a lowered nuisance) is a dummy and stays as it is,
    however it is spelled -- the lowered form reuses the coordinate's own
    symbol as its bound variable, so a blind ``xreplace`` would evaluate the
    nuisance's integrand at the observation instead of the nuisance.
    """
    from .symbols import all_rvs, get_star

    stars = {rv: get_star(rv) for rv in all_rvs()}

    def _walk(node, bound):
        if isinstance(node, sp.Symbol):
            return node if node in bound else stars.get(node, node)
        if isinstance(node, sp.Integral):
            inner_bound = bound | {lim[0] for lim in node.limits}
            limits = tuple(
                tuple(part if i == 0 else _walk(part, inner_bound)
                      for i, part in enumerate(lim))
                for lim in node.limits)
            return sp.Integral(_walk(node.function, inner_bound), *limits)
        if not getattr(node, "args", None):
            return node
        new_args = tuple(_walk(a, bound) for a in node.args)
        if new_args == node.args:
            return node
        return node.func(*new_args)

    return _walk(expr, frozenset())


def apply_defining_relation(numerator: sp.Expr, lowered: sp.Expr) -> tuple[sp.Expr, bool]:
    """Apply ``E_P[U(O, β(P))] = 0`` to the sifted numerator — but only after
    VERIFYING that the terms it would remove are exactly that expectation.

    The Gâteaux derivative of ``E_P[U(·, β)]`` at fixed ``β`` along the
    point-mass path is ``U(o*, β) − E_P[U(·, β)]``. At ``β = β(P)`` the second
    term is zero by the very definition of the implicit parameter, so the
    influence function is ``−J⁻¹ U(o*, β(P))`` — the form every textbook writes.

    The sifter does not hand back ``E_P[U]`` as one atom: it distributes the
    centring integral over the summands of ``U`` (and SymPy may split it
    further), so there is nothing to substitute *by name*. Instead the
    point-mass-free integral terms of the numerator are collected, their
    integrands are recombined per set of integration limits, and the sum is
    checked symbolically to equal ``−∫ U f``, i.e. ``−lowered``. Only when that
    identity holds are the terms dropped. When ``U`` itself depends on ``P``
    (a Cox risk set, say) the point-mass-free part also carries nuisance
    derivatives, the check fails, and the numerator is returned untouched —
    the identity is never assumed, so a failed match costs a simplification,
    never correctness.

    :func:`derive_implicit` does not call this: it assembles the numerator
    without the centring term by construction. This function is the checked
    form of the same step for a numerator obtained by differentiating
    ``E_P[U]`` as a whole.

    Returns ``(numerator, applied)``.
    """
    stars = set(all_stars())
    terms = sp.Add.make_args(sp.expand(numerator))
    centring = [t for t in terms
                if t.atoms(sp.Integral) and not (t.free_symbols & stars)]
    if not centring:
        return numerator, False
    total = sp.expand(sp.Add(*centring) + lowered)
    by_limits: dict = {}
    rest = sp.S.Zero
    for t in sp.Add.make_args(total):
        ints = [a for a in sp.Mul.make_args(t) if isinstance(a, sp.Integral)]
        if len(ints) != 1:
            rest += t
            continue
        integral = ints[0]
        coeff = sp.Mul(*[a for a in sp.Mul.make_args(t) if a is not integral])
        by_limits[integral.limits] = by_limits.get(integral.limits, sp.S.Zero) \
            + coeff * integral.function
    if rest != 0 or any(sp.expand(v) != 0 for v in by_limits.values()):
        return numerator, False
    kept = [t for t in terms if t not in centring]
    return sp.Add(*kept) if kept else sp.S.Zero, True


def _convention_safe_simplify(expr: sp.Expr) -> sp.Expr:
    """``sp.simplify(expr)`` — accepted only if it kept every threshold as it was.

    ``simplify`` is a heuristic normaliser. On a smooth integrand it tidies the
    denominator into the factored form a reader expects (``−∫(A − m₀)² f``);
    on one carrying threshold indicators it can rewrite
    ``Heaviside(x, 1)`` as ``Heaviside(x)`` — a different function on
    the boundary — and leave ``∫ δ(β − y) f`` unevaluated. So the rewrite is
    checked rather than trusted: it is kept only when it introduces no
    threshold spelling that was not already present and no Dirac delta.
    Otherwise the sifted form is returned unchanged.
    """
    cand = sp.simplify(expr)
    if cand.atoms(sp.Heaviside) <= expr.atoms(sp.Heaviside) and (
            not cand.has(sp.DiracDelta) or expr.has(sp.DiracDelta)):
        return cand
    return expr


def derive_implicit(psi: ImplicitEstimand, nuisances: list | None = None,
                    notes: list | None = None, *, refold_result: bool = True) -> sp.Expr:
    """Return the symbolic EIF of the parameter β defined implicitly by E[U(β)] = 0.

    Parameters
    ----------
    psi : ImplicitEstimand
        Carrying ``parameter`` (sp.Symbol β) and ``equation`` (an Expectation
        that should equal zero at the true β).
    nuisances : list[Nuisance], optional
        Nuisances passed through to the refolder for cosmetic simplification.
    notes : list, optional
        Collector for the structural statements the derivation makes (the
        defining relation it applies, the class it recognised). They reach
        ``EIFResult.assumptions`` through :func:`autoeif.derive`.
    refold_result : bool, optional
        Preserve the same implicit derivative, defining relation, Jacobian and
        sifting, but omit cosmetic nuisance refolding when False.

    The class, and the two derivatives that must not be confused
    ---------------------------------------------------------------
    The moment functional is ``M(P, θ) = E_P[U(O, θ, η_P)]`` where ``η_P`` is a
    collection of P-dependent nuisance functionals, possibly indexed by
    parameters of their own (a risk set ``S(t; θ)``). Two derivatives enter::

        ∂_θ M(P, θ)   at fixed P   -- through every θ, INCLUDING those inside η
        D_P M(P, θ)   at fixed θ   -- through the outer law AND through η_P

    and the influence function is ``-(∂_θ M)^{-1} · D_P M``.

    ``D_P M`` is assembled from its two parts rather than matched after the
    fact. With ``u(o) = U(o, θ, η_P)`` lowered so that every nuisance is an
    explicit functional of the density::

        D_P ∫ u f  =  ∫ u (δ_{o*} − f)  +  ∫ (D_P u) f
                   =  u(o*)  −  E_P[u]   +  E_P[D_P u](o*)

    and ``E_P[u] = M(P, θ(P)) = 0`` is the defining relation of the parameter,
    so it is dropped -- as a stated structural assumption, because it holds
    at the true ``θ`` and nowhere else. What remains is the term every
    textbook writes, ``u(o*)``, plus the term that exists only when ``U``
    depends on ``P``: the perturbation propagated through the nuisances. A
    score with no P-dependence has ``D_P u = 0`` and recovers ``-J^{-1} U(o*)``.

    Two further steps:

    * the denominator ``∂_θ E[U]`` is passed through the SAME Dirac sifter as
      the numerator BEFORE any ``sp.simplify``. Differentiating a threshold
      indicator ``1{Y ≤ θ}`` in ``θ`` produces ``δ(θ − Y)``, and sifting it
      against the joint density is what yields the marginal density ``f_Y(θ)``
      that a quantile's influence function divides by;
    * ``sp.simplify`` is applied to the denominator only when
      :func:`_convention_safe_simplify` finds it harmless.
    """
    from .dsl import E as _E
    from .provenance import provenance_of
    from .symbols import all_nuisance_atoms

    if not isinstance(psi, ImplicitEstimand):
        raise TypeError(f"derive_implicit expects ImplicitEstimand, got {type(psi)!r}")

    beta = psi.parameter
    nuis = list(nuisances or [])
    collect = notes if notes is not None else []

    equation = psi.equation
    if getattr(equation, "given", ()) or getattr(equation, "over", ()):
        raise ImplicitEstimandError(
            "an ImplicitEstimand's equation must be an UNCONDITIONAL moment "
            "E_P[U(O, θ)] = 0; conditional or partially integrated moments "
            "define a different object")

    # Which nuisances does the score actually mention? Read off the call
    # sites before unfolding, because afterwards they are integrals.
    registry = all_nuisance_atoms()
    target = getattr(equation, "target", equation)
    mentioned = []
    if isinstance(target, sp.Basic):
        for node in sp.preorder_traversal(target):
            if isinstance(node, sp.Function):
                nz = registry.get(type(node))
                if nz is not None and nz.name not in mentioned:
                    mentioned.append(nz.name)

    lowered = lower(equation)              # ∫ u f
    u = lower(target)                      # U(o, θ, η_P), nuisances unfolded

    if provenance_of(u).varies_with_P:
        collect.append(
            "[structural] the score U depends on P through the nuisance(s) "
            + (", ".join(mentioned) if mentioned else "it contains")
            + ": the derivative of the moment functional includes the "
            "perturbation propagated through them (class: implicit "
            "estimating equation with P-dependent nuisances)")
    collect.append(
        f"[structural] the defining relation E_P[U(·, {beta})] = 0 was applied "
        f"to drop the centring term; the derived object is the influence "
        f"function at the true {beta}, the root of the moment equation")

    # Numerator, by construction: u(o*) + E_P[D_P u](o*).
    at_obs = _at_observation(u)
    du = gateaux_diff(u)
    propagated = sift(lower(_E(du))) if du != 0 else sp.S.Zero
    eif_eu = at_obs + propagated

    # Denominator: ∂_β E[U(β)] — plain calculus in β. β is a free symbol that
    # does not occur in any Integral's limits, so this is a safe operation
    # (the `Derivative` will commute through Integrals symbolically; sympy
    # leaves untouched any nodes it cannot evaluate; only the sensitivity
    # ∂_β E[U] is needed). The Dirac sifter then evaluates any
    # δ(β − Y) a threshold indicator produced; see the docstring.
    denom = sp.diff(lowered, beta)
    if denom.has(sp.DiracDelta):
        # Only a threshold indicator differentiated in β produces a delta;
        # the sifter evaluates it against the joint density. A δ-free
        # derivative is passed straight to the simplifier.
        denom = sift(denom)
    denom = _convention_safe_simplify(denom)
    if sp.simplify(denom) == 0:
        raise ImplicitEstimandError(
            f"∂_β E[U] simplifies to 0 — does your moment equation depend "
            f"on parameter {beta!r}?"
        )

    eif = -eif_eu / denom

    # The default runs the refolder even with no nuisances. Its constant-pulling
    # and total-density collapses are baseline cosmetic cleanup that the
    # downstream identity matchers depend on (e.g. Cox's risk-set aliases
    # need ``1 / Integral(...)`` factors pulled out of the outer integral so
    # the integrand pattern is exposed for ``substitute`` matching).
    if refold_result:
        eif = refold(eif, nuis)
    return eif
