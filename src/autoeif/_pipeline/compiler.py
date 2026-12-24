"""AST Lowering pass.

Recursively rewrites Expectation / Conditioning DSL nodes into nested
SymPy ``Integral`` expressions over the canonical joint density.

Rewrite rules
-------------
- E(g, over=(V,)) -> Integral(g * f_marginal_keep(V), (V, -oo, oo))
- E(g | V) -> Integral(g * f(V, ...) / f_marginal(V, ...), (every registered RV
  not in the conditioning set))
- E(g | Eq(R, c)) -> substitute R := c in g and inside the joint density
  factor; integrate over the remaining registered RVs.

Conditioning marginals are written as Integrals of the SAME canonical
``JOINT_DENSITY`` over the variables NOT in the conditioning set; an explicit
``Density(rv)`` lowers to the perturbed marginal atom ``f_rv``.
"""
from __future__ import annotations

from typing import Iterable, Tuple

import sympy as sp

from ..dsl import RV, Conditioning, CountingProcessRV, Density, Expectation, Nuisance, Prob
from ..symbols import JOINT_DENSITY, MARGINAL_DENSITY, all_nuisance_atoms, all_rvs


def _split_conditions(conds: Tuple) -> tuple[dict, list, list]:
    """Return ``(subs, free, relations)``.

    - ``subs``      — ``{sym: const}`` substitutions from ``Eq(sym, const)``.
    - ``free``      — conditioning Symbols (e.g. ``E[Y | X]`` puts ``X`` here).
    - ``relations`` — non-equality relational nodes (``Ge``, ``Le``, ``Gt``,
      ``Lt``) on registered RVs. ``_lower_expectation`` converts each to a
      ``Heaviside(·)`` multiplicative factor on the integrand AND on the
      conditioning marginal so ``f(·|cond)`` is normalised.
      This propagates the Cox at-risk indicator ``Y(s) = 1{T ≥ s}``
      through the lowering.
    """
    subs: dict = {}
    free: list = []
    relations: list = []
    rv_symbols = set(all_rvs())
    for c in conds:
        if isinstance(c, RV):
            free.append(c.symbol())
        elif isinstance(c, sp.Eq):
            lhs, rhs = c.lhs, c.rhs
            if isinstance(lhs, sp.Symbol):
                key, value = lhs, rhs
            elif isinstance(rhs, sp.Symbol):
                key, value = rhs, lhs
            else:
                raise NotImplementedError(
                    f"conditioning event {c} is not an equality of one coordinate "
                    "with a value; it would be silently dropped, so it is refused")
            if value.free_symbols & rv_symbols:
                raise NotImplementedError(
                    f"conditioning event {c} equates a coordinate with another "
                    "random coordinate; only fixed values are supported")
            if key in subs and subs[key] != value:
                raise ValueError(
                    f"contradictory conditioning: {key} is fixed to both "
                    f"{subs[key]} and {value}")
            subs[key] = value
        elif isinstance(c, sp.Rel) and not isinstance(c, sp.Eq):
            relations.append(c)
        elif isinstance(c, sp.Symbol):
            free.append(c)
        else:
            raise NotImplementedError(
                f"conditioning on {c!r} is not supported (only a coordinate, "
                "an equality with a value, or an order relation); it would be "
                "silently dropped, so it is refused")
    return subs, free, relations


def _heaviside_weight(relations: list) -> sp.Expr:
    """Convert a list of relational conditions into a ``Heaviside`` product.

    Non-strict comparisons include the boundary; strict comparisons exclude
    it. This distinction is necessary for counting laws and atomic mixtures.

    Returns ``sp.S.One`` if ``relations`` is empty.
    """
    weight = sp.S.One
    for r in relations:
        if isinstance(r, (sp.GreaterThan, sp.StrictGreaterThan,
                          sp.LessThan, sp.StrictLessThan)):
            indicator = _event_indicator(r)
            if not isinstance(indicator, sp.Heaviside):
                weight *= indicator
                continue
            # Preserve the canonical half-at-zero representation when a
            # nondegenerate continuous affine coordinate makes the boundary
            # null. Counting coordinates cannot use that convention.
            from ..symbols import _REGISTRY

            argument = indicator.args[0]
            for meta in _REGISTRY.values():
                slope = sp.expand(argument).coeff(meta.symbol, 1)
                remainder = sp.expand(argument - slope * meta.symbol)
                if (meta.continuous and not slope.has(meta.symbol)
                        and not remainder.has(meta.symbol)
                        and slope.is_real is True and slope.is_finite is True
                        and slope.is_zero is False):
                    indicator = sp.Heaviside(argument)
                    break
            weight *= indicator
        else:
            # Unknown relational shape — preserve as-is so the user sees it.
            weight *= sp.Piecewise((sp.S.One, r), (sp.S.Zero, True))
    return weight


def _density_with_substitution(subs: dict) -> sp.Expr:
    """Build f(V1, V2, ...) over all registered RVs, with substitutions applied positionally."""
    args = []
    for v in all_rvs():
        args.append(subs.get(v, v))
    return JOINT_DENSITY(*args)


def _marginal(over_keep: Iterable[sp.Symbol], subs: dict,
              weight: sp.Expr = sp.S.One) -> sp.Expr:
    """Marginalise the joint density down to the variables in `over_keep`,
    holding any substitutions in `subs` fixed.

    ``weight`` is an optional multiplicative factor applied to the joint
    density before integration. Used by ``_lower_expectation`` to weight
    the conditioning marginal by relational at-risk indicators (Heaviside
    factors) so ``f(·|T ≥ s)`` is normalised.
    """
    keep = set(over_keep)
    integrate_out = [v for v in all_rvs() if v not in keep and v not in subs]
    body = _density_with_substitution(subs) * weight
    expr = body
    for v in integrate_out:
        expr = sp.Integral(expr, (v, -sp.oo, sp.oo))
    return expr


def _alpha_rename_bound(expr: sp.Expr, clash: set) -> sp.Expr:
    """Rename every integration variable in ``clash`` to a fresh symbol.

    Uniform renaming of a bound variable throughout its scope -- inner
    binders of the same name included -- preserves the integral's meaning; it
    is exactly the alpha-conversion that makes a substitution into the body
    capture-free. The new symbol keeps the ``real`` assumption so the sifter's
    delta rules see the same kind of coordinate they saw before.
    """
    if not clash or not isinstance(expr, sp.Basic):
        return expr

    def _rename(node):
        if not isinstance(node, sp.Integral):
            return node
        bound = [lim[0] for lim in node.limits if lim[0] in clash]
        if not bound:
            return node
        fresh = {v: sp.Dummy(f"{v.name}_bound", real=True) for v in bound}
        from ..density_binding import record_raw_alias

        for original, replacement in fresh.items():
            record_raw_alias(original, replacement)
        limits = tuple(
            tuple(fresh.get(part, part) if i == 0 else part.xreplace(fresh)
                  for i, part in enumerate(lim))
            for lim in node.limits
        )
        return sp.Integral(node.function.xreplace(fresh), *limits)

    # Outermost first: ``replace`` walks bottom-up, which is fine because a
    # renamed inner binder no longer clashes and the outer renaming then
    # leaves it alone.
    return expr.replace(lambda n: isinstance(n, sp.Integral), _rename)


def _unfold_nuisance_atoms(expr: sp.Expr) -> sp.Expr:
    """Substitute every registered Nuisance atom call site in ``expr`` with
    the lowered form of that Nuisance's ``expr`` field.

    Idempotent: once an atom is unfolded, the resulting AST contains the
    raw lowered form (e.g. ``∫ y · f(...) / f(...) dy``) rather than the
    placeholder Function call, so a second pass is a no-op.

    Single-declaration mode: lets users write
    ``E(mu1, over=Z)`` — where ``mu1`` is a Nuisance — and have the
    compiler produce the same AST as the explicit ``E(E(Y | (Eq(A,1), Z)),
    over=Z)`` form.
    """
    registry = all_nuisance_atoms()
    if not registry:
        return expr
    if not isinstance(expr, sp.Basic):
        return expr
    # Collect every call site of every registered nuisance Function class
    # in a single sweep, then replace once. Each atom maps to the lowered
    # form of its corresponding nuisance.expr. If the call has explicit
    # arguments (e.g. ``mu1(Z)``), those args replace the conditioning RVs
    # of the lowered expression positionally; arity 0 is the canonical
    # ``mu1.atom()`` form, in which case the lowered expression is left as
    # written in registered RV symbols.
    subs: dict = {}
    for node in sp.preorder_traversal(expr):
        if not isinstance(node, sp.Function):
            continue
        nuisance = registry.get(type(node))
        if nuisance is None:
            continue
        if node in subs:
            continue
        # Recursively lower the nuisance.expr (which may itself reference
        # other nuisances).
        lowered = lower(nuisance.expr)
        params = tuple(getattr(nuisance, "params", ()) or ())
        if params:
            if len(node.args) != len(params):
                raise ValueError(
                    f"nuisance {nuisance.name!r} takes parameters "
                    f"{tuple(str(x) for x in params)}; call site {node} has "
                    f"{len(node.args)} argument(s)")
            # Capture avoidance. The argument of a call site may be an
            # observation coordinate the lowered body integrates over --
            # ``S(T)`` for a risk set ``int ... 1{T >= t} ... dT`` -- and a
            # plain substitution ``t -> T`` would turn a free coordinate into
            # a bound one, which is not evaluation at the observation's time
            # but a different integral. So every integration variable of the
            # body that the arguments mention is renamed first.
            clash = set().union(*(a.free_symbols for a in node.args)) if node.args else set()
            lowered = _alpha_rename_bound(lowered, clash)
            lowered = lowered.xreplace(dict(zip(params, node.args)))
            subs[node] = lowered
            continue
        if node.args:
            # Best-effort positional rebind: map the conditioning RV
            # symbols of the lowered nuisance expression onto the call's
            # explicit arguments. The nuisance's natural conditioning RVs
            # are the free symbols in lowered that are also registered RVs.
            cond_rvs = [s for s in lowered.free_symbols if s in set(all_rvs())]
            if len(cond_rvs) != len(node.args):
                raise ValueError(
                    f"nuisance {nuisance.name!r} takes {len(cond_rvs)} "
                    f"conditioning argument(s); call site {node} has "
                    f"{len(node.args)} argument(s)"
                )
            rebind = {s: a for s, a in zip(
                sorted(cond_rvs, key=lambda x: x.name), node.args
            )}
            clash = set().union(*(a.free_symbols for a in node.args))
            lowered = _alpha_rename_bound(lowered, clash)
            lowered = lowered.xreplace(rebind)
        subs[node] = lowered
    if not subs:
        return expr
    def replace(node):
        # Ordinary xreplace calls Max(*args) with evaluation enabled. A closed
        # conditional-mean Integral is classified as a numerical expression,
        # although its density is still symbolic; SymPy then tries to compare
        # it numerically and rejects it. Keep the exact lowered operands and
        # defer ordering to the branch-derivative rule instead. This
        # neither marks an arbitrary expression real nor replaces a derivative
        # by a nuisance/template. Any required domain property remains an
        # explicit, undischarged obligation.
        if node in subs:
            return subs[node]
        if not node.args:
            return node
        args = tuple(replace(arg) for arg in node.args)
        if args == node.args:
            return node
        if isinstance(node, (sp.Max, sp.Min)):
            from .engine import _record_obligation
            from .selector import selector_class_for

            if any(a.is_extended_real is False or a.is_finite is False
                   for a in args):
                raise ValueError(
                    "Max/Min nuisance branches must be finite and real-valued"
                )
            # ``evaluate=False`` clears this one construction only: the next
            # ``xreplace``/``subs`` into the result -- which the identity loop,
            # the refolder and any caller perform -- rebuilds the selector
            # through ``self.func(*args)`` with evaluation back on and raises
            # the same ValueError. The tolerance therefore lives on the class;
            # see ``_pipeline/selector.py``. Semantics, operands and the
            # obligation below are unchanged.
            rebuilt = selector_class_for(node)(*args)
            _record_obligation(
                "model",
                "each lowered Max/Min branch is finite and real-valued almost "
                "surely; conditional-mean branches require integrable real "
                "outcomes and positive conditioning probabilities/densities",
                origin="extremum_domain",
                target=sp.srepr(rebuilt),
            )
            return rebuilt
        return node.func(*args)

    return replace(expr)


def _event_indicator(event) -> sp.Expr:
    """The indicator ``1{event}`` in the DSL's own spelling."""
    if isinstance(event, sp.Eq):
        return sp.DiracDelta(event.lhs - event.rhs)
    if isinstance(event, (sp.Ge, sp.Gt)):
        return sp.Heaviside(event.lhs - event.rhs, 1 if isinstance(event, sp.Ge) else 0)
    if isinstance(event, (sp.Le, sp.Lt)):
        return sp.Heaviside(event.rhs - event.lhs, 1 if isinstance(event, sp.Le) else 0)
    if isinstance(event, sp.Expr):
        return event                      # already an indicator-valued expression
    raise TypeError(f"Prob event {event!r} is not an equality, an order relation or an expression")


def check_closed_target(lowered: sp.Expr) -> None:
    """Refuse a lowered TOP-LEVEL target that still has a free observation
    coordinate (it is then not a functional of P). Not applied inside
    ``lower`` itself: intermediate nuisances / nested expectations are
    legitimately open until an enclosing expectation integrates them."""
    dangling = lowered.free_symbols & set(all_rvs())
    if dangling:
        raise NotImplementedError(
            "target is not a functional of P: coordinate(s) "
            f"{sorted(str(v) for v in dangling)} are neither integrated nor "
            "conditioned on")


def lower(node) -> sp.Expr:
    """Recursively lower an Expectation / DSL expression to a SymPy AST."""
    from ..density_binding import record_raw_registry

    record_raw_registry()
    if isinstance(node, sp.Basic) and node.has(sp.KroneckerDelta):
        raise NotImplementedError(
            "KroneckerDelta is not supported by autoeif's pipeline. "
            "Declare discrete random variables via RV(name, continuous=False) "
            "and write indicator constraints as sp.DiracDelta(R - 1); a "
            "KroneckerDelta in a target is not lowered."
        )
    if isinstance(node, Nuisance):
        # Single-declaration mode: a Nuisance handed in as a target (e.g.
        # ``E(mu1, over=Z)``) lowers to its canonical atom; the unfold
        # pass at the top of the lowering substitutes it with the lowered
        # ``nuisance.expr``. Atoms only — no DSL-level expansion here so
        # the substitution is unambiguous.
        return _unfold_nuisance_atoms(node.atom())
    if isinstance(node, Expectation):
        return _unfold_nuisance_atoms(_lower_expectation(node))
    if isinstance(node, Conditioning):
        return _unfold_nuisance_atoms(_lower_expectation(
            Expectation(target=node.target, given=node.conditions, over=())
        ))
    if isinstance(node, Prob):
        # ``Prob(event, given)`` is the conditional expectation of the event's
        # indicator: ``P(R = 1 | X) = E[1{R = 1} | X]``. The indicator is
        # spelled the way the rest of the DSL spells it -- ``DiracDelta(R - 1)``
        # for an equality on a (discrete) coordinate, which the sifter turns
        # into the corresponding density slot, and a ``Heaviside`` for an
        # order relation -- so a ``Nuisance`` declared as a ``Prob`` can be
        # referenced by its atom inside an estimand exactly like one declared
        # as an ``E``.
        return _unfold_nuisance_atoms(_lower_expectation(
            Expectation(target=_event_indicator(node.event),
                        given=tuple(node.given), over=())
        ))
    if isinstance(node, Density):
        # ``Density(rv)`` lowers to the perturbed marginal density block
        # f_{rv}(rv). The Gateaux rule for this Function is registered in
        # ``symbols.py``.
        rv_sym = node.rv.symbol()
        return MARGINAL_DENSITY[rv_sym](rv_sym)
    if isinstance(node, CountingProcessRV):
        # CountingProcessRV is an opaque triplet wrapper — the user
        # invokes ``rv.dN(s)``/``rv.Y(s)`` directly to get the perturbed
        # SymPy Function call sites; nothing to lower at the DSL level.
        # Raise: passing the bare RV handle into ``lower()`` is almost
        # certainly a user error.
        raise TypeError(
            "CountingProcessRV is opaque — call .dN(s) / .Y(s) on it to "
            "get the lowered SymPy atom."
        )
    if isinstance(node, RV):
        return node.symbol()
    if isinstance(node, sp.Expr):
        return _unfold_nuisance_atoms(node)
    return sp.sympify(node)


def _lower_expectation(e: Expectation) -> sp.Expr:
    inner = lower(e.target)

    subs, free, relations = _split_conditions(tuple(e.given))
    if subs:
        # Conditioning substitutes only free coordinate occurrences. An inner
        # expectation has already lowered to an Integral that binds its own
        # coordinate; xreplace would also replace that bound variable (even by
        # a constant). Keep its registered RV symbol intact for refolding.
        inner = inner.subs(subs, simultaneous=True)
    weight = _heaviside_weight(relations)

    if e.over:
        if e.given:
            raise NotImplementedError(
                "E(..., given=..., over=...) has no defined meaning (the "
                "conditioning marginal is not normalised); write the inner "
                "conditional expectation explicitly, E(E(g | given), over=...)")
        keep_vars = tuple(v.symbol() for v in e.over)
        marg = _marginal(keep_vars, subs, weight=weight)
        body = inner * weight * marg
        for v in keep_vars:
            body = sp.Integral(body, (v, -sp.oo, sp.oo))
        return body

    if free or subs or relations:
        cond_vars = tuple(c for c in free if isinstance(c, sp.Symbol))
        # Conditional expectations integrate ALL non-conditioning RVs out of
        # the joint density, not just the RVs that happen to appear free in
        # ``inner``. Otherwise an expectation like ``E[Y | Γ=1, X]`` over a
        # joint with a fourth RV ``A`` (not in conds, not the target) leaves
        # ``A`` dangling as a free symbol in the lowered conditional.
        all_rv_set = set(all_rvs())
        integrate_vars = all_rv_set - set(cond_vars) - set(subs)
        joint = _density_with_substitution(subs)
        denom = _marginal(cond_vars, subs, weight=weight)
        body = inner * weight * joint / denom
        for v in sorted(integrate_vars, key=lambda s: s.name):
            body = sp.Integral(body, (v, -sp.oo, sp.oo))
        return body

    # Unconditional expectation ``E_P[g(V)] = ∫ g(v) f(v) dv`` integrates over
    # EVERY registered RV, not merely the RVs that happen to appear free in
    # ``inner``. The joint density depends on all of them, so integrating a
    # strict subset leaves a function of the remaining RVs rather than the
    # scalar ``E_P[g]``.
    #
    # Integrating only the RVs free in ``inner`` would leave:
    #   * ``E[1]`` as the bare density ``f(Y)`` with no Integral at all, so
    #     the Gâteaux engine would differentiate an unintegrated density and
    #     emit ``δ(Y−Y*) − f(Y)`` instead of ``0``.
    #   * ``E[Y]`` in a model with RVs ``(Y, Z)`` as ``∫ Y·f(Y,Z) dY``,
    #     leaving ``Z`` dangling.
    #
    # This mirrors the conditional branch above, which already integrates all
    # non-conditioning RVs for exactly the same reason.
    # NOTE on binding: ``inner`` may itself contain Integrals that bind one of
    # these RVs as a dummy (a lowered inner conditional expectation such as
    # ``E[Y|X]`` binds ``Y``). These bindings are not alpha-renamed. Such expressions are wrapped as they stand —
    # whenever the RV is also free in ``inner`` — and every downstream pass
    # (refolder, sifter, expectation recogniser) matches on the un-renamed
    # symbol names. Renaming would break that pattern matching.
    # SymPy's own scoping treats the inner binding correctly.
    ordered_vars = sorted(set(all_rvs()), key=lambda s: s.name)
    body = inner * _density_with_substitution({})
    for v in ordered_vars:
        body = sp.Integral(body, (v, -sp.oo, sp.oo))
    return body
