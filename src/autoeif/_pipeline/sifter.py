"""Dirac/Kronecker sifter — recursive AST visitor.

Rules:
  1. Sifting:    Integral(g(v) * DiracDelta(v - v*) * h, (v, -oo, oo)) -> g(v*) * h
  2. Indicator:  DiracDelta(c - v*) for registered DISCRETE v* and numeric c
                 -> KroneckerDelta(c, v*) (order zero, unit affine slope only)
  3. Derivative-of-Delta integration by parts
  4. Residual zeroing

Rule 4 detects integrals of the form

    ∫ ( h(v) − ∫ h(v') f(v', cond)/f(cond) dv' ) · f(v, cond)/f(cond)  dv

which is identically 0 because the inner Integral is exactly E[h(V)|cond],
i.e. the conditional expectation of the same residual against the same
weight. This pattern arises naturally when the Gateaux engine differentiates
nuisances of the form E[h(V)|cond] against an outer expectation that
integrates the residual back against the same conditional weight.
"""
from __future__ import annotations

import sympy as sp

from .._cache import expr_cache


def _split_factors(integrand: sp.Expr) -> tuple[list[sp.Expr], list[sp.Expr]]:
    """Split a Mul into (delta-bearing factors, other factors)."""
    if isinstance(integrand, sp.Mul):
        terms = list(integrand.args)
    else:
        terms = [integrand]
    deltas, rest = [], []
    for t in terms:
        if t.has(sp.DiracDelta):
            deltas.append(t)
        else:
            rest.append(t)
    return deltas, rest


def _solve_linear_in_var(arg: sp.Expr, var: sp.Symbol):
    """Return a root only for a real affine argument with nonzero slope.

    Selecting one root of a nonlinear argument drops the other roots and
    their Jacobians. Unknown or degenerate slopes require a separate rule.
    """
    a = sp.expand(arg)
    coeff = a.coeff(var, 1)
    rest = a - coeff * var
    if (not coeff.has(var) and not rest.has(var)
            and coeff.is_real is True and coeff.is_finite is True
            and coeff.is_zero is False):
        from ..symbols import _REGISTRY

        # Scaling requires positive evidence of a Lebesgue coordinate. A
        # real Dummy may be an alpha-renamed counting coordinate; unknown
        # measure is not permission to apply a continuous Jacobian.
        if coeff not in (1, -1) and not any(
                meta.symbol == var and meta.continuous for meta in _REGISTRY.values()):
            return []
        return [-rest / coeff]
    return []


def _rebinds(node: sp.Basic, var: sp.Symbol) -> bool:
    """True when ``node`` is an Integral that binds ``var`` as one of its dummies."""
    return isinstance(node, sp.Integral) and any(lim[0] == var for lim in node.limits)


def _find_delta_for(expr: sp.Expr, var: sp.Symbol) -> tuple[sp.DiracDelta, sp.Expr] | None:
    """Locate a DiracDelta anywhere in ``expr`` whose argument can be solved for
    ``var``, without entering a subtree that rebinds ``var``.

    A subtree that rebinds ``var`` (an Integral with ``var`` among its dummies)
    is skipped, and the search continues with its siblings: a normalising
    marginal ``∫ f dvar`` routinely sits *next to* the factor that carries the
    delta (every conditional density is such a ratio), so the search must not
    stop at a rebinding subtree.

    Returns (delta_node, point) on success, else None. Left-to-right preorder,
    so the choice of delta is deterministic.
    """
    stack: list[tuple[sp.Basic, frozenset[sp.Symbol]]] = [(expr, frozenset())]
    while stack:
        node, crossed = stack.pop()
        if _rebinds(node, var):
            continue
        if isinstance(node, sp.DiracDelta):
            if len(node.args) > 1 and node.args[1] != 0:
                continue
            arg = node.args[0]
            if arg.has(var):
                sol = _solve_linear_in_var(arg, var)
                slope = sp.expand(arg).coeff(var, 1)
                if sol and not ((sol[0].free_symbols | slope.free_symbols) & crossed):
                    return node, sol[0]
            continue
        # Only linear multiplicative/integral contexts can expose a delta as
        # an integration measure. In particular, a reciprocal, power, function
        # or nested sum containing a delta is not a delta factor of the whole
        # expression. Moving inner limits also prevent interchanging integrals.
        args: tuple[sp.Basic, ...]
        if isinstance(node, sp.Integral):
            if any(var in endpoint.free_symbols
                   for lim in node.limits for endpoint in lim[1:]):
                continue
            args = (node.function,)
            crossed = crossed | frozenset(lim[0] for lim in node.limits)
        elif isinstance(node, sp.Mul):
            args = node.args
        else:
            args = ()
        stack.extend((arg, crossed) for arg in reversed(args))
    return None


def _consume_free(expr: sp.Basic, target: sp.Basic, var: sp.Symbol) -> sp.Basic:
    """Replace every occurrence of ``target`` by 1 where ``var`` is free."""
    if _rebinds(expr, var):
        return expr
    if expr == target:
        return sp.S.One
    args = getattr(expr, "args", ())
    if not args:
        return expr
    new = tuple(_consume_free(a, target, var) for a in args)
    return expr if new == tuple(args) else expr.func(*new)


def _subs_free(expr: sp.Basic, var: sp.Symbol, point: sp.Expr) -> sp.Basic:
    """``var -> point`` wherever ``var`` is free; a subtree that rebinds ``var``
    is left untouched, so a marginal over the same coordinate keeps its dummy."""
    if _rebinds(expr, var):
        return expr
    if expr == var:
        return point
    args = getattr(expr, "args", ())
    if not args:
        return expr
    new = tuple(_subs_free(a, var, point) for a in args)
    return expr if new == tuple(args) else expr.func(*new)


def _expand_derivatives_over_deltas(expr: sp.Expr) -> sp.Expr:
    """Distribute ``Derivative`` over Add/Mul factors that carry a DiracDelta.

    Without this pre-pass a node like ``Derivative(δ_prod − f, X)`` is opaque
    to the sifter. Calling ``.doit()`` on such Derivatives flattens them into
    ``Derivative(δ_prod, X) − Derivative(f, X)`` and further into compact
    ``DiracDelta(X − X*, 1) · ...`` factors that Rule 3 can dispatch on.
    """
    return expr.replace(
        lambda x: isinstance(x, sp.Derivative) and x.expr.has(sp.DiracDelta),
        lambda x: x.doit(),
    )


def _try_sift_one(integrand: sp.Expr, var: sp.Symbol) -> sp.Expr | None:
    """Apply sifting rules to a single integration variable.

    Returns the integrand with the matching delta consumed and var -> point
    substituted; or None if no rule fired.
    """
    # Rule 4 — Residual zeroing.
    # Run BEFORE expanding the Mul, since `expand_mul` distributes
    # `(h(v) − E[h|cond]) · w` into a Sum and breaks the structural pattern.
    zeroed_pre = _try_residual_zeroing(integrand, var)
    if zeroed_pre is not None:
        return zeroed_pre

    # Rule 3 pre-pass — expand Derivatives whose body contains a DiracDelta
    # so the IBP branch below can dispatch on the resulting compact form.
    expanded = sp.expand_mul(_expand_derivatives_over_deltas(integrand))

    # If expanded is a Sum, sift each addend independently.
    if isinstance(expanded, sp.Add):
        new_terms = []
        any_sifted = False
        for term in expanded.args:
            sifted = _try_sift_one(term, var)
            if sifted is not None:
                any_sifted = True
                new_terms.append(sifted)
            else:
                new_terms.append(sp.Integral(term, (var, -sp.oo, sp.oo)))
        if any_sifted:
            return sp.Add(*new_terms)
        return None

    # A single coordinate cannot consume multiple delta distributions. They
    # may be hidden in separate Integral factors rather than a visible power.
    # Counting only free occurrences preserves unrelated inner binders.
    stack = [expanded]
    constraints = 0
    while stack:
        node = stack.pop()
        if _rebinds(node, var):
            continue
        if isinstance(node, sp.DiracDelta) and var in node.free_symbols:
            constraints += 1
            if constraints > 1:
                return None
        stack.extend(getattr(node, "args", ()))

    # Rule 1 (top-level Mul): direct delta (order 0) in the product.
    deltas, rest = _split_factors(expanded)
    for d in deltas:
        if isinstance(d, sp.DiracDelta) and (len(d.args) == 1 or d.args[1] == 0):
            arg = d.args[0]
            # Skip deltas that do not constrain `var`.
            if not arg.has(var):
                continue
            sol = _solve_linear_in_var(arg, var)
            if not sol:
                continue
            point = sol[0]
            others = [x for x in deltas if x is not d] + rest
            slope = sp.expand(arg).coeff(var, 1)
            from .compiler import _alpha_rename_bound

            remainder = _alpha_rename_bound(sp.Mul(*others), point.free_symbols)
            return _subs_free(remainder, var, point) / sp.Abs(slope)

    # Rule 3 (IBP for derivative-of-Delta): a top-level factor that represents
    # the k-th derivative of δ(var - v*) sifts via repeated integration by parts:
    #     ∫ g(var) ∂^k_var δ(var - v*) dvar  ->  (-1)^k ∂^k_var g(var) |_{var=v*}
    # Two surface forms are accepted (separate from Rule 1):
    #   a) ``Derivative(DiracDelta(var - v*), var, ..., var)`` (k var-args)
    #   b) ``DiracDelta(var - v*, k)`` — sympy's compact higher-order delta.
    for d in deltas:
        inner_arg = None
        k = 0
        if isinstance(d, sp.Derivative) and isinstance(d.expr, sp.DiracDelta):
            if len(d.expr.args) == 2 and d.expr.args[1] != 0:
                continue  # nested higher-order delta — let other passes handle
            inner_arg = d.expr.args[0]
            k = sum(n for (s, n) in d.variable_count if s == var)
            if k == 0 or sum(n for (_, n) in d.variable_count) != k:
                continue  # mixed-variable derivative: not a clean IBP target
        elif isinstance(d, sp.DiracDelta) and len(d.args) == 2 and d.args[1] != 0:
            inner_arg = d.args[0]
            k = int(d.args[1])
        if inner_arg is None:
            continue
        from ..symbols import _REGISTRY

        if not any(meta.symbol == var and meta.continuous for meta in _REGISTRY.values()):
            continue
        sol = _solve_linear_in_var(inner_arg, var)
        if not sol:
            continue
        point = sol[0]
        others = [x for x in deltas if x is not d] + rest
        g = sp.Mul(*others)
        from .compiler import _alpha_rename_bound

        g = _alpha_rename_bound(g, point.free_symbols)
        slope = sp.expand(inner_arg).coeff(var, 1)
        # Compact delta derivatives differentiate the ARGUMENT; an explicit
        # spatial Derivative instead already includes the chain-rule slope.
        scale = sp.Abs(slope)
        if isinstance(d, sp.DiracDelta):
            scale *= slope ** k
        return ((-1) ** k) * _subs_free(sp.diff(g, (var, k)), var, point) / scale

    # Rule 1 (deep search): delta buried inside a nested Integral whose dummy isn't var.
    found = _find_delta_for(expanded, var)
    if found is not None:
        delta_node, point = found
        consumed = _consume_free(expanded, delta_node, var)
        from .compiler import _alpha_rename_bound

        consumed = _alpha_rename_bound(consumed, point.free_symbols)
        slope = sp.expand(delta_node.args[0]).coeff(var, 1)
        return _subs_free(consumed, var, point) / sp.Abs(slope)

    return None


# ----------------------------------------------------------------------
# Rule 4 helpers (residual zeroing)                                     #
# ----------------------------------------------------------------------
def _matches_conditional_expectation(
    candidate: sp.Expr, h_expr: sp.Expr, weight: sp.Expr, var: sp.Symbol
) -> bool:
    """True iff `candidate` is structurally  ∫ h_expr(v') * weight(v') dv'
    where h_expr and weight have `var` substituted to a fresh dummy v'.

    Any single-variable Integral whose body is the product
    `h(v') * weight(v')` (modulo SymPy's algebraic flattening) is accepted.
    """
    if not isinstance(candidate, sp.Integral):
        return False
    if len(candidate.limits) != 1:
        return False
    (dummy, lo, hi) = candidate.limits[0]
    if (lo, hi) != (-sp.oo, sp.oo):
        return False
    # Use `.subs` (not `.xreplace`) so bound dummies inside nested Integrals
    # are NOT renamed — only the FREE occurrence of `var` is replaced.
    expected_h = h_expr.subs(var, dummy)
    expected_w = weight.subs(var, dummy)
    expected_body = sp.expand_mul(expected_h * expected_w)
    actual_body = sp.expand_mul(candidate.function)
    # Use cheap algebraic equality first; only fall back to full simplify
    # if direct comparison fails. `expand_mul` is sufficient for the
    # patterns produced by the Gateaux engine (no transcendental folds).
    if expected_body == actual_body:
        return True
    diff = sp.expand_mul(expected_body - actual_body)
    if diff == 0:
        return True
    # Rerun the comparison under the ``together → cancel → expand_mul``
    # normal form before falling through to the expensive ``simplify``.
    # This catches near-miss
    # candidates whose denominators have cancellable common factors
    # without paying the full cost of ``simplify``. See
    # ``refolder._canonical_for_match`` for the helper definition.
    from .refolder import _canonical_for_match  # local import to avoid cycle
    if _canonical_for_match(expected_body) == _canonical_for_match(actual_body):
        return True
    # Last-chance simplify fallback. Only fires when both the cheap
    # and canonical paths fail — and only on candidates that already
    # passed the structural shape filter above, so it remains O(1) in
    # the typical case. NOTE: a False return here is common
    # during recursive sifter exploration (the engine probes many
    # candidate factorisations); a user-facing "near-miss" warning at
    # this point would be too noisy. The user-facing diagnostic for
    # unmatched residuals lives in
    # ``refolder.warn_on_residual_density_integrals``, which inspects
    # the FINAL ``derive`` output once.
    if sp.simplify(diff) == 0:
        return True
    return False


def _split_var_dep(expr: sp.Expr, var: sp.Symbol) -> tuple[sp.Expr, sp.Expr]:
    """Split a Mul into (factors depending on `var`, factors free of `var`).

    Both halves are returned as full Mul expressions (sp.S.One when empty).
    Used by Rule 4 to pull out a pure-X coefficient from the outer weight
    before comparing against the inner conditional-expectation pattern.
    """
    if isinstance(expr, sp.Mul):
        dep: list = []
        free: list = []
        for f in expr.args:
            (dep if f.has(var) else free).append(f)
        return sp.Mul(*dep), sp.Mul(*free)
    if expr.has(var):
        return expr, sp.S.One
    return sp.S.One, expr


def _normalise_E_term(E_term: sp.Expr) -> sp.Expr | None:
    """Fold a conditional-expectation candidate into a single Integral.

    The Gateaux engine sometimes emits ``c · ∫ … dv'`` where ``c`` is a
    constant Mul-factor. It is canonicalised by absorbing ``c`` into the
    Integral body so :func:`_matches_conditional_expectation` can match
    structurally.
    """
    if isinstance(E_term, sp.Integral):
        return E_term
    if isinstance(E_term, sp.Mul):
        int_args = [a for a in E_term.args if isinstance(a, sp.Integral)]
        const_args = [a for a in E_term.args if not isinstance(a, sp.Integral)]
        if len(int_args) != 1:
            return None
        inner = int_args[0]
        bound = {lim[0] for lim in inner.limits}
        if sp.Mul(*const_args).free_symbols & bound:
            return None
        return sp.Integral(sp.Mul(*const_args) * inner.function, *inner.limits)
    return None


def _try_residual_zeroing(integrand: sp.Expr, var: sp.Symbol) -> sp.Expr | None:
    """If `integrand` over `var` is an exact zero residual, return sp.S.Zero.

    Pattern (post `expand_mul`): the integrand is a Mul with
        - a residual factor `R(v)` of the form
              ``(h(v) − cond_expectation)``     (single residual)
            or
              ``Σ_k c_k(cond)·(h_k(v) − cond_expectation_k)``
                                                (linear combination of
                                                 X-residuals with X-only
                                                 coefficients), and
        - the remaining factors form an outer weight `W = w(v|cond)·u(cond)`.
    The integral of either residual shape against ``W`` is identically zero
    by the defining property of conditional expectation
    (E[(h − E[h|cond])·c(cond) | cond] = 0).
    """
    if not isinstance(integrand, sp.Mul):
        return None

    factors = list(integrand.args)
    # Find the residual Add factor in `var`.
    for i, fac in enumerate(factors):
        if not isinstance(fac, sp.Add):
            continue
        if not fac.has(var):
            continue
        if not any(t.has(sp.Integral) for t in fac.args):
            continue

        # Outer weight: every other factor multiplied together. Split into
        # var-dependent and var-independent halves so a pure-X coefficient
        # in front of the residual does NOT corrupt the inner-integral
        # structural match.
        outer = sp.Mul(*(factors[:i] + factors[i + 1:]))
        weight_var, weight_free = _split_var_dep(outer, var)
        if not weight_var.has(var):
            # Without a var-dependent weight there's no residual zeroing.
            continue
        # Centering under an arbitrary weight is not orthogonality: if its
        # mass is M and its h-moment is m, the integral is m*(1-M).
        # Accept only structural normalization, including a conditional
        # denominator that cancels its own marginal. Unknown weights survive.
        from .refolder import _collapse_total_density_to_unity, _pull_integral_constants

        mass = _pull_integral_constants(sp.Integral(weight_var, (var, -sp.oo, sp.oo)))
        if _collapse_total_density_to_unity(mass) != 1:
            continue

        # --- Single-residual ECC pattern ---
        plus_terms = [t for t in fac.args if not t.has(sp.Integral)]
        minus_terms = [t for t in fac.args if t.has(sp.Integral)]
        if len(plus_terms) == 1 and len(minus_terms) == 1:
            h_term = plus_terms[0]
            E_term = _normalise_E_term(-minus_terms[0])
            if E_term is None:
                continue
            if _matches_conditional_expectation(E_term, h_term, weight_var, var):
                return sp.S.Zero
            continue

        # --- Linear-combination pattern: Σ_k c_k(cond)·(h_k − E[h_k|cond]) ---
        # Each Add term is itself a product of an X-only coefficient and a
        # mini-residual ``(h_k(v) − E_term_k)``. Decompose every term.
        all_paired = True
        for term in fac.args:
            # Each term factors into Mul(coef_k, residual_k).
            coef, body = _split_var_dep(term, var)
            # `coef` must depend on `var` (it carries h_k(v) and the
            # conditional-expectation correction); `body` is the X-only
            # coefficient.
            if not coef.has(var):
                all_paired = False
                break
            if not isinstance(coef, sp.Add):
                all_paired = False
                break
            inner_plus = [t for t in coef.args if not t.has(sp.Integral)]
            inner_minus = [t for t in coef.args if t.has(sp.Integral)]
            if len(inner_plus) != 1 or len(inner_minus) != 1:
                all_paired = False
                break
            h_k = inner_plus[0]
            E_k = _normalise_E_term(-inner_minus[0])
            if E_k is None:
                all_paired = False
                break
            if not _matches_conditional_expectation(E_k, h_k, weight_var, var):
                all_paired = False
                break
        if all_paired:
            return sp.S.Zero
    return None


def _fold_indicators(expr: sp.Expr) -> sp.Expr:
    """Fold only order-zero, unit-affine deltas on registered discrete coordinates.

    A numeric dose does not turn a continuous exposure into a discrete one.
    Unknown coordinates, derivatives of delta and scaled/nonlinear arguments
    retain their Dirac representation; no unsupported distribution identity is
    inferred by solving for one root or discarding a Jacobian.
    """
    from ..symbols import _REGISTRY

    discrete = {coordinate for meta in _REGISTRY.values() if not meta.continuous
                for coordinate in (meta.symbol, meta.star)}

    def _rewrite(d):
        if len(d.args) > 1 and d.args[1] != 0:
            return d
        a = d.args[0]
        free = a.free_symbols
        if len(free) != 1:
            return d
        var = next(iter(free))
        # Structural equality, not suffix or printed-name matching: a same-name
        # Dummy or differently assumed Symbol cannot borrow a registry modality.
        if var not in discrete:
            return d
        expanded = sp.expand(a)
        coefficient = expanded.coeff(var)
        remainder = expanded - coefficient * var
        if coefficient not in (sp.S.One, -sp.S.One) or remainder.has(var):
            return d
        val = -remainder / coefficient
        if val.is_number and val.is_real is True and val.is_finite is True:
            return sp.KroneckerDelta(var, val)
        return d

    return expr.replace(lambda x: isinstance(x, sp.DiracDelta), _rewrite)


def sift(expr: sp.Expr) -> sp.Expr:
    """Sift with the current registry's structural coordinate/modality identity.

    Registry reset clears caches, but registering a previously unknown symbol
    can also change an indicator decision without reset. Include that context in
    the key rather than reusing a decision made under another modality.
    """
    from ..symbols import _REGISTRY

    modality = tuple((m.symbol, m.star, m.continuous) for m in _REGISTRY.values())
    return _sift_cached(expr, modality)


@expr_cache()
def _sift_cached(expr: sp.Expr, modality: tuple) -> sp.Expr:
    """Recursive implementation; modality is part of the memoization key."""
    if isinstance(expr, sp.Integral):
        # Recurse on the body first (bottom-up) so inner integrals are simplified.
        body = sift(expr.function)
        # A multi-variable Integral is an iterated integral, and the sifting
        # rule ``∫ g(v) δ(a·v − c) dv = g(c/a)/|a|`` applies to WHICHEVER of its
        # variables the delta constrains: by Fubini the order of the remaining
        # integrations is immaterial, and every other limit is carried along
        # unchanged. Note that the rule is not
        # "pick the innermost variable that appears in a delta": the residual
        # zeroing and IBP rules also live in ``_try_sift_one`` and may fire for
        # a variable with no delta at all, so each variable is offered in turn.
        for k, lim in enumerate(expr.limits):
            # Boundary masses, endpoint conventions and truncated residuals
            # need their own identities. Never silently replace these limits
            # by the whole-line limits used by _try_sift_one.
            if len(lim) != 3 or tuple(lim[1:]) != (-sp.oo, sp.oo):
                continue
            var = lim[0]
            if any(var in endpoint.free_symbols
                   for other in expr.limits if other != lim
                   for endpoint in other[1:]):
                continue
            sifted = _try_sift_one(body, var)
            if sifted is None:
                continue
            inner = sifted
            for other in expr.limits[:k] + expr.limits[k + 1:]:
                inner = sp.Integral(inner, other)
            return sift(inner)
        # Re-wrap body with original limits (could not sift any variable).
        if len(expr.limits) > 1:
            inner = sp.Integral(body, expr.limits[0])
            for lim in expr.limits[1:]:
                inner = sp.Integral(inner, lim)
            return inner
        return sp.Integral(body, expr.limits[0])

    if not getattr(expr, "args", None):
        return _fold_indicators(expr)

    new_args = tuple(sift(a) for a in expr.args)
    rebuilt = expr.func(*new_args)
    return _fold_indicators(rebuilt)


# Cache-control hook called by reset_registry() and session(); the type-ignore
# is for the attribute set on a plain function, which the checker cannot model.
sift.cache_clear = _sift_cached.cache_clear  # type: ignore[attr-defined]
