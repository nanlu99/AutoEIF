"""Refolder: pattern-match raw f-fractions and integrals back to named Nuisances.

Each Nuisance carries either:

- A semantic tag like ``("marginal", (RV, ...))`` describing what density it represents, OR
- A DSL expression (E, Prob), lowered internally to obtain the canonical
  pattern, then build a substitution ``{lowered_form_at_stars: NamedFunc(*stars)}``
  and apply it with ``xreplace``.

Patterns are computed bottom-up so that smaller named nuisances (e.g. f_Z) are
folded before fractions that contain them (e.g. π = f(1,Z) / f_Z).
"""
from __future__ import annotations

import re
import warnings
from typing import Iterable

import sympy as sp

from .. import density_binding
from ..dsl import RV, Density, Expectation, Nuisance, Prob
from ..symbols import (
    JOINT_DENSITY,
    MARGINAL_DENSITY,
    all_rvs,
    get_star,
    perturbed_atoms,
    same_head,
)
from . import compiler


class SimplificationWarning(UserWarning):
    """Emitted when refolder/sifter cannot fully canonicalize an EIF.

    The derivative is unaffected; some structural
    patterns (often near-miss canonical forms) were not recognised, so
    the output may contain raw Integral nodes or unfolded fractions
    that a user-supplied ModelIdentity could collapse.
    """


def _canonical_for_match(expr: sp.Expr) -> sp.Expr:
    """Canonicalise ``expr`` into a polynomial-rational normal form so two
    algebraically-equal-but-syntactically-different expressions compare
    equal under ``==``.

    Pipeline (``together → cancel → expand_mul``):

    - ``together`` combines fractions onto a single denominator;
    - ``cancel`` removes common rational factors;
    - ``expand_mul`` distributes products to a flat ``Mul`` form.

    Without it the brittle ``sp.expand(...) == ...`` pattern matcher
    misses fragments that an algebraically-equivalent rewrite would catch
    (e.g. when one branch produced ``g·f / 1`` and another produced
    ``g·f``). It is applied unconditionally.

    ``cancel`` is not guarded against ``sp.Integral`` subnodes, where it
    can re-distribute around bound dummies; callers therefore pass the
    *body* of an Integral.
    """
    try:
        return sp.expand_mul(sp.cancel(sp.together(expr)))
    except (sp.PolynomialError, ValueError, TypeError, ZeroDivisionError):
        # Fall back to the cheaper canonicalisation if the rational
        # algebra path can't handle a pathological subexpression
        # (e.g. transcendental nuisance functions appearing in
        # denominators that ``cancel`` doesn't model). The callers
        # treat the unmatched case as "leave the Integral as-is",
        # so an unmatched pattern changes nothing.
        return sp.expand_mul(expr)


def _refold_marginal_subintegrals(expr: sp.Expr) -> sp.Expr:
    """Replace ``∫_{rvs∖{r}} f(*all_rvs) d(rvs∖{r}) → MARGINAL_DENSITY[r](r)``.

    Matches a single sub-Integral whose integrand is the joint density and
    whose limits cover every registered RV except one. Useful for closing
    Cov / scalar-plug-in expressions where the engine's product-rule output
    leaves Y times an integrated joint as ``Y·∫_X f(Y,X) dX = Y·f_Y(Y)``.
    """
    rvs = all_rvs()
    if len(rvs) < 2:
        return expr
    target_body = JOINT_DENSITY(*rvs)

    def _try(it: sp.Integral) -> sp.Expr:
        if it.function != target_body:
            return it
        bound = {lim[0] for lim in it.limits}
        keep = [r for r in rvs if r not in bound]
        if (len(keep) != 1 or bound != set(rvs) - set(keep)
                or len(it.limits) != len(bound)):
            return it
        # Limits must be ±∞ on every bound var.
        if any((lim[1], lim[2]) != (-sp.oo, sp.oo) for lim in it.limits):
            return it
        keep_rv = keep[0]
        if keep_rv not in MARGINAL_DENSITY:
            return it
        # Record what the alias denotes while the integral that defines it is
        # still in hand; see ``autoeif.density_binding``.
        _record_marginal(keep_rv, rvs, bound)
        return MARGINAL_DENSITY[keep_rv](keep_rv)

    return expr.replace(lambda x: isinstance(x, sp.Integral), _try)


def _record_marginal(keep_rv, rvs, bound) -> None:
    """Record what ``MARGINAL_DENSITY[keep_rv]`` denotes.

    Written at the generic coordinates rather than at this call's arguments:
    ``f_X`` is ``x -> integral f(x, ...) d(rest)``, the same function whether it
    is later evaluated at ``X`` or at ``X_star``. See ``autoeif.density_binding``.
    """
    integrated = tuple(r for r in rvs if r in bound)
    density_binding.record(
        MARGINAL_DENSITY[keep_rv].__name__, coordinates=(keep_rv,),
        integrated_out=integrated, role=density_binding.RV_MARGINAL,
        base=JOINT_DENSITY.__name__, perturbed=True,
        definition=sp.Integral(JOINT_DENSITY(*rvs),
                               *[(r, -sp.oo, sp.oo) for r in integrated]),
    )


def _refold_marginal_at_star_subintegrals(expr: sp.Expr, nuisances: Iterable[Nuisance]) -> sp.Expr:
    """Replace ``∫_{rvs∖{r}} f(args) d(rvs∖{r}) → user-named-marginal(r_star)``.

    Generalises :func:`_refold_marginal_subintegrals` to the
    post-Gateaux pattern where one position of the joint density has been
    substituted by its star symbol. This appears in implicit-form / DML
    cross-terms such as Robinson PLR:
        ``∫ f(Y, A, X_star) dY dA / fX(X_star) = 1``
    after the inner integral collapses to the user-named marginal density
    at the star observation.

    Only fires for marginals that the user has *explicitly* registered as
    a Nuisance with semantic tag ``("marginal", (rv,))``, so the simplifier
    never injects engine-internal names like ``f_X`` over the user's
    chosen ``fX``.
    """
    rvs = all_rvs()
    if len(rvs) < 2:
        return expr
    # Build a {keep_rv -> user-named function} map from the nuisance list.
    user_marginals: dict[sp.Symbol, sp.Function] = {}
    for n in nuisances:
        if isinstance(n.expr, tuple) and n.expr and n.expr[0] == "marginal":
            mrvs = n.expr[1]
            if len(mrvs) != 1:
                continue
            keep_rv = mrvs[0].symbol()
            user_marginals[keep_rv] = sp.Function(_safe_funcname(n.name))
    if not user_marginals:
        return expr

    def _try(it: sp.Integral) -> sp.Expr:
        if any((lim[1], lim[2]) != (-sp.oo, sp.oo) for lim in it.limits):
            return it
        if not (isinstance(it.function, sp.Function) and same_head(it.function.func, JOINT_DENSITY)):
            return it
        args = it.function.args
        if len(args) != len(rvs):
            return it
        bound = {lim[0] for lim in it.limits}
        # Each positional arg must be either its RV symbol (and that RV
        # must be bound) or that RV's star (and NOT bound).
        keep_pairs: list[tuple[sp.Symbol, sp.Symbol]] = []
        for rv, arg in zip(rvs, args):
            if arg == rv:
                if rv not in bound:
                    return it
            elif arg == get_star(rv):
                if rv in bound:
                    return it
                keep_pairs.append((rv, arg))
            else:
                return it
        # Bound vars must cover exactly the un-starred RVs.
        unstarred = {rv for rv in rvs if rv not in {p[0] for p in keep_pairs}}
        if bound != unstarred or len(it.limits) != len(bound):
            return it
        if len(keep_pairs) != 1:
            return it
        keep_rv, keep_star = keep_pairs[0]
        if keep_rv not in user_marginals:
            return it
        return user_marginals[keep_rv](keep_star)

    return expr.replace(lambda x: isinstance(x, sp.Integral), _try)


def _refold_joint_at_star_engine_marginal(expr: sp.Expr) -> sp.Expr:
    """Engine-internal fallback: collapse a joint density integrated over all
    coordinates but one.

    Replace ``∫_{rvs∖{r}} f(*[r_star if rv==r else rv for rv in rvs]) d(rvs∖{r})``
    with ``MARGINAL_DENSITY[r](r_star)`` whenever the user has NOT supplied
    a named marginal nuisance for ``r`` (in which case
    :func:`_refold_marginal_at_star_subintegrals` has already fired).

    This collapse is done inside the engine so that the output has the
    textbook shape directly.

    Skipped when ``len(rvs) < 2`` (single-RV models have no such integral) and
    when limits are not ``(-∞, +∞)``.
    """
    rvs = all_rvs()
    if len(rvs) < 2:
        return expr

    def _try(it: sp.Integral) -> sp.Expr:
        if any((lim[1], lim[2]) != (-sp.oo, sp.oo) for lim in it.limits):
            return it
        if not (isinstance(it.function, sp.Function) and same_head(it.function.func, JOINT_DENSITY)):
            return it
        args = it.function.args
        if len(args) != len(rvs):
            return it
        bound = {lim[0] for lim in it.limits}
        keep_pairs: list[tuple[sp.Symbol, sp.Symbol]] = []
        for rv, arg in zip(rvs, args):
            if arg == rv:
                if rv not in bound:
                    return it
            elif arg == get_star(rv):
                if rv in bound:
                    return it
                keep_pairs.append((rv, arg))
            else:
                return it
        unstarred = {rv for rv in rvs if rv not in {p[0] for p in keep_pairs}}
        if bound != unstarred or len(it.limits) != len(bound):
            return it
        if len(keep_pairs) != 1:
            return it
        keep_rv, keep_star = keep_pairs[0]
        if keep_rv not in MARGINAL_DENSITY:
            return it
        _record_marginal(keep_rv, rvs, bound)
        return MARGINAL_DENSITY[keep_rv](keep_star)

    return expr.replace(lambda x: isinstance(x, sp.Integral), _try)


def _refold_scalar_nuisances(expr: sp.Expr) -> sp.Expr:
    """For every registered ScalarNuisance, replace ``∫g·f over all RVs → EG()``.

    Recovers the named scalar from its lowered integral form. The
    ScalarNuisance's stored ``rule()`` returns ``g_at_stars - EG()``, so
    ``g_at_stars`` (= g with RV→star) is recovered and from it the
    integrand pattern ``g·f(*all_rvs)``. The comparison against this pattern
    is structural; any match is rewritten to ``EG()``.
    """
    rvs = all_rvs()
    if not rvs:
        return expr
    f_call = JOINT_DENSITY(*rvs)
    star_to_rv = {get_star(r): r for r in rvs}
    target_limits_set = frozenset((v, -sp.oo, sp.oo) for v in rvs)

    out = expr
    for func, rule in perturbed_atoms().items():
        if same_head(func, JOINT_DENSITY):
            continue
        if func in MARGINAL_DENSITY.values():
            continue
        # Probe: 0-arg rule → ScalarNuisance, single-arg rule → CondExp.
        try:
            piece = rule()
        except TypeError:
            continue
        # Recover g(O) by inverting the star substitution.
        g_at_stars = piece + func()
        g_in_rvs = g_at_stars.xreplace(star_to_rv)
        # Compare in `together → cancel → expand_mul` normal form (see
        # ``_canonical_for_match``) so a target ``g·f`` matches candidate
        # bodies that arrived in algebraically-equivalent but
        # syntactically-different shapes (e.g. ``g·f/1``, ``g·f + 0``,
        # fractions with cancellable cofactors).
        integrand = _canonical_for_match(g_in_rvs * f_call)

        def _matches(it: sp.Integral, integrand=integrand) -> bool:
            if len(it.limits) != len(rvs):
                return False
            if frozenset(tuple(lim) for lim in it.limits) != target_limits_set:
                return False
            return _canonical_for_match(it.function) == integrand

        out = out.replace(
            lambda x, matches=_matches: isinstance(x, sp.Integral) and matches(x),
            lambda _, func=func: func(),
        )
    return out


def _collapse_total_density_to_unity(expr: sp.Expr) -> sp.Expr:
    """Replace ``∫ f(*all_rvs) d(*all_rvs) → 1`` everywhere.

    The joint density integrates to 1 over its full support — this is a
    semantic identity of probability densities the engine doesn't apply
    automatically. Without it, the Gateaux output of every ScalarNuisance
    perturbation carries spurious ``E[g] · ∫f`` terms instead of ``E[g]``.
    """
    rvs = all_rvs()
    if not rvs:
        return expr
    target_body = JOINT_DENSITY(*rvs)
    target_limits = frozenset((v, -sp.oo, sp.oo) for v in rvs)

    def _matches(it: sp.Integral) -> bool:
        if len(it.limits) != len(rvs):
            return False
        if it.function != target_body:
            return False
        if frozenset(tuple(lim) for lim in it.limits) != target_limits:
            return False
        return True

    return expr.replace(lambda x: isinstance(x, sp.Integral) and _matches(x),
                        lambda _: sp.S.One)


def _pull_integral_constants(expr: sp.Expr) -> sp.Expr:
    """Recursively pull factors that are constant w.r.t. the integration
    variable out of every Integral node. ``Integral(c·g(V), V) -> c·Integral(g(V), V)``.

    Without this pass, the AIPW cross-term post-sift looks like

        Integral(-Y·f(Y, 1, Z*)·δ(1,A*) / B(Z*)², (Y, -∞, ∞))

    which conceals the bare numerator pattern ``Integral(Y·f(Y,1,Z*), Y)``
    that the conditional-mean refolder needs to substitute. Pulling out
    ``-δ(1,A*)/B(Z*)²`` exposes the pattern, after which the refolder
    closes the cross-term to ``-δ(1,A*)·μ_1(Z*)/π_1(Z*)``.
    """
    def _do(it: sp.Integral) -> sp.Expr:
        if len(it.limits) != 1:
            # For multi-limit Integrals, pull constants w.r.t. ALL bound vars.
            bound_vars = {lim[0] for lim in it.limits}
            body = it.function
            if not isinstance(body, sp.Mul):
                return it
            inside: list = []
            outside: list = []
            for f in body.args:
                (inside if (f.free_symbols & bound_vars) else outside).append(f)
            if not outside:
                return it
            new_body = sp.Mul(*inside) if inside else sp.S.One
            new_int = sp.Integral(new_body, *it.limits)
            return sp.Mul(*outside) * new_int
        var = it.limits[0][0]
        body = it.function
        if not isinstance(body, sp.Mul):
            return it
        inside, outside = [], []
        for f in body.args:
            (inside if var in f.free_symbols else outside).append(f)
        if not outside:
            return it
        new_body = sp.Mul(*inside) if inside else sp.S.One
        new_int = sp.Integral(new_body, it.limits[0])
        return sp.Mul(*outside) * new_int

    # Iterate to a fixed point so nested Integrals get pulled too.
    prev = None
    cur = expr
    while prev != cur:
        prev = cur
        cur = cur.replace(lambda x: isinstance(x, sp.Integral), _do)
    return cur


def _bare_numerator_denominator(lowered: sp.Expr) -> tuple[sp.Expr | None, sp.Expr | None]:
    """For lowered conditional E[g|cond] = ∫_V g(V)·f(V,cond) / ∫f(V',cond) dV,
    return the (∫_V g(V)·f(V,cond) dV, ∫_V' f(V',cond) dV') pair when the
    integrand factors cleanly into ``g(V)·f(V,cond) / D(cond)`` with D
    a denominator that's constant in V.

    Returns ``(None, None)`` when the lowered form is not of this shape
    (e.g. an unconditional expectation).
    """
    if not isinstance(lowered, sp.Integral):
        return None, None
    bound_vars = {lim[0] for lim in lowered.limits}
    body = lowered.function
    num, den = sp.fraction(sp.together(body))
    if not den.has(sp.Integral):
        return None, None
    # Each bound integration var may appear in `den` as a BOUND dummy of
    # the denominator's own Integral. Only bail if any bound var is FREE
    # in `den` (which would mean it's *not* fully integrated out below).
    if bound_vars & den.free_symbols:
        return None, None
    bare_num = sp.Integral(num, *lowered.limits)
    return bare_num, den


def _safe_funcname(name: str) -> str:
    """Strip LaTeX-ish characters so we can build sp.Function(name)."""
    n = re.sub(r"[\\{}_^]", "", name)
    n = re.sub(r"\(.*\)$", "", n)
    return n or "nuisance"


def restore_declared_nuisance_heads(
    expr: sp.Expr,
    nuisances: Iterable[Nuisance],
    admitted_names: Iterable[str],
    *,
    protected_names: Iterable[str] = (),
) -> sp.Expr:
    """Restore only an actual cosmetic undefined head to its local identity.

    This typed-creation boundary uses exact function-head equality, including
    assumptions and cache-eviction compatibility. Names identify declarations;
    a printed name never identifies an expression's function head. Other
    functions retain their semantics, and ambiguous local origins refuse.
    """
    from sympy.core.function import AppliedUndef

    admitted, protected = set(admitted_names), set(protected_names)
    local = tuple(n for n in nuisances if isinstance(n, Nuisance)
                  and not getattr(n, "params", ()))
    possible = {_safe_funcname(n.name) for n in local
                if n.name in admitted and _safe_funcname(n.name) != n.name}
    if not possible:
        return expr
    calls = tuple(expr.atoms(AppliedUndef))
    active = tuple(emitted for emitted in sorted(possible)
                   if any(same_head(call.func, sp.Function(emitted)) for call in calls))
    if not active:
        return expr
    replacements = {}
    for emitted in active:
        emitted_head = sp.Function(emitted)
        origins = tuple(n for n in local if _safe_funcname(n.name) == emitted)
        identities = {n.name for n in origins}
        if len(identities) != 1:
            raise ValueError(f"ambiguous refolded nuisance head {emitted!r}: "
                             f"registered origins {sorted(identities)!r}")
        origin = origins[0]
        if any(n.expr != origin.expr or n.params != origin.params for n in origins[1:]):
            raise ValueError(f"refolded nuisance head {emitted!r} has conflicting local definitions")
        if emitted in protected or (emitted in admitted and emitted != origin.name):
            raise ValueError(f"refolded nuisance head {emitted!r} collides with another declared identity")
        if origin.name not in admitted:
            continue
        _, arguments = _lowered_for_nuisance(origin)
        for call in calls:
            if not same_head(call.func, emitted_head):
                continue
            if len(call.args) != len(arguments):
                raise ValueError(f"refolded nuisance head {emitted!r} has arity {len(call.args)}, "
                                 f"expected {len(arguments)} from its declared definition")
            replacements[call] = origin(*call.args)
    return expr.xreplace(replacements) if replacements else expr


def _lowered_for_nuisance(n: Nuisance) -> tuple[sp.Expr, tuple[sp.Symbol, ...]]:
    """Return (lowered_pattern, conditioning_args).

    The pattern is the canonical lowered form using the registered RV symbols
    (NOT yet substituted with stars).
    """
    if isinstance(n.expr, tuple) and n.expr and n.expr[0] == "marginal":
        rvs = n.expr[1]
        keep = tuple(v.symbol() for v in rvs)
        return compiler._marginal(keep, subs={}), keep
    if isinstance(n.expr, Prob):
        ev = n.expr.event
        # Conditions are semantic, including fixed-coordinate events. This
        # helper also supplies executable definitions to partial raw encoding;
        # dropping Eq(A, 1) would replace P(Y=1 | A=1) by P(Y=1).
        condition_subs, free, relations = compiler._split_conditions(tuple(n.expr.given))
        if relations or any(not isinstance(s, sp.Symbol) for s in free):
            raise NotImplementedError(
                "probability refold definitions require coordinate or equality conditioning"
            )
        given = tuple(free)
        if isinstance(ev, sp.Eq) and isinstance(ev.lhs, sp.Symbol):
            if ev.lhs in condition_subs or ev.lhs in given:
                raise NotImplementedError(
                    "probability event coordinate also occurs in conditioning"
                )
            num_subs = {**condition_subs, ev.lhs: ev.rhs}
            num = compiler._marginal(given, subs=num_subs)
            den = compiler._marginal(given, subs=condition_subs)
            return num / den, given
    if isinstance(n.expr, Expectation):
        # Lower the inner expectation directly. The lowered form contains the
        # registered RV symbols of the conditioning set; the named function is
        # f_name(those RVs at their stars).
        lowered = compiler.lower(n.expr)
        cond_syms = tuple(c for c in n.expr.given if isinstance(c, sp.Symbol))
        return lowered, cond_syms
    if isinstance(n.expr, Density):
        rv_sym = n.expr.rv.symbol()
        return MARGINAL_DENSITY[rv_sym](rv_sym), (rv_sym,)
    raise NotImplementedError(f"refold pattern for {n} not supported")


def _flatten_integrals(expr: sp.Expr) -> sp.Expr:
    """``Integral(Integral(f, L1), L2) -> Integral(f, L1, L2)``, recursively.

    The compiler nests one integral per coordinate; the sifter and SymPy's
    own construction produce flat multi-limit nodes. The two spell the same
    ordered object, so both are brought to one flat form before structural
    comparison. Flattening keeps the inner-to-outer limit order; it does not
    justify commuting dependent domains.
    """
    def _flat(node):
        if not isinstance(node, sp.Integral):
            return node
        inner = node.function
        if isinstance(inner, sp.Integral):
            return sp.Integral(inner.function, *inner.limits, *node.limits)
        return node

    out = expr
    for _ in range(64):
        new = out.replace(lambda n: isinstance(n, sp.Integral), _flat)
        if new == out:
            break
        out = new
    return out


_ALPHA_BINDERS: dict[int, sp.Dummy] = {}


def _alpha_binder(index: int) -> sp.Dummy:
    """A shared private binder, distinct from every ordinary user Symbol."""
    if index not in _ALPHA_BINDERS:
        _ALPHA_BINDERS[index] = sp.Dummy(f"_b{index}", real=True)
    return _ALPHA_BINDERS[index]


def _limits_can_commute(limits) -> bool:
    """Only independent endpoints admit the Fubini normalization.

    Even a reference to an inner coordinate matters: in an outer endpoint it
    is free, so sorting must not move that occurrence into the binder's scope.
    Analytic integrability conditions remain external to symbolic matching.
    """
    bound = {lim[0] for lim in limits}
    return not any(part.free_symbols & bound for lim in limits for part in lim[1:])


def _alpha_canonical(expr: sp.Expr) -> sp.Expr:
    """Alpha-canonical form of ``expr``: every bound variable gets a positional name.

    One top-down pass over the flattened expression. At each ``Integral`` the
    bound variables are renamed to shared positional symbols ``_b0, _b1, ...``
    -- numbered by the argument slot they occupy in the integrand's density
    call, so the numbering does not depend on how SymPy sorts a ``Mul`` whose
    factors are spelled with a ``Dummy`` on one side and a ``Symbol`` on the
    other -- and the counter is GLOBAL, so an inner integral never shares a
    name with an enclosing one. An inner binder that shadows an outer symbol
    is renamed again, fresh, when the pass reaches it, which is exactly
    alpha-conversion of a nested scope. Endpoints see only the binders outside
    their own limit. Independent limits are sorted by name; dependent limits
    retain their supplied order.

    Two integrals that differ only in the spelling of their bound variables or
    in the nesting and order of independent limits -- the compiler's
    capture-avoiding rename produces exactly such pairs -- become
    syntactically identical, and identical means comparable: the positional
    sentinels are shared private ``Dummy`` objects. Ordinary user symbols
    named ``_b0`` remain free and cannot collide with those binders.
    """
    from ..symbols import perturbed_atoms

    def _is_density(node) -> bool:
        if not isinstance(node, sp.Function):
            return False
        head = type(node)
        if head in perturbed_atoms():
            return True
        name = getattr(head, "__name__", "")
        return name == "f" or name.startswith("f_")

    counter = [0]

    def _walk(node):
        if not isinstance(node, sp.Basic) or not node.args:
            return node
        if isinstance(node, sp.Integral):
            bound = [lim[0] for lim in node.limits]
            order = []
            for sub in sp.preorder_traversal(node.function):
                if _is_density(sub):
                    for arg in sub.args:
                        if isinstance(arg, sp.Symbol) and arg in bound and arg not in order:
                            order.append(arg)
            for sub in sp.preorder_traversal(node.function):
                if isinstance(sub, sp.Symbol) and sub in bound and sub not in order:
                    order.append(sub)
            for v in bound:
                if v not in order:
                    order.append(v)
            subs = {}
            for v in order:
                subs[v] = _alpha_binder(counter[0])
                counter[0] += 1
            # The integrand is expanded so that ``(a - a l) m`` and
            # ``a (1 - l) m`` -- the same integrand written by the compiler and
            # by the differentiator -- compare equal.
            function = _walk(sp.expand(node.function.xreplace(subs)))
            limits = []
            for index, lim in enumerate(node.limits):
                # SymPy lists limits from inner to outer. A coordinate in an
                # endpoint is bound only by a later (outer) limit, never by
                # this limit or an earlier one. A full-map xreplace captures
                # free occurrences and can make different domains match.
                outer = {v: subs[v] for v in bound[index + 1:]}
                limits.append((subs[lim[0]], *(_walk(part.xreplace(outer))
                                               for part in lim[1:])))
            if _limits_can_commute(node.limits):
                limits.sort(key=lambda lim: str(lim[0]))
            return sp.Integral(function, *limits)
        new_args = tuple(_walk(a) for a in node.args)
        if new_args == node.args:
            return node
        return node.func(*new_args)

    return _walk(_flatten_integrals(expr))


def _numerator_denominator(body: sp.Expr):
    """Split a lowered conditional expectation into ``(N, D)`` with ``D`` possibly None.

    After :func:`_pull_integral_constants` a conditional ``E[g | c]`` reads
    ``Integral(g f, V) * Integral(f, V')**-1``; an unconditional one is a bare
    ``Integral``. Returns the numerator integral and the denominator integral.
    """
    body = _pull_integral_constants(body)
    if isinstance(body, sp.Integral):
        return body, None
    if isinstance(body, sp.Mul):
        nums = [a for a in body.args if isinstance(a, sp.Integral)]
        dens = [a.base for a in body.args if isinstance(a, sp.Pow) and a.exp == -1
                and isinstance(a.base, sp.Integral)]
        rest = [a for a in body.args if not (isinstance(a, sp.Integral) or (
            isinstance(a, sp.Pow) and a.exp == -1 and isinstance(a.base, sp.Integral)))]
        if len(nums) == 1 and len(dens) <= 1 and not rest:
            return nums[0], (dens[0] if dens else None)
    return None, None


def name_parameterised_nuisances(expr: sp.Expr, nuisances: Iterable[Nuisance]) -> sp.Expr:
    """Fold each call site of a parameterised nuisance back into its named atom.

    A nuisance declared with ``params`` is a FAMILY of functionals, and the
    compiler unfolds a call site ``S(arg)`` into the lowered body with
    ``param -> arg`` and its integration variables renamed so that ``arg`` is
    not captured. Downstream, nothing can recognise that integral as ``S``
    again by verbatim comparison: the bound variables are dummies, the argument
    is baked in, and -- after differentiation -- a conditional expectation's
    numerator and denominator integrals travel separately. So the recognition
    is structural, and it is on the NUMERATOR: the nuisance's lowered body is
    normalised to ``N / D`` (denominator pulled out), ``N`` is
    alpha-canonicalised with the parameters and the conditioning coordinates
    as wildcards, every ``Integral`` in ``expr`` is canonicalised and matched
    against it, and a match rewrites ``N`` to ``S(args) * D(args)``. That is
    the identity ``E[g | c] f_c = int g f``, the same one the refolder uses for
    ordinary nuisances, and it makes ``N / D`` become ``S(args)`` and
    ``N / D^2`` become ``S(args) / D`` by SymPy's own cancellation.

    A nuisance whose body mentions other parameterised nuisances (a stage
    regression calling the next stage's) is matched with those already named
    inside its pattern, innermost first, so the pattern and the instance are
    spelled the same way.

    This is what lets a risk set read as ``S0(T)`` inside an average and as
    ``S0(T*)`` at the observation, and a stage regression as ``m_2(a, l_1,
    a_1, l_2)``, rather than as large integrals whose only difference is which
    symbol is free.
    """
    from ..symbols import all_nuisance_atoms

    registry = all_nuisance_atoms()
    todo = [n for n in nuisances
            if getattr(n, "params", ()) and isinstance(n.expr, Expectation)]
    if not todo:
        return expr

    def _head_of(n):
        return next((cls for cls, nz in registry.items() if nz is n), None)

    # Innermost first: a nuisance whose body mentions none of the others.
    def _mentions(n, others):
        target = n.expr.target
        if not isinstance(target, sp.Basic):
            return set()
        heads = {_head_of(o): o for o in others if _head_of(o) is not None}
        return {heads[type(node)] for node in sp.preorder_traversal(target)
                if isinstance(node, sp.Function) and type(node) in heads}

    ordered = []
    remaining = list(todo)
    for _ in range(len(todo) + 1):
        progress = False
        for n in list(remaining):
            if not (_mentions(n, remaining) - {n}):
                ordered.append(n)
                remaining.remove(n)
                progress = True
        if not remaining or not progress:
            break
    ordered += remaining

    decls: list = []
    for n in ordered:
        head = _head_of(n)
        if head is None:
            continue
        try:
            body = compiler.lower(n.expr)
        except Exception:
            continue
        # spell the inner nuisances the way the instance will be spelled
        body = _apply_decls(body, decls)
        N, D = _numerator_denominator(body)
        if N is None:
            continue
        given = tuple(getattr(n.expr, "given", ()))
        conds = [c for c in given if isinstance(c, sp.Symbol)]
        conds += [c.symbol() for c in given if isinstance(c, RV)]
        params = tuple(n.params)
        slots = params + tuple(c for c in conds if c not in params)
        wilds = {sym: sp.Wild(f"_w_{sym.name}") for sym in slots}
        pattern = _alpha_canonical(N).xreplace(wilds)
        d_template = None
        if D is not None:
            # the denominator, at the coordinate's own symbol, with the same
            # wildcards, so it can be re-instantiated from a match
            d_template = D.xreplace(wilds)
        decls.append((slots, wilds, pattern, head, d_template))

    return _apply_decls(expr, decls)


def _apply_decls(expr: sp.Expr, decls) -> sp.Expr:
    if not decls or not isinstance(expr, sp.Basic):
        return expr
    expr = _pull_integral_constants(expr)

    def _apply(node):
        if not isinstance(node, sp.Integral):
            return node
        # After differentiation every term of a numerator may carry its own
        # copy of the denominator inside the integrand. Factor the common part
        # out and pull the constants, so the CORE integral is what is matched
        # and the constants ride along with the replacement.
        pulled = _pull_integral_constants(
            sp.Integral(sp.factor_terms(node.function), *node.limits))
        if isinstance(pulled, sp.Integral):
            core, consts = pulled, sp.S.One
        elif isinstance(pulled, sp.Mul):
            cores = [a for a in pulled.args if isinstance(a, sp.Integral)]
            if len(cores) != 1:
                return node
            core = cores[0]
            consts = sp.Mul(*[a for a in pulled.args if a is not core])
        else:
            return node
        canon = _alpha_canonical(core)
        for slots, wilds, pattern, head, d_template in decls:
            m = canon.match(pattern)
            if m is None:
                continue
            args = [m.get(wilds[slot]) for slot in slots]
            if any(a is None for a in args):
                continue
            # A parameter value must be free at the call site. Wildcard
            # matching can otherwise extract an integrated coordinate and
            # emit the bound sentinel outside its scope as a nuisance argument.
            if any(a.free_symbols & set(_ALPHA_BINDERS.values()) for a in args):
                continue
            named = head(*args)
            if d_template is None:
                return consts * named
            bindings = {wilds[slot]: a for slot, a in zip(slots, args)}
            return consts * named * d_template.xreplace(bindings)
        return node

    return expr.replace(lambda n: isinstance(n, sp.Integral), _apply)


def refold(expr: sp.Expr, nuisances: Iterable[Nuisance]) -> sp.Expr:
    """Replace recognised raw forms with named ``Function(*stars)`` calls.

    Order matters: nuisances are applied in the order given (so the caller can place
    smaller atoms first, e.g. f_Z before π).
    """
    # Pull constants out of every Integral so a body that's just
    # ``f(*all_rvs)`` is exposed for downstream pattern-matchers.
    nuisances = list(nuisances)
    out = _pull_integral_constants(expr)
    out = name_parameterised_nuisances(out, nuisances)
    for n in nuisances:
        lowered, given_syms = _lowered_for_nuisance(n)
        fname = _safe_funcname(n.name)
        star_args = tuple(get_star(s) for s in given_syms)
        named = sp.Function(fname)(*star_args)
        # Star-substituted form of the lowered pattern.
        star_subs = {s: get_star(s) for s in given_syms}
        pattern_at_stars = lowered.xreplace(star_subs)

        if isinstance(n.expr, Prob):
            # π(Z) = f(1, Z) / f_Z(Z), which sympy fractions into (num, den).
            # Substituting num -> named * den lets sympy auto-cancel both
            # π = num/den and 1/π = den/num via algebraic Mul flattening.
            num, den = sp.fraction(sp.together(pattern_at_stars))
            out = out.xreplace({num: named * den})
            # Same trick for the un-starred form (catches occurrences nested under
            # an Integral whose dummy is the conditioning RV).
            num_u, den_u = sp.fraction(sp.together(lowered))
            named_u = sp.Function(fname)(*given_syms)
            out = out.xreplace({num_u: named_u * den_u})
        elif isinstance(n.expr, Expectation):
            # E[g(V) | cond] lowers to ∫_V g(V)·f(V,cond) / ∫f(V',cond)dV' dV.
            # First, refold the FULL nested form (numerator/denominator both
            # present) → named_function(*stars).
            out = out.xreplace({pattern_at_stars: named})
            out = out.xreplace({lowered: sp.Function(fname)(*given_syms)})

            # Second, refold the BARE numerator pattern ∫_V g(V)·f(V,cond) dV
            # → named(*stars) · ∫_V f(V,cond) dV. This is the algebraic
            # identity E[g|cond]·f(cond) = ∫g·f(V,cond)dV. Without it, Gateaux
            # cross-terms that produced the numerator integral but not the
            # denominator integral (e.g. AIPW's `−1{A=a}·μ_a/π_a` term)
            # cannot be closed to canonical form.
            bare_num, bare_den = _bare_numerator_denominator(lowered)
            if bare_num is not None and bare_den is not None:
                bare_num_stars = bare_num.xreplace(star_subs)
                bare_den_stars = bare_den.xreplace(star_subs)
                named_u = sp.Function(fname)(*given_syms)
                out = out.xreplace({bare_num_stars: named * bare_den_stars})
                out = out.xreplace({bare_num: named_u * bare_den})
        elif isinstance(n.expr, Density):
            # Map BOTH the marginal-density block and the joint-density block
            # (when degenerate — i.e. the registered RV list is exactly the
            # marginal's RV) to the same named function. This is required when
            # a single RV is registered (E[f(Y)]): the lowering creates
            # one MARGINAL_DENSITY[Y](Y) factor (from Density(Y)) and one
            # JOINT_DENSITY(Y) factor (from the implicit ∫·dP integration
            # weight). They denote the same density and must collapse.
            rv_sym = n.expr.rv.symbol()
            rv_star = get_star(rv_sym)
            named_u = sp.Function(fname)(rv_sym)
            named_at_star = sp.Function(fname)(rv_star)
            out = out.xreplace({MARGINAL_DENSITY[rv_sym](rv_sym): named_u,
                                MARGINAL_DENSITY[rv_sym](rv_star): named_at_star})
            if all_rvs() == (rv_sym,):
                out = out.xreplace({JOINT_DENSITY(rv_sym): named_u,
                                    JOINT_DENSITY(rv_star): named_at_star})
            # ``∫ fY(Y) dY = 1`` (probability-density normalisation) for the
            # named marginal. Without this, expressions like
            # E[log f(Y)] leave a trailing ``-∫fY dY + 1`` instead of 0.
            unity_pat = sp.Integral(named_u, (rv_sym, -sp.oo, sp.oo))
            out = out.xreplace({unity_pat: sp.S.One})
        else:
            out = out.xreplace({pattern_at_stars: named})
            out = out.xreplace({lowered: sp.Function(fname)(*given_syms)})

    # Post-user-nuisance simplifications driven entirely by the registered
    # perturbed atoms (collapse-to-1, sub-marginal density, ScalarNuisance
    # patterns). These run AFTER the user loop so a user-named ``fZ``
    # nuisance still wins over the generic ``MARGINAL_DENSITY[Z]`` when both
    # would match the same Integral.
    out = _collapse_total_density_to_unity(out)
    out = _refold_marginal_subintegrals(out)
    out = _refold_marginal_at_star_subintegrals(out, nuisances)
    out = _refold_joint_at_star_engine_marginal(out)
    out = _refold_scalar_nuisances(out)
    out = _pull_integral_constants(out)
    return out


def name_expectation_atoms(expr: sp.Expr, nuisances: Iterable[Nuisance]) -> sp.Expr:
    """Write structured ``Expectation`` atoms in the user's declared names.

    A nuisance declared as ``Nuisance("mu", E(g | C_1, ..., C_k, R = r))``
    denotes the function ``(c_1, ..., c_k) -> E[g | C = c, R = r]``. After the
    recogniser has lifted integrals into ``Expectation`` atoms, an atom
    ``Expectation(g', C_1 = c_1, ..., R = r)`` whose body ``g'`` is ``g`` at
    those levels IS that function evaluated at ``(c_1, ..., c_k)``, and is
    rewritten to ``mu(c_1, ..., c_k)``; with a sigma-condition ``C_i`` left
    symbolic the argument is the coordinate itself. The check is structural
    equality of the body after the same level substitution, never a name.
    """
    from ..symbols import Expectation as _Atom
    from ..symbols import all_rvs as _all_rvs

    decls = []
    for n in nuisances:
        if not isinstance(n.expr, Expectation):
            continue
        if getattr(n, "params", ()):
            continue
        given = tuple(n.expr.given)
        sigma = [c for c in given if isinstance(c, sp.Symbol)]
        sigma += [c.symbol() for c in given if isinstance(c, RV)]
        events = {c.lhs: c.rhs for c in given if isinstance(c, sp.Eq) and isinstance(c.lhs, sp.Symbol)}
        if any(not (isinstance(c, (sp.Symbol, RV, sp.Eq))) for c in given):
            continue
        try:
            body = compiler.lower(n.expr.target)
        except Exception:
            continue
        if body.atoms(sp.Integral):
            continue  # a body that is itself a functional needs the integral matcher
        decls.append((n, tuple(sigma), events, sp.expand(body)))
    if not decls:
        return expr
    rvs = set(_all_rvs())

    def _apply(node):
        if not isinstance(node, _Atom):
            return node
        conds = node.args[1:]
        levels = {}
        syms = set()
        for c in conds:
            if isinstance(c, sp.Symbol):
                syms.add(c)
            elif isinstance(c, sp.Eq) and isinstance(c.lhs, sp.Symbol):
                levels[c.lhs] = c.rhs
            else:
                return node
        for n, sigma, events, body in decls:
            if set(sigma) | set(events) != syms | set(levels):
                continue
            if any(levels.get(k) != v for k, v in events.items()):
                continue
            subs = {k: v for k, v in levels.items() if k in sigma}
            if sp.expand(node.args[0]) != sp.expand(body.xreplace(subs)):
                continue
            args = tuple(levels.get(c, c) for c in sigma)
            return sp.Function(_safe_funcname(n.name))(*args)
        return node

    out = expr.replace(lambda x: isinstance(x, _Atom), _apply)
    del rvs
    return out


def count_residual_density_integrals(result: sp.Expr) -> int:
    """Return the number of unmatched, full-joint density-bearing Integrals.

    A "near-miss" is any ``sp.Integral`` whose integrand still references
    the canonical ``JOINT_DENSITY`` atom AND whose limits cover the FULL
    joint support (every registered RV with ``(-oo, oo)`` limits). Partial
    conditioning marginals (sub-integrals over a strict subset of the
    RVs) are intentionally NOT counted — they are the standard
    representation of conditional densities and appear in many
    fully-canonicalised EIFs.
    """
    if not isinstance(result, sp.Basic):
        return 0
    if not result.has(JOINT_DENSITY):
        return 0
    rvs = set(all_rvs())
    if not rvs:
        return 0
    full_limits = frozenset((v, -sp.oo, sp.oo) for v in rvs)
    residual_count = 0
    for it in result.atoms(sp.Integral):
        if not it.has(JOINT_DENSITY):
            continue
        bound = {lim[0] for lim in it.limits}
        if bound != rvs:
            continue
        if frozenset(tuple(lim) for lim in it.limits) != full_limits:
            continue
        residual_count += 1
    return residual_count


def warn_on_residual_density_integrals(result: sp.Expr) -> None:
    """Emit :class:`SimplificationWarning` if density-bearing Integrals survive.

    Should be called AFTER any user-supplied identities have been applied,
    so the warning reflects the final post-canonicalisation state of the
    EIF. See :func:`count_residual_density_integrals` for the heuristic.
    """
    n_residual = count_residual_density_integrals(result)
    if n_residual == 0:
        return
    warnings.warn(
        SimplificationWarning(
            f"refolder: {n_residual} unmatched density-bearing integral(s) "
            "survived; consider passing identities= to derive() to compact them"
        ),
        stacklevel=3,
    )
