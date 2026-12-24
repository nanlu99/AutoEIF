"""Optimised point-mass symbolic differentiator: explicit AST walker.

Computes ``∂_t Ψ(P_t) |_{t=0}`` where every JOINT_DENSITY call is implicitly
perturbed by f -> f_t = (1-t) f + t · Π_i δ(arg_i - arg_i_star).

Implementation notes
--------------------
- Never invokes ``sp.diff(_, PERTURB_T)`` on Integral / opaque trees.
- Walks the AST in one pass, applying explicit Add (linearity), Mul
  (product rule), Pow (chain rule), Integral (commute past constant ±∞
  limits), and JOINT_DENSITY (returns δ_prod − f) rules.
- Memoised on hash(expr) via ``_cache.expr_cache``.
- Quotient rule emerges naturally because lowered conditionals encode
  ``1/f`` as ``Pow(f, -1)``.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass

import sympy as sp

from .._cache import expr_cache
from ..symbols import perturbed_atoms

__all__ = [
    "gateaux_diff", "UnsupportedNode", "obligation_scope",
    "DerivationCondition", "OPEN_CONDITION", "JUSTIFICATION_GAP",
    "remember_obligations", "recall_obligations",
    "pending_obligations",
]


class UnsupportedNode(NotImplementedError):
    """A node the differentiator cannot handle whose children depend on P.

    Raised instead of returning zero. A zero derivative for a term that really
    does move with the distribution is not a conservative answer -- it is a
    wrong one that looks like a correct one, and it propagates into an EIF with
    a missing term and no indication that anything was dropped.
    """


@dataclass(frozen=True)
class DerivationCondition:
    """A condition a check produced, with enough structure to grade on.

    A condition carries its origin and kind as data; the text is for humans
    only and is never parsed, so a label in the text cannot become a
    mathematical conclusion.

    ``kind`` is the semantic class:

    ``open_condition``    a hypothesis this derivation needs and did not
                          discharge. It SCOPES the result; it does not establish
                          that anything is wrong.
    ``justification_gap`` this engine's stated argument does not cover the
                          functional. The formula may still be correct.
    """

    origin: str                 # the check that produced it, e.g. "max_min_rule"
    kind: str                   # "open_condition" | "justification_gap"
    statement: str              # human-readable; never parsed
    target: str = ""            # display text only, not an applicability key
    discharged: bool = False
    # Actual immutable symbolic subject. Consumers must derive its display from
    # this expression when present; changing the display text changes no claim.
    target_expression: sp.Basic | None = None

    @property
    def target_srepr(self) -> str:
        """Canonical structural identity, serialized for comparison, never eval'd."""
        return sp.srepr(self.target_expression) if self.target_expression is not None else ""

    @property
    def target_display(self) -> str:
        return str(self.target_expression) if self.target_expression is not None else self.target

    def tagged(self) -> str:
        """String rendering for display."""
        label = "model" if self.kind == "open_condition" else "unverified"
        return f"[{label}] {self.statement}"


OPEN_CONDITION = "open_condition"
JUSTIFICATION_GAP = "justification_gap"


#: The obligations being collected by the derivation currently in progress, or
#: ``None`` outside any derivation.
#:
#: Obligations belong to a derivation and to the derivative that produced them;
#: the list is scoped so that one derivation's conditions (e.g. a unique-argmax
#: condition on a ``Max``) never leak into another functional that does not
#: contain them.
_ACTIVE_SCOPE: "list | None" = None

#: derivation key -> obligations produced when that derivative was computed.
#:
#: Needed because ``gateaux_diff`` is memoised: on a cache hit no rule fires, so
#: nothing would be recorded and a *cached* derivative would come back with its
#: conditions silently missing. Losing a caveat is worse than losing a result.
#: Cleared together with the expression caches, so a recomputation re-records.
_OBLIGATIONS_BY_KEY: "dict[str, tuple]" = {}

#: SymPy expression -> obligations that computing ITS derivative produced.
#:
#: The derivative cache is *recursive*, so a new target can reuse a cached
#: child without firing any rule; obligations therefore travel at the
#: granularity the cache has, one entry per memoised subexpression, and compose
#: upward through every enclosing call.
_OBLIGATIONS_FOR_EXPR: dict = {}


@contextlib.contextmanager
def _subscope():
    """Collect only what the enclosed computation contributes."""
    global _ACTIVE_SCOPE
    previous = _ACTIVE_SCOPE
    _ACTIVE_SCOPE = []
    try:
        yield _ACTIVE_SCOPE
    finally:
        _ACTIVE_SCOPE = previous


@contextlib.contextmanager
def obligation_scope():
    """Collect obligations recorded while this context is active.

    Re-entrant and exception-safe: the previous scope is always restored, so a
    failed derivation cannot leave a half-filled collector behind for the next
    one to pick up.
    """
    global _ACTIVE_SCOPE
    previous = _ACTIVE_SCOPE
    _ACTIVE_SCOPE = []
    try:
        yield _ACTIVE_SCOPE
    finally:
        _ACTIVE_SCOPE = previous


def _record_obligation(kind: str, statement: str, *, origin: str = "engine",
                       target: str = "") -> None:
    """Record a condition against the derivation in progress, if any."""
    if _ACTIVE_SCOPE is None:
        return                      # no derivation running: nothing to scope it to
    semantic = OPEN_CONDITION if kind == "model" else JUSTIFICATION_GAP
    entry = DerivationCondition(origin=origin, kind=semantic,
                                statement=statement, target=target)
    if entry not in _ACTIVE_SCOPE:
        _ACTIVE_SCOPE.append(entry)


def _record_condition(cond: "DerivationCondition") -> None:
    """Re-record an already-built condition into the active scope."""
    if _ACTIVE_SCOPE is None:
        return
    if cond not in _ACTIVE_SCOPE:
        _ACTIVE_SCOPE.append(cond)


def remember_obligations(key: str, obligations) -> None:
    """Bind `obligations` to a derivation key so a cached reuse can replay them."""
    if obligations:
        _OBLIGATIONS_BY_KEY[key] = tuple(obligations)


def recall_obligations(key: str) -> tuple:
    """Obligations previously bound to `key`; empty when there are none."""
    return _OBLIGATIONS_BY_KEY.get(key, ())


def pending_obligations() -> list:
    """Obligations collected by the derivation in progress."""
    return list(_ACTIVE_SCOPE or ())


def depends_on_distribution(expr: sp.Expr) -> bool:
    """Whether any subterm of `expr` is a perturbed (P-dependent) atom.

    This is what separates a *legitimate* zero derivative -- a constant, a fixed
    known density, an exogenous symbol -- from a silently dropped term.
    """
    atoms = perturbed_atoms()
    if not atoms:
        return False
    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.Function) and node.func in atoms:
            return True
    return False


def _selector_derivative(expr: sp.Expr, want_max: bool) -> sp.Expr:
    """Gateaux derivative of ``Max``/``Min`` over P-dependent branches.

    Off the tie set exactly one branch attains the extremum, and there the
    functional coincides with that branch, so its derivative is that branch's
    derivative. On the tie set the map is not differentiable in general, and
    this returns no value for it: the indicators below are strict, using
    ``Heaviside(_, 0)`` so that a tie contributes zero rather than SymPy's
    default one-half. Averaging the branches at a tie would be inventing a
    derivative where none exists, which is precisely the failure this rule is
    here to avoid.

    That makes the result correct *almost everywhere provided the tie set is
    null*, which is not something the differentiator can know -- so the
    condition is recorded as an obligation rather than assumed. When every
    branch has the same derivative the branch choice cannot matter and no
    condition is needed; that case is returned unconditionally.
    """
    args = list(expr.args)
    derivs = [gateaux_diff(a) for a in args]

    if all(d == 0 for d in derivs):
        return sp.S.Zero

    distinct = {sp.srepr(sp.simplify(d)) for d in derivs}
    if len(distinct) == 1:
        # Every branch moves the same way: the extremum does too, ties or not.
        return derivs[0]

    _record_obligation(
        "model",
        "the extremum in Max/Min is attained by a unique branch almost surely "
        "(P(ties) = 0); on the tie set the functional is not pathwise "
        "differentiable in general and this derivative does not apply there",
        origin="max_min_rule", target="Max/Min branch selection",
    )
    out = sp.S.Zero
    for i, (a_i, d_i) in enumerate(zip(args, derivs)):
        if d_i == 0:
            continue
        cond = sp.S.One
        for j, a_j in enumerate(args):
            if i == j:
                continue
            gap = (a_i - a_j) if want_max else (a_j - a_i)
            cond *= sp.Heaviside(gap, 0)
        out += cond * d_i
    return out


def _check_head_provenance(head) -> None:
    """Record or refuse an opaque head whose derivative is about to be zero.

    ``Fixed`` heads pass silently: their zero derivative is what the
    declaration asserts. Undeclared heads are recorded under the permissive
    contract and refused under the strict / audit / formal ones, where a
    certificate would otherwise rest on an assumption nobody stated.
    """
    from .. import provenance as _prov

    src = _prov._head_source(head)
    unknown = src.unknown_names
    if not unknown:
        return
    name = unknown[0]
    if _prov.refuses_unknown():
        raise _prov.refuse_undeclared(name)
    _prov.note_assumption(_prov.undeclared_assumption(name))

def _ordinary_partials(expr: sp.Expr, active: tuple[bool, ...], *,
                       positive_first: bool = False) -> tuple[sp.Expr, ...]:
    """Ask SymPy for ordinary slot partials without differentiating an argument.

    Every actual argument is replaced at once. This keeps repeated arguments
    independent while SymPy differentiates the head and avoids passing a
    lowered Integral (or any other composite argument) to ``sp.diff``.
    """
    slots = tuple(sp.Dummy(f"arg{i}", positive=True if positive_first and i == 0
                           else None, real=True) for i in range(len(expr.args)))
    local = expr.func(*slots)
    replacements = dict(zip(slots, expr.args))
    partials = []
    for slot, moving in zip(slots, active):
        if not moving:
            partials.append(sp.S.Zero)
            continue
        partial = sp.diff(local, slot)
        if partial.has(sp.Derivative):
            raise UnsupportedNode(
                f"unresolved ordinary partial derivative of {expr}; "
                "no point-mass chain rule is established for this head"
            )
        partials.append(partial.xreplace(replacements))
    return tuple(partials)


@expr_cache()
def _gateaux_diff_cached(expr: sp.Expr) -> sp.Expr:
    """Compute the formal point-mass derivative over registered perturbed atoms.

    Perturbed atoms are SymPy ``Function`` instances registered via
    ``autoeif.symbols.register_perturbed_atom``. ``JOINT_DENSITY`` is
    pre-registered with the joint ``δ_prod − f`` rule; per-RV marginal
    densities (``MARGINAL_DENSITY[rv]``) are auto-registered on RV
    creation with their own ``δ(z − rv*) − f_{rv}(z)`` rule.
    """
    # Perturbed-atom leaf: dispatch via the registered point-mass rule.
    if isinstance(expr, sp.Function):
        atoms = perturbed_atoms()
        if expr.func in atoms:
            if any(depends_on_distribution(arg) for arg in expr.args):
                raise UnsupportedNode(
                    "a perturbed atom with a distribution-dependent argument "
                    "requires an additional spatial chain rule"
                )
            return atoms[expr.func](*expr.args)

    # Atom (Symbol, Number, etc.): zero
    if not getattr(expr, "args", None):
        return sp.S.Zero

    # Integral: commute past constant limits.  ∂_t ∫ g(.,t) = ∫ ∂_t g(.,t).
    if isinstance(expr, sp.Integral):
        if any(depends_on_distribution(endpoint)
               for lim in expr.limits for endpoint in lim[1:]):
            raise UnsupportedNode(
                "distribution-dependent integration limits require a Leibniz "
                "boundary rule; differentiating only the integrand is unsound"
            )
        inner = gateaux_diff(expr.function)
        if inner == 0:
            return sp.S.Zero
        return sp.Integral(inner, *expr.limits)

    # Derivative w.r.t. spatial variables: commute ∂_t past ∂_x by Schwarz.
    # ∂_t Derivative(g, x_1, ..., x_k) = Derivative(∂_t g, x_1, ..., x_k).
    # (Needed so spatial derivatives like ∂_X E[Y|X,Z] in Powell-style estimands
    # propagate through the perturbation pass — otherwise their t-content
    # would be silently dropped.)
    if isinstance(expr, sp.Derivative):
        inner = gateaux_diff(expr.expr)
        if inner == 0:
            return sp.S.Zero
        return sp.Derivative(inner, *expr.variable_count)

    # Max / Min: extremum over branches that may each depend on P.
    #
    # These are NOT ``sp.Function`` instances -- ``Max`` subclasses
    # ``MinMaxBase``/``Application`` -- so no generic rule matches them; the
    # final fall-through would return zero and discard both branches'
    # derivatives.
    if isinstance(expr, (sp.Max, sp.Min)):
        return _selector_derivative(expr, want_max=isinstance(expr, sp.Max))

    # Sum: linearity.
    if isinstance(expr, sp.Add):
        return sp.Add(*[gateaux_diff(a) for a in expr.args])

    # Product: product rule.
    if isinstance(expr, sp.Mul):
        terms = list(expr.args)
        out = sp.S.Zero
        for i in range(len(terms)):
            di = gateaux_diff(terms[i])
            if di == 0:
                continue
            out += sp.Mul(*(terms[:i] + [di] + terms[i + 1:]))
        return out

    # Power: a fixed exponent uses n·b^(n−1)·∂b.
    # With a moving exponent, ordinary partials come from SymPy on fresh
    # slots; the base must be strictly positive on the asserted domain.
    if isinstance(expr, sp.Pow):
        base, exp_ = expr.args
        de = gateaux_diff(exp_)
        if de != 0:
            if base.is_positive is not True:
                raise UnsupportedNode(
                    "a distribution-dependent Pow exponent requires a strictly "
                    f"positive base on its mathematical domain; got {base}"
                )
            db = gateaux_diff(base)
            if depends_on_distribution(base):
                _record_condition(DerivationCondition(
                    origin="smooth_power_domain", kind=OPEN_CONDITION,
                    statement="the positive-base condition remains valid "
                              "along the admissible distribution paths used for this "
                              "point-mass derivative",
                    target="moving-power base", target_expression=base,
                ))
            base_partial, exponent_partial = _ordinary_partials(
                expr, (db != 0, True), positive_first=True)
            return base_partial * db + exponent_partial * de
        db = gateaux_diff(base)
        if db == 0:
            return sp.S.Zero
        return exp_ * sp.Pow(base, exp_ - 1) * db

    # Absolute value: |u| = max(u, -u), a piecewise-linear selector over two
    # P-dependent branches. It is routed through the selector rule so the
    # kink at u = 0 is handled exactly as a Max/Min tie -- strict branch
    # indicators and the same recorded unique-branch obligation -- rather than
    # through SymPy's sign(u), which silently assigns the tie a derivative of 0.
    # ``sp.Abs`` is a ``Function`` subclass, so this must precede the generic
    # chain rule below.
    if isinstance(expr, sp.Abs):
        u = expr.args[0]
        if gateaux_diff(u) == 0:
            return sp.S.Zero
        from .selector import ModelMax
        return _selector_derivative(ModelMax(u, -u), want_max=True)

    # The optional second arguments of these structural heads are conventions
    # (delta derivative order and value of a step at zero), not smooth slots.
    # DiracDelta in particular refuses a symbolic derivative order, so the
    # simultaneous-Dummy rule for ordinary heads must not rewrite that slot.
    if isinstance(expr, (sp.DiracDelta, sp.Heaviside)):
        for option in expr.args[1:]:
            if gateaux_diff(option) != 0:
                raise UnsupportedNode(
                    f"a moving convention argument of {expr.func.__name__} "
                    "has no point-mass derivative rule"
                )
        da = gateaux_diff(expr.args[0])
        if da == 0:
            return sp.S.Zero
        slot = sp.Dummy("arg", real=True)
        partial = sp.diff(expr.func(slot, *expr.args[1:]), slot)
        if partial.has(sp.Derivative):
            raise UnsupportedNode(
                f"unresolved ordinary partial derivative of {expr}; "
                "no point-mass chain rule is established for this head"
            )
        return partial.xreplace({slot: expr.args[0]}) * da

    # Generic Function f(g1, g2, ...) where arguments may contain P-dependent
    # atoms. SymPy supplies only the ordinary partials of the fixed head;
    # AutoEIF supplies every argument's point-mass derivative recursively.
    if isinstance(expr, sp.Function):
        # Whose function is this? A head with no registered perturbation rule
        # is differentiated by the chain rule alone, which is correct only if
        # the head itself does not move with P. For a declared ``Fixed`` object
        # that is established; for a head nobody declared it is an assumption,
        # and an assumed zero derivative is indistinguishable in the output
        # from a term that cancelled. So it is either recorded or
        # refused -- never silent. See ``autoeif.provenance``.
        _check_head_provenance(type(expr))
        out = sp.S.Zero
        argument_derivatives = tuple(gateaux_diff(a) for a in expr.args)
        if all(da == 0 for da in argument_derivatives):
            return out
        partials = _ordinary_partials(
            expr, tuple(da != 0 for da in argument_derivatives))
        for partial, da in zip(partials, argument_derivatives):
            if da != 0:
                out += partial * da
        return out

    # Nothing matched. Returning zero here is only safe when the node carries no
    # distribution dependence at all -- a constant, an exogenous symbol, a fixed
    # known density. If any child is a perturbed atom, a zero derivative is a
    # wrong answer wearing the costume of a conservative one, so refuse loudly.
    #
    # `Max`/`Min` are handled above; the remaining members of this hazard class
    # are relationals (`Eq`, `Lt`, ...) and any future SymPy node that is an
    # `Expr` with args but neither a `Function` nor one of the arithmetic heads.
    if depends_on_distribution(expr):
        raise UnsupportedNode(
            f"{type(expr).__name__} is not differentiated by autoeif's point-mass "
            f"engine, and its arguments depend on P, so its derivative is not "
            f"zero. Refusing to drop the term silently. Node: {expr}"
        )
    return sp.S.Zero


def gateaux_diff(expr: sp.Expr) -> sp.Expr:
    """Memoised point-mass derivative that carries its conditions with it.

    The derivative itself is cached by :func:`_gateaux_diff_cached`. This
    wrapper caches the *obligations* alongside it at the same granularity, so a
    warm run and a cold run of the same target return the same formula **and**
    the same conditions.

    Composition is what makes it correct for new targets: obligations recorded
    while computing a subexpression are stored against that subexpression and
    also re-recorded into the caller's scope, so an enclosing expression that
    reuses a cached child inherits the child's conditions instead of silently
    dropping them.
    """
    try:
        hash(expr)
        hashable = True
    except TypeError:                   # pragma: no cover - defensive
        hashable = False

    if hashable:
        remembered = _OBLIGATIONS_FOR_EXPR.get(expr)
        if remembered is not None:
            for cond in remembered:
                _record_condition(cond)
            return _gateaux_diff_cached(expr)

    with _subscope() as produced:
        out = _gateaux_diff_cached(expr)
    produced = tuple(produced)

    if hashable and produced:
        _OBLIGATIONS_FOR_EXPR[expr] = produced
    for cond in produced:
        _record_condition(cond)
    return out


#: `symbols._clear_pipeline_caches` calls this; the derivative cache and the
#: obligation memos must be dropped together or a warm result could come back
#: with conditions that no longer correspond to it.
def _clear_all_caches() -> None:
    _gateaux_diff_cached.cache_clear()
    _OBLIGATIONS_FOR_EXPR.clear()
    _OBLIGATIONS_BY_KEY.clear()


# The ignore below, as in sifter.py: a cache-control hook hung on a plain
# function, which the checker cannot model, but which reset_registry() and
# session() depend on.
gateaux_diff.cache_clear = _clear_all_caches  # type: ignore[attr-defined]
