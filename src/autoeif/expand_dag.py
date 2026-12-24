"""Call-local sharing for SymPy's default deep expansion.

CAS optimization (part of the symbolic step, not checked by Lean): the hint
order and fixed-point schedule match Expr.expand's default expansion. Only repeated visits within a hint are reused;
functions, event arguments, binders and noncommuting factors remain intact.
"""
from __future__ import annotations

import sympy as sp
from sympy.core.expr import Expr


def expand_default_dag(expr: sp.Expr, *, memo: dict | None = None) -> sp.Expr:
    """Return the default ``sp.expand(expr)`` with call-local per-hint memos.

    No force flags, assumptions, atom replacement or global caches are added.
    A class overriding the top-level expand method retains its own behavior.
    The memo includes the hint; reusing a result across different hints would
    change expansion order (e.g. logs and products). No exception is swallowed.
    """
    expr = sp.sympify(expr)
    if sp.__version__ != "1.14.0":
        return sp.expand(expr)
    if type(expr).expand is not Expr.expand:
        return sp.expand(expr)
    hints = dict(power_base=True, power_exp=True, mul=True, log=True,
                 multinomial=True, basic=True)
    memos: dict[str, dict] = {} if memo is None else memo

    def visit(node, hint):
        memo = memos.setdefault(hint, {})
        try:
            if node in memo:
                return memo[node]
        except TypeError:
            return Expr._expand_hint(node, hint, **hints)
        hit = False
        if getattr(node, 'args', ()) and not node.is_Atom:
            args = []
            for arg in node.args:
                expanded, changed = visit(arg, hint)
                hit |= changed
                args.append(expanded)
            if hit:
                node_after = node.func(*args)
            else:
                node_after = node
        else:
            node_after = node
        if hasattr(node_after, hint):
            expanded = getattr(node_after, hint)(**hints)
            if expanded != node_after:
                result = expanded, True
            else:
                result = node_after, hit
        else:
            result = node_after, hit
        memo[node] = result
        return result

    for hint in ('basic', 'log', 'multinomial', 'mul', 'power_base', 'power_exp'):
        expr, _ = visit(expr, '_eval_expand_' + hint)
    while True:
        before = expr
        for hint in ('multinomial', 'mul', 'log'):
            expr, _ = visit(expr, '_eval_expand_' + hint)
        if expr == before:
            return expr


def cancel_default_dag(expr: sp.Expr) -> sp.Expr:
    """Default expression cancellation with shared expansion and recursion.

    This follows SymPy's expression-only cancel path: signsimp/factor_terms,
    expanded numerator/denominator polynomial conversion, then the original
    noncommutative/Piecewise fallback on the ORIGINAL factored expression.
    In particular it does not skip conversion solely on initial commutativity:
    expansion can erase noncommuting terms and allow conversion to succeed.
    ``expand=False`` is confined to sring on already default-expanded inputs.
    """
    if sp.__version__ != "1.14.0":
        return sp.cancel(expr)

    from sympy.core.relational import Relational
    from sympy.functions.elementary.piecewise import Piecewise
    from sympy.logic.boolalg import BooleanAtom
    from sympy.polys.polyerrors import PolynomialError
    from sympy.polys.rings import sring

    memo: dict = {}
    expanded: dict = {}
    expansion_memo: dict = {}

    def expand(node):
        if node not in expanded:
            expanded[node] = expand_default_dag(node, memo=expansion_memo)
        return expanded[node]

    def cancel(node):
        if node in memo:
            return memo[node]
        f = sp.signsimp(node)
        if f.is_Number or isinstance(f, Relational) or not isinstance(f, Expr):
            return f
        f = sp.factor_terms(f, radical=True)
        p, q = f.as_numer_denom()
        try:
            if f.has(Piecewise):
                raise PolynomialError()
            ring, (numerator, denominator) = sring((expand(p), expand(q)), expand=False)
            if not ring.ngens:
                result = expand(f)
            else:
                numerator, denominator = numerator.cancel(denominator)
                result = numerator.as_expr() / denominator.as_expr()
        except PolynomialError:
            if f.is_commutative and not f.has(Piecewise):
                raise
            if f.is_Add or f.is_Mul:
                commutative, other = [], []
                for arg in f.args:
                    (commutative if arg.is_commutative is True and not arg.has(Piecewise)
                     else other).append(arg)
                # Noncommuting children come before the collected commutative
                # expression. Multiplication order stays.
                other = [cancel(arg) for arg in other]
                result = f.func(cancel(f.func(*commutative)), *other)
            else:
                replacements = []
                traversal = sp.preorder_traversal(f)
                next(traversal)
                for child in traversal:
                    if isinstance(child, BooleanAtom) or not isinstance(child, Expr):
                        continue
                    try:
                        replacements.append((child, cancel(child)))
                        traversal.skip()
                    except NotImplementedError:
                        pass
                result = f.xreplace(dict(replacements))
        memo[node] = result
        return result

    return cancel(sp.sympify(expr))
