"""Selector nodes (``Max``/``Min``) that survive later substitution.

Why this exists
---------------
``compiler._unfold_nuisance_atoms`` rebuilds a ``Max`` over *lowered*
conditional means. Every symbol in such an operand is bound by an integral, so
``free_symbols`` is empty, SymPy classifies it as a **number**, and
``MinMaxBase._new_args_filter`` then demands it be numerically comparable --
which it never is, because it holds an undefined density. That is not the
realness precondition failing; it is SymPy insisting on *ordering the operands
at construction time*, which is exactly the question the derivation exists to
answer symbolically (``engine._selector_derivative`` answers it with strict
``Heaviside(gap, 0)`` branch indicators).

Rebuilding with ``evaluate=False`` clears that one construction, and the
lowering and ``derive`` both succeed with it -- ``derive`` only because
``_selector_derivative`` consumes the node by recursing into its arguments
before anything substitutes into the node as a whole. The expression handed
back is still fragile: an ``xreplace`` or ``subs`` into it, which the identity
loop, the refolder and any caller perform, rebuilds the selector through
``self.func(*args)`` with evaluation back on and raises the original
``ValueError`` again.

So the tolerance has to live on the class. These subclasses keep the realness
precondition -- an operand SymPy can *prove* non-real or infinite is still
rejected, by the caller's guard -- keep every lattice decision SymPy *can*
make, and defer only the ordering it cannot.
"""
from __future__ import annotations

import sympy as sp
from sympy.functions.elementary.miscellaneous import ShortCircuit


class _ModelSelector:
    """Shared ``Max``/``Min`` argument filter that does not order operands."""

    #: The stock SymPy class whose lattice semantics this node carries.
    #:
    #: SymPy's lattice helpers identify the operation by *class identity*:
    #: ``_collapse_arguments`` branches on ``cls == Min`` / ``cls == Max``, and
    #: ``_find_localzeros`` keeps a candidate only when ``_is_connected``
    #: returns the class object ``cls`` itself. A subclass matches neither and
    #: silently degrades -- ``ModelMax(2, 5)`` would return 2. Both helpers run
    #: under the stock class so those comparisons mean what SymPy intends, and
    #: the result is renormalised on the way back so no stock selector (which
    #: would raise on the next substitution) survives.
    _stock: type

    @classmethod
    def _find_localzeros(cls, values, **options):
        return cls._stock._find_localzeros(values, **options)

    @classmethod
    def _collapse_arguments(cls, args, **assumptions):
        collapsed = cls._stock._collapse_arguments(args, **assumptions)
        return frozenset(as_model_selector(a) for a in collapsed)

    @classmethod
    def _new_args_filter(cls, arg_sequence):
        for arg in arg_sequence:
            if not isinstance(arg, sp.Expr):
                raise ValueError(
                    f"{cls.__name__} operand {arg!r} is not a SymPy expression."
                )
            if arg.is_extended_real is False:
                # Kept from SymPy: an operand that is provably non-real makes
                # the extremum meaningless. That is a decision the CAS *can*
                # make, so deferring it would hide a malformed model.
                raise ValueError(
                    f"{cls.__name__} operand {arg} is provably not real."
                )
            if arg == cls.zero:
                raise ShortCircuit(arg)
            if arg == cls.identity:
                continue
            if isinstance(arg, cls):
                yield from arg.args
            else:
                yield arg

    # Display: these are ordinary maxima and minima to the reader. Only
    # ``srepr`` shows the distinct class, so the node type stays visible where
    # provenance needs it and invisible where it would only be noise.
    def _latex(self, printer):
        name = r"\max" if isinstance(self, sp.Max) else r"\min"
        return (name + r"\left("
                + ", ".join(printer._print(a) for a in self.args) + r"\right)")

    def _sympystr(self, printer):
        name = "Max" if isinstance(self, sp.Max) else "Min"
        return f"{name}({', '.join(printer._print(a) for a in self.args)})"


class ModelMax(_ModelSelector, sp.Max):
    """``Max`` whose operands are ordered by the model, not by the CAS."""

    _stock = sp.Max


class ModelMin(_ModelSelector, sp.Min):
    """``Min`` whose operands are ordered by the model, not by the CAS."""

    _stock = sp.Min


def selector_class_for(node) -> type:
    """The model-scoped class matching ``node``'s lattice operation."""
    return ModelMax if isinstance(node, sp.Max) else ModelMin


def as_model_selector(expr):
    """Rewrite every stock ``Max``/``Min`` in ``expr`` to its model-scoped form."""
    if not isinstance(expr, sp.Basic):
        return expr
    subs = {}
    for node in sp.preorder_traversal(expr):
        if not isinstance(node, (sp.Max, sp.Min)):
            continue
        if isinstance(node, _ModelSelector) or node in subs:
            continue
        subs[node] = selector_class_for(node)(*node.args)
    return expr.xreplace(subs) if subs else expr
