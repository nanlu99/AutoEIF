"""Printer fast path: an undefined-function "number" is not a complex number.

SymPy's ``Expr.as_terms`` -- reached from ``str``, ``srepr`` and ``latex``
through ``as_ordered_terms`` -- tries ``complex(factor)`` on every factor whose
``is_number`` is True. It folds the factor into the numeric coefficient when
that succeeds, and keeps it as a generator when it raises ``TypeError`` or
``ValueError`` (both are caught there). A closed factor such as
``Integral(f(y), (y, 0, 1))**-2`` is ``is_number`` -- it has no free symbols --
yet contains an undefined function, so ``complex()`` cannot succeed on it. It
nevertheless fails slowly: ``Expr.__complex__`` first runs ``evalf``
(numerical quadrature of an integrand it cannot evaluate, plus assumption
queries) and only then fails to convert the unevaluated result to ``float``. On
the pre-refold stages of a large derivation (the Gateaux and sifted outputs a
dependency record fingerprints) that failure path costs seconds per factor and
dominates printing.

Inside :func:`undefined_function_numbers_are_not_complex`, ``Expr.__complex__``
raises that ``TypeError`` immediately when the expression contains an applied
undefined function without a numerical implementation (no ``_imp_``, i.e. not
built by ``implemented_function``); every other expression is delegated to the
original method. ``as_terms`` then takes the branch it would have taken after
the slow failure, so the printed text -- and every fingerprint hashed from it --
is unchanged. The guard differs from the original only where the original's
``complex()`` on such a factor would NOT have ended in ``TypeError`` /
``ValueError``: where ``evalf`` succeeds because the undefined function is
annihilated numerically (multiplied by a constant that is zero numerically but
not structurally), or where it raises something else (``RecursionError``, say)
and the whole print fails. Neither is a shape the derivation stages produce.

The patch is process-global while active. It is installed by the outermost
entry and removed by the matching exit (a depth counter under a lock, so nested
and interleaved use is safe), and it is always removed in ``finally``. Setting
:data:`ENABLED` to False makes the context manager a no-op, which is how tests
compute the unguarded result for comparison.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional

from sympy.core.expr import Expr
from sympy.core.function import AppliedUndef

__all__ = ["ENABLED", "has_unimplemented_undefined_function",
           "undefined_function_numbers_are_not_complex"]

#: Module switch. False turns :func:`undefined_function_numbers_are_not_complex`
#: into a no-op (tests use it to compute the unguarded reference result).
ENABLED = True

_LOCK = threading.RLock()
_DEPTH = 0
#: ``Expr.__dict__["__complex__"]`` as found by the outermost entry; restored by
#: the matching exit and used as the delegate meanwhile.
_SAVED: Optional[Callable[[Any], complex]] = None

_REASON = ("expression contains an undefined function and cannot be converted "
           "to a complex number")


def has_unimplemented_undefined_function(expr: Any) -> bool:
    """True when ``expr`` contains an applied undefined function with no ``_imp_``."""
    try:
        heads = expr.atoms(AppliedUndef)
    except Exception:  # noqa: BLE001 -- a probe must never change behaviour
        return False
    return any(getattr(head.func, "_imp_", None) is None for head in heads)


def _guarded_complex(self: Expr) -> complex:
    if has_unimplemented_undefined_function(self):
        raise TypeError(_REASON)
    delegate = _SAVED
    if delegate is None:  # pragma: no cover - only if Expr had no __complex__
        raise TypeError(_REASON)
    return delegate(self)


def _enter() -> bool:
    """Install the guard on the outermost entry; return whether one is active."""
    global _DEPTH, _SAVED
    with _LOCK:
        if _DEPTH == 0:
            original = Expr.__dict__.get("__complex__")
            if original is None:  # pragma: no cover - not in supported SymPy
                return False
            _SAVED = original
            Expr.__complex__ = _guarded_complex  # type: ignore[method-assign]
        _DEPTH += 1
        return True


def _exit() -> None:
    global _DEPTH
    with _LOCK:
        _DEPTH -= 1
        if _DEPTH == 0 and _SAVED is not None:
            Expr.__complex__ = _SAVED  # type: ignore[method-assign]


@contextmanager
def undefined_function_numbers_are_not_complex() -> Iterator[None]:
    """Make ``complex()`` fail fast on expressions with undefined functions.

    Wrap printing calls (``str``, ``srepr``) whose output is hashed or measured;
    see the module docstring for why the printed text is unchanged.
    """
    if not ENABLED:
        yield
        return
    active = _enter()
    try:
        yield
    finally:
        if active:
            _exit()
