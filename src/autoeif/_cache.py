"""Hash-keyed memoisation primitives for engine + sifter.

Also exposes a ``session()`` context manager that holds the engine /
sifter caches across multiple ``derive()`` calls, useful for bulk
derivations (e.g. running 100 specifications in a loop).
"""
from __future__ import annotations

import contextlib
import functools


def expr_cache():
    """Decorator that memoises a function on its first arg.

    The first arg is expected to be a SymPy expression. The key is the
    expression *itself* (which compares structurally via ``__eq__``)
    rather than on ``hash(expr)`` — Python's ``hash(-1) == hash(-2) ==
    -2`` sentinel quirk would otherwise cause silent collisions between
    e.g. ``sp.Integer(-1)`` and ``sp.Integer(-2)`` and corrupt
    downstream symbolic results.
    """
    def deco(fn):
        memo: dict = {}

        @functools.wraps(fn)
        def wrapper(expr, *a, **kw):
            try:
                key = (expr, a, tuple(sorted(kw.items())))
            except TypeError:
                return fn(expr, *a, **kw)
            if key in memo:
                return memo[key]
            v = fn(expr, *a, **kw)
            memo[key] = v
            return v

        wrapper.cache_clear = memo.clear
        return wrapper

    return deco


@contextlib.contextmanager
def session():
    """Hold engine / sifter caches across multiple ``derive()`` calls.

    Bulk users running many derivations in a loop benefit from cache
    persistence: the engine recognises common subexpressions across
    estimands. The engine and sifter caches are shared by the
    derivations until something clears them (``reset_registry()``
    does, inside this context too); on exit this context clears them
    once.

    Example
    -------

        with autoeif.session():
            for estimand in estimands:
                results.append(autoeif.derive(estimand))
    """
    # The context does not disable cache clears: ``reset_registry`` runs between independent derivations
    # (the developer test suite calls it between test cases), but bulk derivation in a single ``with``
    # block doesn't typically call ``reset_registry`` between iterations.
    # The context exists to make the user intent explicit and to give
    # cache-life management a single entry point.
    try:
        yield
    finally:
        # Clear once on exit so subsequent unrelated derivations
        # start from a clean cache.
        from ._pipeline.engine import gateaux_diff as _ge
        from ._pipeline.sifter import sift as _sf
        _ge.cache_clear()
        _sf.cache_clear()
