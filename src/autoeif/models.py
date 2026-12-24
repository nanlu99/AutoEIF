"""The DSL ``Model``.

A ``Model`` is a structured grouping of:

* random variables (``rvs``),
* factorisation hints (``factors``) — a tuple of
  ``(target_name, conds_names, kind, params)`` records,
* equality / structural constraints (``constraints``) — a tuple of
  ``sympy.Eq`` (or ``sympy.Expr``) objects,
* an optional observation tuple (``observe``) declaring what the analyst
  actually sees (e.g. ``(min(T,C), 1{T<=C})`` for random censoring).

The point of ``Model`` is to give analysts a single place to *describe* the
semiparametric model.  The factorisation/constraint
information is used for documentation and round-tripping only; the lowering pass
uses the canonical joint density.  ``to_estimand`` therefore simply wraps
its argument in a normal :class:`autoeif.dsl.Estimand` so the symbolic
compiler can lower it.

``Model`` doubles as a context manager that snapshots and restores
the global RV registry on ``__enter__`` / ``__exit__``. This lets users write
multiple estimands in a single script without silent registry-sharing bugs::

    with autoeif.model() as m:
        Y = m.RV("Y"); Z = m.RV("Z")
        psi = Estimand(...)
        res = derive(psi)

    with autoeif.model() as m2:    # entirely fresh — no leak from above
        ...
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import sympy as sp

from .dsl import RV, E, Estimand, Expectation, ImplicitEstimand

FunctionalLike = Union[Expectation, RV, ImplicitEstimand, Estimand, sp.Expr]


@dataclass(frozen=True)
class Model:
    """Lightweight semiparametric model description.

    Attributes
    ----------
    rvs:
        Tuple of random variables that comprise the (full or observed) data.
    factors:
        Tuple of factorisation records of the form
        ``(target_name, conds_names, kind, params)`` where ``kind`` is a
        string tag (e.g. ``"logistic"``, ``"linear"``, ``"normal"``) and
        ``params`` is an arbitrary tuple.  Treated as documentation.
    constraints:
        Tuple of structural constraints (typically ``sympy.Eq``).  Recorded
        as documentation; the derivation does not use them.
    observe:
        Optional tuple describing observed quantities (e.g. the censored-data
        pair).  Treated as documentation.
    """

    rvs: Tuple[RV, ...] = ()
    factors: Tuple = ()
    constraints: Tuple = ()
    observe: Optional[Tuple] = None

    def __post_init__(self) -> None:
        """Warn that the descriptive fields do not restrict anything.

        ``factors``, ``constraints`` and ``observe`` are recorded and printed;
        no pass reads them, so a model described here is the nonparametric one
        and the derivation returns the nonparametric influence function. That
        is a reasonable thing for a *description* to do and an unreasonable
        thing for a reader to have to discover: someone who writes a known
        propensity into ``factors`` would otherwise receive the unrestricted
        answer with nothing to indicate that their restriction was ignored.
        A restriction that actually changes the tangent space is declared on
        the typed surface, whose ``factorized`` model kind is compiled, checked
        and refused when its factors are inconsistent.
        """
        if self.factors or self.constraints or self.observe is not None:
            warnings.warn(
                "autoeif.Model records `factors`, `constraints` and `observe` "
                "as documentation: no pass reads them, so they do not restrict "
                "the model, do not change the tangent space, and do not change "
                "the influence function that is returned. To declare a "
                "restriction that is compiled and checked, use the typed "
                "surface's `factorized` model kind (docs/models-and-tangent-"
                "spaces.md).",
                UserWarning,
                stacklevel=3,
            )

    # ------------------------------------------------------------------
    # API
    # ------------------------------------------------------------------
    def to_estimand(self, target_functional: FunctionalLike) -> Estimand:
        """Coerce ``target_functional`` into a regular :class:`Estimand`.

        Accepts:

        * an :class:`Estimand` — returned unchanged;
        * an :class:`ImplicitEstimand` — wrapped (its ``equation`` becomes
          the estimand expression so the compiler can lower it);
        * an :class:`Expectation` — wrapped directly;
        * an :class:`RV` — interpreted as ``E[that_RV]``;
        * any other ``sympy.Expr`` — wrapped as an estimand expression.
        """
        if isinstance(target_functional, Estimand):
            return target_functional
        if isinstance(target_functional, ImplicitEstimand):
            return Estimand(expr=target_functional.equation)
        if isinstance(target_functional, Expectation):
            return Estimand(expr=target_functional)
        if isinstance(target_functional, RV):
            return Estimand(expr=E(target_functional))
        if isinstance(target_functional, sp.Expr):
            return Estimand(expr=target_functional)
        raise TypeError(
            f"Model.to_estimand: unsupported target functional type "
            f"{type(target_functional).__name__}"
        )

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------
    def rv_names(self) -> Tuple[str, ...]:
        return tuple(rv.name for rv in self.rvs)

    def get_rv(self, name: str) -> Optional[RV]:
        for rv in self.rvs:
            if rv.name == name:
                return rv
        return None

    # ------------------------------------------------------------------
    # Context-manager scoping
    # ------------------------------------------------------------------
    # Every module-level mutable that ``reset_registry()`` touches is
    # snapshotted on ``__enter__`` and restored on ``__exit__``, so the
    # block runs against a fresh registry without mutating the caller's
    # state. Snapshot is stored on the instance via ``object.__setattr__``
    # to bypass the frozen-dataclass write barrier.
    def __enter__(self) -> "Model":
        from .symbols import _snapshot_state, reset_registry

        snap = _snapshot_state()
        object.__setattr__(self, "_snapshot", snap)
        # Start the block from a clean slate — independent of whatever the
        # caller had registered before entering the ``with``.
        reset_registry()
        # If the user supplied ``rvs=(...)`` at construction, re-register
        # them inside the fresh scope so ``m.get_rv(name)`` keeps working.
        for rv in self.rvs:
            # Re-running RV's post_init logic would require reconstruction;
            # registering directly via the symbols API is sufficient.
            from .symbols import register_rv as _register
            _register(rv.name, rv.continuous)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        from .symbols import _restore_state

        snap = getattr(self, "_snapshot", None)
        if snap is not None:
            _restore_state(snap)
            object.__setattr__(self, "_snapshot", None)
        # Returning None propagates any in-flight exception; this manager
        # never suppresses one.
        return None

    def RV(self, name: str, continuous: bool = True) -> RV:
        """Declare an RV scoped to this model block.

        Thin proxy over the global :class:`autoeif.dsl.RV` constructor; the
        resulting RV is registered in whichever registry is currently active
        (i.e. the snapshotted-then-cleared one inside a ``with`` block).
        """
        return RV(name=name, continuous=continuous)
