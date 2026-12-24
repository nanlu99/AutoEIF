"""Dependency provenance: what varies with ``P``, what is held fixed, what is unknown.

An estimand is a functional of the statistical law ``P``, but its expression may
also mention objects that are *not* functionals of ``P``: a known reference
density, a fixed evaluation policy, a design weight the investigator chose. The
pathwise derivative acts on the first kind and annihilates the second::

    d/dt Psi(P_t) |_{t=0}      acts on P-dependent nodes
    D_P G_0 = 0                for an externally fixed object G_0

Both halves of that statement have to be *established*, not assumed. An opaque
``sp.Function`` head with no registered perturbation rule would differentiate to
zero. That is the right answer for a fixed object and the wrong answer
for a P-dependent one the user forgot to declare, and the two would be
indistinguishable in the output. A wrong zero derivative does not look wrong; it
looks like a term that cancelled.

Three provenances, not two
--------------------------
The distinction that matters is three-valued, so the tags are three-valued:

``LAW``       the node varies with ``P``: a perturbed density atom, or anything
              built from one.
``FIXED``     the node is an externally supplied object the user declared with
              :class:`autoeif.dsl.Fixed`. Its derivative is zero *because it was
              declared exogenous*, which is a statement the result carries.
``UNKNOWN``   an opaque head nobody declared. Its derivative is not known to be
              anything. Under :data:`PERMISSIVE` it is treated as fixed and the
              assumption is recorded verbatim; under :data:`STRICT`, :data:`AUDIT`
              and :data:`FORMAL` it is refused, because a certificate that rests
              on an undeclared assumption states less than it appears to.

Source sets rather than a single tag
------------------------------------
A node does not carry one tag; it carries the *set of sources* it depends on, so
``p_0(X) * mu(X)`` is not merely "P-dependent" but ``{law, fixed:p_0}``. The set
is what lets a later pass ask a question a single bit cannot answer: which fixed
object supplies the measure of this integral, while the integrand moves with
``P``? That is the Luedtke--Carone--van der Laan class in which a point mass
moves the integrand only on a null set of the integrating measure, and
:func:`fixed_measure_integrals` recognises it from the dependency structure
alone.

Scope
-----
This module decides *provenance*. It does not decide whether a functional is
pathwise differentiable, whether a candidate is an influence function, or
whether an integral converges.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Callable, FrozenSet, Iterable, Tuple

import sympy as sp

__all__ = [
    "Source",
    "Provenance",
    "LAW_SOURCE",
    "PERMISSIVE",
    "STRICT",
    "AUDIT",
    "FORMAL",
    "UndeclaredProvenance",
    "mode",
    "current_mode",
    "refuses_unknown",
    "register_fixed_atom",
    "fixed_atoms",
    "is_fixed_atom",
    "clear_fixed_atoms",
    "analyse",
    "provenance_of",
    "fixed_measure_integrals",
    "assumption_scope",
    "note_assumption",
    "FixedObjectError",
    "holding",
]


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------
@dataclass(frozen=True, order=True)
class Source:
    """One thing an expression can depend on.

    ``kind`` is ``"law"`` (the statistical law ``P``), ``"fixed"`` (a declared
    exogenous object) or ``"unknown"`` (an opaque head nobody declared).
    ``name`` identifies the object; for the law it is simply ``"P"``.
    """

    kind: str
    name: str

    def __str__(self) -> str:  # pragma: no cover - display only
        return self.name if self.kind == "law" else f"{self.kind}:{self.name}"


#: The law itself. Every perturbed atom contributes exactly this source.
LAW_SOURCE = Source("law", "P")


@dataclass(frozen=True)
class Provenance:
    """The set of sources a node depends on."""

    sources: FrozenSet[Source] = frozenset()

    def __or__(self, other: "Provenance") -> "Provenance":
        return Provenance(self.sources | other.sources)

    @property
    def varies_with_P(self) -> bool:
        """True when some perturbed atom lies below this node."""
        return any(s.kind == "law" for s in self.sources)

    @property
    def fixed_names(self) -> Tuple[str, ...]:
        return tuple(sorted(s.name for s in self.sources if s.kind == "fixed"))

    @property
    def unknown_names(self) -> Tuple[str, ...]:
        return tuple(sorted(s.name for s in self.sources if s.kind == "unknown"))

    def __str__(self) -> str:  # pragma: no cover - display only
        if not self.sources:
            return "{}"
        return "{" + ", ".join(str(s) for s in sorted(self.sources)) + "}"


EMPTY = Provenance()
LAW = Provenance(frozenset({LAW_SOURCE}))


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------
#: Treat an undeclared opaque head as fixed, and say so in the assumptions.
PERMISSIVE = "permissive"
#: Refuse an undeclared opaque head whose derivative would be assumed zero.
STRICT = "strict"
#: As STRICT; named separately so a report can say which contract it ran under.
AUDIT = "audit"
#: As STRICT; the contract a certificate-producing route runs under.
FORMAL = "formal"

_REFUSING_MODES = frozenset({STRICT, AUDIT, FORMAL})
_MODES = frozenset({PERMISSIVE}) | _REFUSING_MODES

_mode = PERMISSIVE


class UndeclaredProvenance(Exception):
    """An opaque head's dependence on ``P`` was never declared.

    Raised only in a refusing mode. The message names the head and the two ways
    to resolve it, because both are legitimate: the object really is exogenous
    (declare it ``Fixed``) or it really is a functional of ``P`` (declare it as
    a ``Nuisance`` / perturbed atom, which gives it a derivative).
    """


class FixedObjectError(ValueError):
    """A fixed declaration collides with, or contradicts, a P-dependent one."""


def current_mode() -> str:
    return _mode


def refuses_unknown() -> bool:
    return _mode in _REFUSING_MODES


@contextlib.contextmanager
def mode(name: str):
    """Run a derivation under a provenance contract.

    The engine memoises derivatives, and whether an undeclared head is refused
    or silently zeroed is part of what a derivative *means* -- so the caches are
    cleared on the way in and on the way out rather than letting a permissive
    result be served to a strict caller.
    """
    global _mode
    if name not in _MODES:
        raise ValueError(f"unknown provenance mode {name!r}; expected one of {sorted(_MODES)}")
    previous = _mode
    _clear_caches()
    _mode = name
    try:
        yield name
    finally:
        _mode = previous
        _clear_caches()


def _clear_caches() -> None:
    try:  # circular at import time
        from ._pipeline.engine import gateaux_diff

        gateaux_diff.cache_clear()  # type: ignore[attr-defined]
    except ImportError:  # pragma: no cover - import order only
        pass


# ---------------------------------------------------------------------------
# The fixed-atom registry
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FixedMeta:
    """What a declared exogenous object is."""

    name: str
    arity: int
    description: str = ""


_FIXED_ATOMS: "dict[type, FixedMeta]" = {}


def register_fixed_atom(name: str, arity: int, description: str = "") -> type:
    """Declare ``name`` an externally fixed object and return its SymPy head.

    Rejects a name that already carries a perturbation rule or belongs to a
    registered ``Nuisance``. Those objects *do* move with ``P``; declaring one
    fixed would not make it fixed, it would only stop the engine differentiating
    it -- the exact silent-zero failure this module exists to remove.
    """
    from .symbols import all_nuisance_atoms, perturbed_atoms

    head = sp.Function(name)
    for existing in perturbed_atoms():
        if getattr(existing, "__name__", None) == name:
            raise FixedObjectError(
                f"{name!r} is a perturbed atom: it is a functional of P, so it "
                f"cannot be declared fixed. Differentiating it is the point."
            )
    for existing in all_nuisance_atoms():
        if getattr(existing, "__name__", None) == name:
            raise FixedObjectError(
                f"{name!r} is a registered Nuisance, whose definition is a "
                f"functional of P; it cannot also be an externally fixed object."
            )
    previous = _FIXED_ATOMS.get(head)
    if previous is not None and previous.arity != arity:
        raise FixedObjectError(
            f"{name!r} was already declared fixed with arity {previous.arity}, "
            f"not {arity}; one name, one object."
        )
    _FIXED_ATOMS[head] = FixedMeta(name=name, arity=arity, description=description)
    return head


def fixed_atoms() -> "dict[type, FixedMeta]":
    """Read-only handle on the declared fixed objects."""
    return _FIXED_ATOMS


def is_fixed_atom(head) -> bool:
    return head in _FIXED_ATOMS


def clear_fixed_atoms() -> None:
    _FIXED_ATOMS.clear()
    _FIXED_LAWS.clear()


#: Declared KNOWN tables for fixed objects: ``head -> ((x, weight), …)``.
#: Kept apart from `FixedMeta` on purpose: the table plays no part in
#: differentiation or in the dependency record, only in numerical evaluation,
#: so a run that declares one records exactly the same provenance as one that
#: does not.
_FIXED_LAWS: "dict[type, tuple]" = {}


def register_fixed_law(head, law: tuple) -> None:
    _FIXED_LAWS[head] = tuple(law)


def fixed_law(head) -> "tuple | None":
    return _FIXED_LAWS.get(head)


def fixed_laws() -> "dict[type, tuple]":
    return _FIXED_LAWS


# ---------------------------------------------------------------------------
# Heads held fixed for a PARTIAL derivative
# ---------------------------------------------------------------------------
#: ``head -> reason`` for the heads a derivation pass holds at their value while
#: it takes a partial derivative in ``P``. The implicit-function rule for an
#: affine fixed point ``q = T_P(q)`` needs ``D_P T_P(q)`` AT FIXED ``q``
#: (:mod:`autoeif.fixed_point`): ``q`` does move with ``P``, and holding it is the
#: definition of the partial derivative, not a claim that it is exogenous. So it is
#: neither ``Fixed`` (a statement about the object) nor undeclared: it is recorded
#: as ``held:<name>``, and only for the duration of :func:`holding`.
_HELD: "dict[type, str]" = {}


@contextlib.contextmanager
def holding(heads: "dict[type, str]"):
    """Hold ``heads`` fixed (``head -> reason``) for one partial derivative.

    A held head contributes ``held:<name>`` to provenance and a zero derivative,
    exactly inside this scope. A perturbed atom, a declared ``Fixed`` object or a
    registered ``Nuisance`` cannot be held: the first two already have a
    derivative rule or a declaration, and holding the third would hide one. The
    derivative caches are cleared on the way in and out, as :func:`mode` does,
    because what a cached derivative means depends on what was held.
    """
    from .symbols import all_nuisance_atoms, perturbed_atoms

    for head in heads:
        name = getattr(head, "__name__", str(head))
        if head in perturbed_atoms() or head in _FIXED_ATOMS or head in all_nuisance_atoms():
            raise FixedObjectError(
                f"{name!r} already has a provenance (perturbed atom, Fixed or Nuisance); "
                f"a partial derivative can hold only a head that has none")
    previous = dict(_HELD)
    _clear_caches()
    _HELD.update(heads)
    try:
        yield dict(heads)
    finally:
        _HELD.clear()
        _HELD.update(previous)
        _clear_caches()


# ---------------------------------------------------------------------------
# Recording the assumption a permissive run rests on
# ---------------------------------------------------------------------------
_notes: "list[str] | None" = None


@contextlib.contextmanager
def assumption_scope():
    """Collect the exogeneity assumptions a permissive derivation had to make.

    Scoped for the same reason the density bindings are: an assumption that
    merely accumulated would let one derivation's caveat describe another's
    result, and an assumption attached to the wrong result is worse than none.
    """
    global _notes
    previous = _notes
    collected: "list[str]" = []
    _notes = collected
    try:
        yield collected
    finally:
        _notes = previous


def note_assumption(text: str) -> None:
    if _notes is not None and text not in _notes:
        _notes.append(text)


def undeclared_assumption(name: str) -> str:
    return (
        f"[unverified] {name} was not declared, and its derivative in P was "
        f"taken to be zero. If {name} is a functional of P this is wrong and "
        f"the term it should have contributed is missing; declare it as a "
        f"Nuisance to differentiate it, or as Fixed to assert it is exogenous."
    )


def refuse_undeclared(name: str) -> "UndeclaredProvenance":
    return UndeclaredProvenance(
        f"{name} has no declared provenance, so its derivative in P is not "
        f"known to be zero. Declare it Fixed(...) if it is externally supplied, "
        f"or as a Nuisance / perturbed atom if it is a functional of P. "
        f"(Refused because the provenance mode is {current_mode()!r}.)"
    )


# ---------------------------------------------------------------------------
# The analysis
# ---------------------------------------------------------------------------
def _head_source(head) -> Provenance:
    """The provenance contributed by an applied function's *head* alone."""
    from .symbols import all_nuisance_atoms, perturbed_atoms

    if head in perturbed_atoms():
        return LAW
    meta = _FIXED_ATOMS.get(head)
    if meta is not None:
        return Provenance(frozenset({Source("fixed", meta.name)}))
    if head in all_nuisance_atoms():
        # An un-unfolded nuisance atom stands for a functional of P.
        return LAW
    if head in _HELD:
        # Held for a partial derivative (see `holding`): not exogenous, not unknown.
        return Provenance(frozenset({Source("held", getattr(head, "__name__", str(head)))}))
    if _is_structural(head):
        return EMPTY
    return Provenance(frozenset({Source("unknown", getattr(head, "__name__", str(head)))}))


#: Heads that carry no dependence of their own: they are notation, and their
#: provenance is exactly their arguments'. ``Expectation`` is the interesting
#: one -- it is a *structured* atom the recogniser produces, and whether it
#: varies with P is decided by its body and conditioning, not by the head.
_STRUCTURAL_HEADS = (
    sp.DiracDelta, sp.KroneckerDelta, sp.Heaviside, sp.Abs, sp.Min, sp.Max,
    sp.exp, sp.log, sp.sin, sp.cos, sp.tan, sp.tanh, sp.sinh, sp.cosh,
    sp.sqrt, sp.sign, sp.Piecewise,
)


def _is_structural(head) -> bool:
    from .symbols import Expectation

    if head is Expectation or (isinstance(head, type) and issubclass(head, Expectation)):
        # An Expectation node IS an average against P. Its head alone says so.
        return False
    try:
        if isinstance(head, type) and issubclass(head, _STRUCTURAL_HEADS):
            return True
    except TypeError:  # pragma: no cover - defensive
        pass
    return head in (sp.DiracDelta, sp.Heaviside, sp.KroneckerDelta)


def provenance_of(expr) -> Provenance:
    """Return the set of sources ``expr`` depends on.

    Recursive and total: every node gets a provenance, and a node's provenance
    contains its children's. Symbols and numbers depend on nothing -- an
    observation coordinate is a coordinate, not a functional of the law.
    """
    from .symbols import Expectation

    if not isinstance(expr, sp.Basic):
        return EMPTY
    if isinstance(expr, (sp.Symbol, sp.Number)) or not getattr(expr, "args", None):
        return EMPTY

    out = EMPTY
    if isinstance(expr, Expectation):
        # E[g | ...] averages against P, whatever g is.
        out = out | LAW
    elif isinstance(expr, sp.Function) and not isinstance(expr, sp.Integral):
        out = out | _head_source(type(expr))

    for arg in expr.args:
        if isinstance(arg, sp.Tuple):  # Integral limits
            for piece in arg.args:
                out = out | provenance_of(piece)
        else:
            out = out | provenance_of(arg)
    return out


@dataclass(frozen=True)
class ProvenanceReport:
    """What one expression depends on, and where each dependence came from."""

    root: Provenance
    by_head: Tuple[Tuple[str, str], ...] = ()

    @property
    def varies_with_P(self) -> bool:
        return self.root.varies_with_P

    @property
    def fixed_names(self) -> Tuple[str, ...]:
        return self.root.fixed_names

    @property
    def unknown_names(self) -> Tuple[str, ...]:
        return self.root.unknown_names


def analyse(expr) -> ProvenanceReport:
    """Provenance of ``expr`` plus a per-head table, for reports and tests."""
    root = provenance_of(expr)
    heads: "dict[str, str]" = {}
    if isinstance(expr, sp.Basic):
        for node in sp.preorder_traversal(expr):
            if isinstance(node, sp.Function) and not isinstance(node, sp.Integral):
                head = type(node)
                name = getattr(head, "__name__", str(head))
                src = _head_source(head)
                kinds = sorted({s.kind for s in src.sources}) or ["structural"]
                heads[name] = kinds[0]
    return ProvenanceReport(root=root, by_head=tuple(sorted(heads.items())))


# ---------------------------------------------------------------------------
# The fixed-measure class, read off the dependency structure
# ---------------------------------------------------------------------------
def fixed_measure_integrals(expr, is_continuous: Callable[[sp.Symbol], bool]) -> Tuple[sp.Integral, ...]:
    """Integrals that average a P-dependent integrand against a fixed measure.

    The class, stated without reference to any spelling: an ``Integral`` over a
    *continuous* coordinate ``v`` whose integrand varies with ``P`` but whose
    measure in ``v`` does not come from ``P``. Two ways the second half happens,
    and both are recognised because both are read from the dependency graph:

    * a declared :class:`~autoeif.dsl.Fixed` object supplies the weight in ``v``;
    * nothing supplies a weight in ``v`` at all -- the integral is against
      Lebesgue measure, which is as fixed as a measure gets.

    Why it matters: along the literal point-mass path used to justify the
    point-mass symbolic engine, a point mass at one observation can move the integrand only on
    a null set of *that* fixed measure, so the point-mass derivative need not
    equal the pathwise derivative (Luedtke, Carone & van der Laan 2015, p. 876).
    The returned formula may still be the correct EIF; what this identifies is
    that the engine's own justification does not reach it.

    ``P``-density degree in ``v`` is counted structurally: a perturbed density
    call whose argument involves ``v`` counts one, a product adds, an integer
    power multiplies, and an integral that does not bind ``v`` has the degree of
    its integrand. Net degree zero means P's own measure in ``v`` cancelled out.
    """
    out: "list[sp.Integral]" = []
    if not isinstance(expr, sp.Basic):
        return ()
    for node in sp.preorder_traversal(expr):
        if not isinstance(node, sp.Integral):
            continue
        for limit in node.limits:
            var = limit[0]
            if not isinstance(var, sp.Symbol) or not is_continuous(var):
                continue
            body = node.function
            if not provenance_of(body).varies_with_P:
                continue
            if _density_degree(body, var) != 0:
                continue
            out.append(node)
            break
    return tuple(out)


def _density_degree(expr, var: sp.Symbol) -> int:
    """Net number of perturbed-density factors binding ``var`` in ``expr``."""
    from .symbols import perturbed_atoms

    if not isinstance(expr, sp.Basic):
        return 0
    if isinstance(expr, sp.Mul):
        return sum(_density_degree(a, var) for a in expr.args)
    if isinstance(expr, sp.Pow):
        base, exponent = expr.args
        if exponent.is_Integer:
            return int(exponent) * _density_degree(base, var)
        return 0
    if isinstance(expr, sp.Integral):
        bound = {lim[0] for lim in expr.limits}
        if var in bound:
            return 0
        return _density_degree(expr.function, var)
    if isinstance(expr, sp.Add):
        degrees = {_density_degree(a, var) for a in expr.args}
        return degrees.pop() if len(degrees) == 1 else 0
    if isinstance(expr, sp.Function) and type(expr) in perturbed_atoms():
        return 1 if any(a.has(var) for a in expr.args) else 0
    return 0


def describe_fixed_measure_gap(weights: Iterable[str]) -> str:
    names = ", ".join(sorted(set(weights)))
    where = f" against the fixed weight(s) {names}" if names else " against Lebesgue measure"
    return (
        "[unverified] this functional integrates a P-dependent nuisance" + where +
        ". Along the literal point-mass path used to justify this engine, a "
        "point mass moves the nuisance only on a null set of that fixed "
        "measure, so the point-mass derivative need not equal the pathwise "
        "derivative (Luedtke, Carone & van der Laan 2015, p. 876). The formula "
        "may still be the correct EIF -- it is the JUSTIFICATION that this "
        "engine does not supply here."
    )
