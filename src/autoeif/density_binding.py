"""What a generated density head *means*, recorded where it is created.

Why
---
``ir.from_sympy`` refuses a function it has no form for: an unknown head must
not be certified. A density atom the pipeline synthesises for
itself (e.g. ``f_X_R``) therefore needs its meaning recorded.

Adding such names to ``nuisance_names`` would clear the refusal without
establishing anything. ``f_X_R`` is not "some nuisance called f_X_R": it is the
joint density of ``(X, R)`` in that coordinate order, obtained by integrating
the joint density over ``Y``, moving with ``P``, against Lebesgue measure in
``X`` and counting measure in ``R``. A proof that quantifies over the reference
measure, the coordinate order or the selection level needs all of that, and
none of it can be recovered from the string ``"f_X_R"``.

So each alias is recorded **at the transformation that introduces it**, where
the defining integral, the integrated-out coordinates and the perturbed/fixed
role are all still in hand. Downstream consumers receive a table, not a
whitelist, and a name with no entry stays unsupported.

Scope
-----
A binding says what the alias denotes. It does not say the density exists, is
finite, is bounded away from zero, or dominates anything -- those are
obligations recorded elsewhere and discharged by a proof, not by this table.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from typing import Iterable, Mapping

import sympy as sp

#: role tags
PARTIAL_MARGINAL = "partial_marginal_of_joint"
RV_MARGINAL = "rv_marginal_of_joint"
JOINT = "joint_density"


@dataclass(frozen=True)
class DensityBinding:
    """The definition of one generated density head.

    ``definition_srepr`` is the ``srepr`` of the integral this alias replaced,
    so the claim "``f_X_R(x, 1)`` is ``∫ f(x, 1, y) dy``" can be checked rather
    than believed. It is serialised text and is never evaluated.
    """

    name: str                        # "f_X_R"
    coordinates: tuple               # ("X", "R") -- canonical RV registration order
    modality: tuple                  # ("continuous", "discrete"), aligned to coordinates
    integrated_out: tuple            # ("Y",)
    role: str                        # PARTIAL_MARGINAL | RV_MARGINAL | JOINT
    base: str                        # the density it was marginalised from
    perturbed: bool                  # does it move with P under the submodel?
    definition_srepr: str            # srepr of the defining integral
    definition_str: str              # readable form of the same

    def reference_measure(self) -> tuple:
        """Per-coordinate dominating measure, in coordinate order."""
        return tuple("Lebesgue" if m == "continuous" else "counting"
                     for m in self.modality)

    def to_json(self) -> dict:
        out = asdict(self)
        out["coordinates"] = list(self.coordinates)
        out["modality"] = list(self.modality)
        out["integrated_out"] = list(self.integrated_out)
        out["reference_measure"] = list(self.reference_measure())
        return out

    def digest(self) -> str:
        return hashlib.sha256(
            json.dumps(self.to_json(), sort_keys=True).encode()
        ).hexdigest()


def seal(bindings) -> dict:
    """A sealed table: every binding plus one digest over all of them.

    "Sealed" means a consumer can show the table it proved against is the table
    the derivation produced. It is not a signature and proves nothing about the
    mathematics.
    """
    ordered = sorted(bindings.values(), key=lambda b: b.name)
    table = {b.name: b.to_json() for b in ordered}
    combined = hashlib.sha256(
        json.dumps([b.digest() for b in ordered], sort_keys=True).encode()
    ).hexdigest()
    return {"bindings": table, "table_sha256": combined}


#: Bindings for the derivation currently in progress, or ``None`` outside one.
#:
#: Scoped for the same reason obligations are: a table that merely accumulated
#: would let one derivation's aliases authorise another derivation's atoms.
_ACTIVE: "dict | None" = None


@contextlib.contextmanager
def binding_scope():
    """Collect the density bindings recorded while this context is active."""
    global _ACTIVE
    previous = _ACTIVE
    _ACTIVE = {}
    try:
        yield _ACTIVE
    finally:
        _ACTIVE = previous


def active_bindings() -> dict:
    """The bindings recorded so far in the enclosing scope (possibly empty)."""
    return dict(_ACTIVE) if _ACTIVE is not None else {}


def _modality_of(rv_symbol) -> str:
    from .symbols import is_continuous
    try:
        return "continuous" if is_continuous(rv_symbol) else "discrete"
    except Exception:
        return "unknown"


def record(name, *, coordinates, integrated_out, role, base, perturbed,
           definition) -> None:
    """Record what ``name`` denotes, if a derivation is collecting bindings.

    ``coordinates``/``integrated_out`` are RV *symbols*; modality is read from
    the registry so a coordinate declared discrete cannot be recorded as
    continuous by a caller that happened to know only its name.
    """
    if _ACTIVE is None:
        return
    binding = DensityBinding(
        name=name,
        coordinates=tuple(s.name for s in coordinates),
        modality=tuple(_modality_of(s) for s in coordinates),
        integrated_out=tuple(s.name for s in integrated_out),
        role=role,
        base=base,
        perturbed=bool(perturbed),
        definition_srepr=sp.srepr(definition),
        definition_str=str(definition),
    )
    existing = _ACTIVE.get(name)
    if existing is not None and existing != binding:
        # The same head with two meanings in one derivation would make any
        # proof about it ambiguous. Refuse rather than keep the last writer.
        raise ValueError(
            f"density head {name!r} was bound twice with different meanings in "
            f"one derivation:\n  {existing.definition_str}\n  "
            f"{binding.definition_str}"
        )
    _ACTIVE[name] = binding


@dataclass(frozen=True)
class RawDefinition:
    """An actual lowered typed definition, with explicit positional arguments.

    Conversion binds argument IR nodes lexically; it does not substitute their
    symbols into this body. Serialized definition text is diagnostic only.
    """

    head: type
    arguments: tuple
    body: sp.Expr


@dataclass(frozen=True)
class RawContext:
    """Creation-time semantics for raw compiler output, never a name whitelist.

    Actual symbol/head identities are used only during conversion. The resulting
    IR carries its own typed declarations and replays without the symbol registry.
    """

    coordinates: tuple  # (symbol, coordinate name, reference measure)
    observations: tuple  # (star symbol, coordinate name)
    densities: tuple  # (function head, DensityBinding)
    finite_domains: tuple = ()  # optional (coordinate, tuple[Fraction, ...]) declarations
    definitions: tuple = ()  # RawDefinition, from actual typed nuisance declarations
    expectation_definitions: tuple = ()  # (structured Expectation atom, lowered body)

    def to_json(self) -> dict:
        """Report the captured declarations; executable binding lives in raw IR."""
        return {
            "version": 1,
            "coordinates": [{"binding": f"coordinate{index}", "coordinate": name,
                             "reference_measure": measure}
                            for index, (_, name, measure) in enumerate(self.coordinates)],
            "held_observations": [name for _, name in self.observations],
            "density_bindings": {binding.name: binding.to_json()
                                 for _, binding in self.densities},
            "finite_domains": {name: [str(value) for value in values]
                               for name, values in self.finite_domains},
            **({"definitions": [{"name": d.head.__name__,
                                 "arguments": [str(a) for a in d.arguments],
                                 "definition_srepr": sp.srepr(d.body)}
                                for d in self.definitions]}
               if self.definitions else {}),
            **({"expectation_definitions": [
                {"atom_srepr": sp.srepr(atom), "definition_srepr": sp.srepr(body)}
                for atom, body in self.expectation_definitions]}
               if self.expectation_definitions else {}),
        }


_RAW_ACTIVE: "dict | None" = None


@contextlib.contextmanager
def raw_binding_scope():
    """Capture raw semantics; nested target/derive calls share this collector."""
    global _RAW_ACTIVE
    previous = _RAW_ACTIVE
    if previous is None:
        _RAW_ACTIVE = {"coordinates": {}, "observations": {}, "densities": {}}
    try:
        record_raw_registry()
        yield
    finally:
        _RAW_ACTIVE = previous


def record_raw_registry() -> None:
    """Record the joint density where its ordered coordinates are in hand."""
    if _RAW_ACTIVE is None:
        return
    from .symbols import JOINT_DENSITY, MARGINAL_DENSITY, all_rvs, get_star

    rvs = tuple(all_rvs())
    if not rvs:
        return
    modalities = tuple(_modality_of(rv) for rv in rvs)
    for rv, modality in zip(rvs, modalities):
        measure = {"continuous": "Lebesgue", "discrete": "counting"}.get(modality)
        if measure is None:
            raise ValueError(f"raw coordinate {rv} has no declared reference measure")
        _RAW_ACTIVE["coordinates"][rv] = (rv.name, measure)
        _RAW_ACTIVE["observations"][get_star(rv)] = rv.name
    definition = JOINT_DENSITY(*rvs)
    joint = DensityBinding(
        name=JOINT_DENSITY.__name__, coordinates=tuple(rv.name for rv in rvs),
        modality=modalities, integrated_out=(), role=JOINT, base=JOINT_DENSITY.__name__,
        perturbed=True, definition_srepr=sp.srepr(definition), definition_str=str(definition))
    existing = _RAW_ACTIVE["densities"].get(JOINT_DENSITY)
    if existing is not None and existing != joint:
        raise ValueError("raw joint coordinate declaration changed during lowering")
    _RAW_ACTIVE["densities"][JOINT_DENSITY] = joint
    for index, rv in enumerate(rvs):
        head = MARGINAL_DENSITY[rv]
        integrated = tuple(other for other in rvs if other != rv)
        marginal = (sp.Integral(definition, *((v, -sp.oo, sp.oo) for v in integrated))
                    if integrated else definition)
        _RAW_ACTIVE["densities"][head] = DensityBinding(
            name=head.__name__, coordinates=(rv.name,), modality=(modalities[index],),
            integrated_out=tuple(v.name for v in integrated), role=RV_MARGINAL,
            base=joint.name, perturbed=True, definition_srepr=sp.srepr(marginal),
            definition_str=str(marginal))


def record_raw_alias(original, replacement) -> None:
    """Carry coordinate meaning through an actual compiler alpha-renaming."""
    if _RAW_ACTIVE is None:
        return
    meaning = _RAW_ACTIVE["coordinates"].get(original)
    if meaning is None:
        raise ValueError(f"alpha-renamed raw coordinate {original} has no declaration")
    _RAW_ACTIVE["coordinates"][replacement] = meaning


def raw_context() -> RawContext:
    """Freeze the current collector; absence never authorizes names."""
    if _RAW_ACTIVE is None:
        raise ValueError("raw semantics require an active derivation binding scope")
    return RawContext(
        tuple((symbol, *meaning) for symbol, meaning in _RAW_ACTIVE["coordinates"].items()),
        tuple(_RAW_ACTIVE["observations"].items()),
        tuple(_RAW_ACTIVE["densities"].items()))


def capture_raw_definitions(context: RawContext, *, nuisances: Iterable = (),
                            density_bindings: Mapping[str, DensityBinding] | None = None,
                            expressions: Iterable[sp.Expr] = ()) -> RawContext:
    """Capture partial-form meanings while their actual source registry exists.

    Reuse the refolder's *definition-lowering* helper, never its cosmetic
    rewrites. Joint/marginal aliases retain DensityBinding. Only typed
    Expectation atoms are lowered, not functions with a coincident display name.
    The resulting IR is expanded and needs neither compiler nor registry to replay.
    """
    from ._pipeline.compiler import lower
    from ._pipeline.refolder import _lowered_for_nuisance, _safe_funcname
    from .dsl import Expectation as DSLExpectation
    from .dsl import Nuisance
    from .ir import Const, RawDensity
    from .symbols import Expectation, Held

    current = raw_context()  # also requires the creation-time collector
    if (current.observations != context.observations
            or tuple(b for _, b in current.densities if b.role == JOINT)
            != tuple(b for _, b in context.densities if b.role == JOINT)):
        raise ValueError("raw definition capture requires its original source coordinate binding")
    definitions = {d.head: d for d in context.definitions}
    for nuisance in nuisances:
        if not isinstance(nuisance, Nuisance):
            raise TypeError("raw definitions require typed Nuisance declarations")
        body, formal_coordinates = _lowered_for_nuisance(nuisance)
        parameters = tuple(nuisance.params)
        arguments = parameters + tuple(c for c in formal_coordinates if c not in parameters)
        if len(set(arguments)) != len(arguments):
            raise ValueError("duplicate raw definition arguments")
        # The cosmetic refolder uses this explicitly associated display head.
        # This is a name mapping of a supplied definition, never name inference.
        for head in (nuisance._atom_func, sp.Function(_safe_funcname(nuisance.name))):
            definition = RawDefinition(head, arguments, body)
            if head in definitions and definitions[head] != definition:
                raise ValueError("conflicting raw definition for the same head")
            definitions[head] = definition

    atoms = dict(context.expectation_definitions)
    rvs = {s for s, _, _ in current.coordinates}
    for expression in expressions:
        for atom in sorted(expression.atoms(Expectation), key=sp.default_sort_key):
            if any(isinstance(c, Held) for c in atom.args[1:]):
                raise ValueError("partial raw encoding does not expand Held expectation atoms")
            for condition in atom.args[1:]:
                if condition not in rvs and not (
                        isinstance(condition, sp.Equality) and condition.lhs in rvs):
                    raise ValueError("partial expectation conditioning has no supported coordinate binding")
            atoms[atom] = lower(DSLExpectation(atom.args[0], given=tuple(atom.args[1:])))

    captured = raw_context()  # lowering can introduce registered lexical aliases
    coordinates = dict((s, (name, measure)) for s, name, measure in context.coordinates)
    for symbol, name, measure in captured.coordinates:
        if symbol in coordinates and coordinates[symbol] != (name, measure):
            raise ValueError("conflicting raw coordinate binding during definition capture")
        coordinates[symbol] = (name, measure)
    densities = dict(context.densities)
    for head, binding in captured.densities:
        if head in densities and densities[head] != binding:
            raise ValueError("conflicting raw density binding during definition capture")
        densities[head] = binding
    sources = [b for b in densities.values() if b.role == JOINT]
    if len(sources) != 1:
        raise ValueError("raw definitions require a unique source joint binding")
    for name, binding in (density_bindings or {}).items():
        if name != binding.name:
            raise ValueError("raw density alias disagrees with its binding")
        # RawDensity's complete ordered-coordinate/modality/source check.
        RawDensity(binding, sources[0], tuple(Const(Fraction(0)) for _ in binding.coordinates))
        head = sp.Function(name)
        if head in densities and densities[head] != binding:
            raise ValueError("conflicting raw alias binding")
        densities[head] = binding
    if set(definitions) & set(densities):
        raise ValueError("a raw head cannot denote both a density and a statistical definition")
    return replace(context,
                   coordinates=tuple((s, *meaning) for s, meaning in coordinates.items()),
                   densities=tuple(densities.items()), definitions=tuple(definitions.values()),
                   expectation_definitions=tuple(atoms.items()))
