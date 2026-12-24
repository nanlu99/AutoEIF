"""Optional statistical names discovered from a typed expression target.

The checked raw candidate is an input, never replaced in its verification
record.  This module supplies presentation definitions and applies only the
structural nuisance refolder to a separate display expression.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Mapping, Sequence, cast

import sympy as sp

from ._pipeline.refolder import name_expectation_atoms, refold
from .density_binding import PARTIAL_MARGINAL, RV_MARGINAL, DensityBinding
from .dsl import E, Expectation, Nuisance, Prob
from .symbols import JOINT_DENSITY, same_head
from .target import FixedLaw, Node, TargetProgram, validate_program


@dataclass(frozen=True)
class StatisticalDefinition:
    """A complete typed meaning for one generated display symbol."""

    name: str
    kind: str
    law: str
    given: tuple[str, ...]
    fixed: tuple[tuple[str, Fraction], ...]
    free_args: tuple[str, ...]
    body: Node | None
    fixed_laws: tuple[FixedLaw, ...]
    depends_on_p: bool
    semantic_sha256: str
    source_scopes: tuple[str, ...]

    def to_dict(self) -> dict:
        """Full inert definition; no string is evaluated during naming."""
        definition: dict = {
            "op": self.kind, "law": self.law, "given": list(self.given),
            "fixed": {name: str(value) for name, value in self.fixed},
            "free_args": list(self.free_args),
            "body": None if self.body is None else self.body.to_dict(),
            "fixed_laws": {law.name: law.to_dict() for law in self.fixed_laws},
            "depends_on_p": self.depends_on_p,
        }
        return {"name": self.name, "semantic_sha256": self.semantic_sha256,
                "definition": definition, "source_scopes": list(self.source_scopes)}


@dataclass(frozen=True)
class NamingResult:
    """Presentation only: no numerical, derivative or certificate assertion."""

    expression: sp.Expr
    used: tuple[StatisticalDefinition, ...]
    status: str
    reason: str = ""


@dataclass(frozen=True)
class _Pattern:
    """Read-only subset of Nuisance consumed by the structural refolder."""

    name: str
    expr: object
    params: tuple = ()


def _validated_marginal(
    bindings: Mapping[str, DensityBinding], coordinates: tuple[str, ...],
    observation: tuple[str, ...], discrete: frozenset[str],
) -> DensityBinding | None:
    """Find an alias whose recorded meaning is this P-joint marginal.

    Reconstruct the defining integral from the declared ordered observation;
    serialized definition text is compared, never interpreted as code.
    """
    integrated = tuple(name for name in observation if name not in coordinates)
    expected_modality = tuple("discrete" if name in discrete else "continuous"
                              for name in coordinates)
    role = RV_MARGINAL if len(coordinates) == 1 else PARTIAL_MARGINAL
    symbols = {name: sp.Symbol(name, real=True) for name in observation}
    definition = sp.Integral(
        JOINT_DENSITY(*(symbols[name] for name in observation)),
        *((symbols[name], -sp.oo, sp.oo) for name in integrated),
    )
    matches = [binding for key, binding in bindings.items()
               if isinstance(binding, DensityBinding) and key == binding.name
               and binding.coordinates == coordinates
               and binding.integrated_out == integrated
               and binding.modality == expected_modality
               and binding.role == role
               and binding.base == JOINT_DENSITY.__name__
               and binding.perturbed is True
               and binding.definition_srepr == sp.srepr(definition)]
    return matches[0] if len(matches) == 1 else None


def _fold_bound_event_ratios(
    expression: sp.Expr, definitions: Sequence[StatisticalDefinition],
    observation: tuple[str, ...], discrete: frozenset[str],
    bindings: Mapping[str, DensityBinding],
) -> sp.Expr:
    """Display-fold an exact conditional event ratio, never a lone marginal.

    Each side must come from the same recorded P joint, with the identical
    given arguments at the same bare or observation-star scope. The quotient
    already carries its nonzero-denominator obligation; this step introduces
    no support or positivity claim of its own.
    """
    ratios = []
    for definition in definitions:
        if (definition.kind != "event_probability" or definition.law != "P"
                or len(definition.fixed) != 1
                or definition.fixed[0][0] not in discrete
                or not definition.given):
            continue
        event_name, value = definition.fixed[0]
        given = tuple(definition.given)
        if (event_name in given or len(set(given)) != len(given)
                or event_name not in observation or
                any(name not in observation for name in given)):
            continue
        numerator_coords = tuple(name for name in observation
                                 if name in given or name == event_name)
        denominator_coords = tuple(name for name in observation if name in given)
        numerator_binding = _validated_marginal(
            bindings, numerator_coords, observation, discrete)
        denominator_binding = _validated_marginal(
            bindings, denominator_coords, observation, discrete)
        if numerator_binding is None or denominator_binding is None:
            continue
        level = sp.Rational(value.numerator, value.denominator)
        for suffix in ("", "_star"):
            values = {name: sp.Symbol(name + suffix, real=True) for name in given}
            numerator = sp.Function(numerator_binding.name)(
                *(level if name == event_name else values[name]
                  for name in numerator_coords))
            denominator = sp.Function(denominator_binding.name)(
                *(values[name] for name in denominator_coords))
            named = sp.Function(definition.name)(*(values[name] for name in given))
            ratios.append((numerator, denominator, named))

    if not ratios:
        return expression

    def walk(node: sp.Basic) -> sp.Basic:
        if not node.args:
            return node
        # Integral limits are binders, not expression sites. Recurse into the
        # body only, so a bare coordinate remains local to its original scope.
        if isinstance(node, sp.Integral):
            body = walk(node.function)
            return node if body == node.function else sp.Integral(body, *node.limits)
        children = tuple(walk(child) if isinstance(child, sp.Basic) else child
                         for child in node.args)
        rebuilt = node if children == node.args else node.func(*children)
        if not isinstance(rebuilt, sp.Mul):
            return rebuilt
        factors = list(rebuilt.args)
        for numerator, denominator, named in ratios:
            for first, second, replacement in (
                (numerator, sp.Pow(denominator, -1), named),
                (denominator, sp.Pow(numerator, -1), sp.Pow(named, -1)),
            ):
                first_index = next((i for i, factor in enumerate(factors)
                                    if isinstance(factor, sp.Function)
                                    and same_head(factor.func, first.func)
                                    and factor.args == first.args), None)
                second_index = next((i for i, factor in enumerate(factors)
                                     if factor == second and i != first_index), None)
                if first_index is None or second_index is None:
                    continue
                factors = [factor for i, factor in enumerate(factors)
                           if i not in {first_index, second_index}]
                factors.append(replacement)
                break
        return sp.Mul(*factors)

    return cast(sp.Expr, walk(expression))


def _expanded(node: Node, definitions: dict[str, Node]) -> Node:
    if node.op == "ref":
        return _expanded(definitions[node.name], definitions)
    if not node.args:
        return node
    return replace(node, args=tuple(_expanded(arg, definitions) for arg in node.args))


def _used_laws(node: Node, laws: tuple[FixedLaw, ...]) -> tuple[FixedLaw, ...]:
    names: set[str] = set()
    stack = [node]
    while stack:
        current = stack.pop()
        if current.op == "expectation" and current.law != "P":
            names.add(current.law)
        stack.extend(current.args)
    return tuple(law for law in laws if law.name in names)


def _has_scalar_binder(node: Node) -> bool:
    stack = [node]
    while stack:
        current = stack.pop()
        if current.op in {"parameter", "root"}:
            return True
        stack.extend(current.args)
    return False


def _semantic_payload(kind: str, given: tuple[str, ...],
                      fixed: tuple[tuple[str, Fraction], ...], body: Node | None,
                      laws: tuple[FixedLaw, ...]) -> dict:
    return {
        "op": kind, "law": "P", "given": list(given),
        "fixed": [[name, str(value)] for name, value in fixed],
        "body": None if body is None else body.to_dict(),
        "fixed_laws": {law.name: law.to_dict() for law in laws},
    }


def discover_statistical_definitions(
    program: TargetProgram, observation: Sequence[str], *,
    discrete_coordinates: Sequence[str] = (), reserved_names: Sequence[str] = (),
) -> tuple[StatisticalDefinition, ...]:
    """Discover P-conditional means and justified discrete event probabilities.

    Fixed finite expectations visit each positive-weight support row. Their
    coordinate substitutions are recorded as event levels only when the
    conditional itself conditions on that coordinate. Refs are expanded from
    the validated target graph; no formula or scientific-case name is guessed.
    """
    validate_program(program, observation)
    definitions = dict(program.definitions)
    laws = {law.name: law for law in program.laws}
    discrete = frozenset(discrete_coordinates)
    if not discrete.issubset(observation):
        raise ValueError("discrete naming coordinates must belong to the observation")
    occupied = set(observation) | set(definitions) | set(laws) | set(reserved_names)
    occupied.add("P")
    records: dict[str, tuple[dict, Node | None, tuple[FixedLaw, ...],
                             tuple[str, ...], bool, set[str]]] = {}

    def capture(kind: str, conditional: Node, fixed: tuple[tuple[str, Fraction], ...],
                scope: str) -> None:
        body = _expanded(conditional.args[0], definitions) if kind == "conditional_mean" else None
        used_laws = _used_laws(body, program.laws) if body is not None else ()
        given = (conditional.given if kind == "conditional_mean" else
                 tuple(name for name in conditional.given if name not in dict(fixed)))
        free = tuple(name for name in given if name not in dict(fixed))
        # Parameter-indexed families need the parameterised matcher, which
        # this display pass does not run; they are left as raw expressions.
        if body is not None and _has_scalar_binder(body):
            return
        payload = _semantic_payload(kind, given, fixed, body, used_laws)
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        if canonical in records:
            records[canonical][-1].add(scope)
        else:
            records[canonical] = (payload, body, used_laws, free, True, {scope})

    def walk(node: Node, bindings: dict[str, Fraction], scope: str) -> None:
        if node.op == "ref":
            walk(definitions[node.name], bindings, f"{scope}/ref:{node.name}")
            return
        if node.op == "expectation":
            if node.law == "P":
                inner = {key: value for key, value in bindings.items() if key not in node.over}
                walk(node.args[0], inner, f"{scope}/P:{','.join(node.over)}")
            else:
                law = laws[node.law]
                indexes = {name: index for index, name in enumerate(law.coords)}
                for index, (row, weight) in enumerate(zip(law.support, law.probs)):
                    if weight:
                        inner = dict(bindings)
                        inner.update({name: row[indexes[name]] for name in node.over})
                        walk(node.args[0], inner, f"{scope}/{law.name}:{index}")
            return
        if node.op == "conditional_expectation":
            fixed = tuple((name, bindings[name]) for name in node.given if name in bindings)
            capture("conditional_mean", node, fixed, scope)
            if len(fixed) == 1 and fixed[0][0] in discrete:
                capture("event_probability", node, fixed, scope)
            # A P-conditional redraw gives its body a fresh observation scope.
            walk(node.args[0], {}, f"{scope}/conditional-body")
            return
        for child in node.args:
            walk(child, bindings, scope)

    for name, node in program.definitions:
        walk(node, {}, f"definition:{name}")
    walk(program.body, {}, "body")

    output = []
    for canonical, record in sorted(records.items()):
        payload, body, used_laws, free, depends_on_p, scopes = record
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        # The refolder strips underscores from Function names. Use its
        # already-safe alphabet so the emitted head equals the declared name.
        prefix = "autocm" if payload["op"] == "conditional_mean" else "autoep"
        width = 16
        name = prefix + digest[:width]
        while name in occupied:
            width += 4
            name = (prefix + digest[:width] if width <= len(digest)
                    else prefix + digest + f"x{width}")
        occupied.add(name)
        fixed = tuple((item[0], Fraction(item[1])) for item in payload["fixed"])
        output.append(StatisticalDefinition(
            name, payload["op"], "P", tuple(payload["given"]), fixed, free,
            body, used_laws, depends_on_p, digest, tuple(sorted(scopes))))
    return tuple(output)


def name_statistical_quantities(
    expression: sp.Expr, definitions: Sequence[StatisticalDefinition],
    observation: Sequence[str], *, discrete_coordinates: Sequence[str] = (),
    density_bindings: Mapping[str, DensityBinding] | None = None,
) -> NamingResult:
    """Apply the exact structural matchers to a separate display copy.

    Failure or a missing match returns the original raw expression. The caller
    must retain its original checked hash and treat this output as presentation.
    """
    original_names = {type(node).__name__ for node in sp.preorder_traversal(expression)
                      if isinstance(node, sp.Function)}
    declared = frozenset(observation)
    discrete = frozenset(discrete_coordinates)
    if any((not set(definition.given).issubset(declared)
            or not set(name for name, _ in definition.fixed).issubset(declared))
           for definition in definitions):
        return NamingResult(expression, (), "REFOLDING_INCOMPLETE",
                            "generated definition refers to an undeclared coordinate")
    if any(definition.name in original_names for definition in definitions):
        return NamingResult(expression, (), "REFOLDING_INCOMPLETE",
                            "generated symbol collides with an existing function head")
    patterns: list[_Pattern] = []
    try:
        for definition in definitions:
            if definition.kind == "conditional_mean":
                if definition.body is None:
                    continue
                # The target lowerer accepts scalar final targets,
                # whereas a conditional body's free coordinate is not scalar.
                # Conditional bodies are matched with the DSL's exact
                # coordinate-body matcher; richer bodies remain raw expressions.
                if definition.body.op != "coord":
                    continue
                fixed = dict(definition.fixed)
                conditions = tuple(
                    sp.Eq(sp.Symbol(name, real=True),
                          sp.Rational(fixed[name].numerator, fixed[name].denominator))
                    if name in fixed else sp.Symbol(name, real=True)
                    for name in definition.given)
                patterns.append(_Pattern(
                    definition.name,
                    E(sp.Symbol(definition.body.name, real=True), given=conditions)))
            elif (definition.kind == "event_probability" and len(definition.fixed) == 1
                  and definition.fixed[0][0] in discrete):
                event_name, value = definition.fixed[0]
                event = sp.Eq(sp.Symbol(event_name, real=True),
                              sp.Rational(value.numerator, value.denominator))
                given = tuple(sp.Symbol(name, real=True) for name in definition.given)
                patterns.append(_Pattern(definition.name, Prob(event, given=given)))
        # An expectation numerator may contain the event denominator. Name the
        # whole conditional mean first, then the reusable probability factor.
        patterns.sort(key=lambda item: 0 if isinstance(item.expr, Expectation) else 1)
        named = refold(expression, cast(Sequence[Nuisance], patterns))
        named = name_expectation_atoms(named, cast(Sequence[Nuisance], patterns))
        if density_bindings:
            named = _fold_bound_event_ratios(
                named, definitions, tuple(observation), discrete, density_bindings)
    except Exception as exc:  # presentation is optional; checked raw output survives
        return NamingResult(expression, (), "REFOLDING_INCOMPLETE",
                            f"optional naming could not match: {type(exc).__name__}: {exc}")
    used_names = {type(node).__name__ for node in sp.preorder_traversal(named)
                  if isinstance(node, sp.Function)} - original_names
    used = tuple(definition for definition in definitions if definition.name in used_names)
    if not used:
        return NamingResult(expression, (), "REFOLDING_INCOMPLETE",
                            "no generated definition matched the raw expression")
    return NamingResult(named, used, "NAMED")
