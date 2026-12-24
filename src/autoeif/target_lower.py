"""Lowering of a typed target program into the symbolic compiler's input.

This module differentiates nothing itself. The independent target interpreter
(:mod:`autoeif.target_eval`) must not import this module. References expand
as expressions involving the current law: they are not numerical plug-ins.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

import sympy as sp

from ._pipeline.compiler import lower
from .dsl import RV, E
from .target import (
    Node,
    TargetError,
    TargetProgram,
    component_programs,
    target_shape,
    validate_program,
)


@dataclass(frozen=True)
class LoweredRoot:
    """An equation at a fixed scalar parameter, not an already solved root."""

    name: str
    parameter: sp.Symbol
    equation: sp.Expr
    bracket: tuple[Fraction, Fraction]


@dataclass(frozen=True)
class LoweredTarget:
    """The outer expression with root parameters held fixed and their equations."""

    expression: sp.Expr
    roots: tuple[LoweredRoot, ...] = ()


def _check_arithmetic_budget(program: TargetProgram) -> None:
    """Bound work before constructing any eagerly evaluated SymPy expression.

    Syntax depth alone does not bound repeated exponentiation. Track a
    conservative rational-size bound and polynomial degree through references
    without actually computing powers. This rejects some large
    expressions that could simplify; it is a resource refusal, not a claim
    that the mathematical functional is undefined.
    """
    definitions = dict(program.definitions)
    fixed_laws = {law.name: law for law in program.laws}
    coordinate_bits = max((
        abs(value.numerator).bit_length() + value.denominator.bit_length()
        for law in program.laws for row in law.support for value in row
    ), default=1)
    visits = 0

    def estimate(node: Node, copies: int = 1) -> tuple[int, int]:
        nonlocal visits
        visits += copies
        if visits > 4096:
            raise TargetError("symbolic lowering work budget exceeded")
        if node.op == "const":
            bounds = (max(1, abs(node.value.numerator).bit_length())
                      + node.value.denominator.bit_length(), 0)
        elif node.op in {"coord", "parameter"}:
            bounds = (coordinate_bits, 1)
        elif node.op == "ref":
            bounds = estimate(definitions[node.name], copies)
        elif node.op == "expectation" and node.law != "P":
            law = fixed_laws[node.law]
            weights = tuple(weight for weight in law.probs if weight)
            bits, degree = estimate(node.args[0], copies * len(weights))
            weight_bits = sum(abs(weight.numerator).bit_length()
                              + weight.denominator.bit_length() for weight in weights)
            bounds = (len(weights) * (bits + 1) + weight_bits, degree)
        else:
            children = tuple(estimate(arg, copies) for arg in node.args)
            if node.op == "pow":
                bits, degree = children[0]
                bounds = (max(1, abs(node.power)) * bits,
                          abs(node.power) * degree)
            elif node.op in {"expectation", "conditional_expectation"}:
                bounds = children[0]
            elif node.op in {"add", "sub"}:
                # Addition of unrelated rationals can multiply denominators.
                bounds = (sum(b for b, _ in children) + len(children),
                          max(d for _, d in children))
            else:
                bounds = (sum(b for b, _ in children),
                          sum(d for _, d in children))
        if bounds[0] > 65536 or bounds[1] > 256:
            raise TargetError("symbolic lowering arithmetic budget exceeded")
        return bounds

    estimate(program.body)


def lower_target(
    program: TargetProgram, observation: Sequence[str], *,
    discrete_coordinates: Sequence[str] = (),
) -> sp.Expr:
    """Lower a target program without roots to one scalar SymPy expression.

    A root cannot silently become a fixed parameter through this API: its
    equations must reach the implicit-function adapter as well.
    """
    result = lower_target_with_roots(
        program, observation, discrete_coordinates=discrete_coordinates)
    if result.roots:
        raise TargetError("root targets require lower_target_with_roots and implicit derivation")
    return result.expression


def lower_target_with_roots(
    program: TargetProgram, observation: Sequence[str], *,
    discrete_coordinates: Sequence[str] = (),
) -> LoweredTarget:
    """Lower outer arithmetic and root equations through one lexical visitor.

    The caller owns registry reset, provenance mode and subsequent derivation.
    This lowering uses the compiler's real-coordinate symbolic representation;
    finite-law numerical corroboration does not certify an arbitrary continuous
    model or an interchange-of-limits assumption. Scalar-valued matrix syntax
    is normalized to the scalar grammar; matrix outputs must be split
    explicitly by the caller, which retains the original target for binding.
    """
    validate_program(program, observation)
    shape = target_shape(program)
    if shape:
        raise TargetError(
            f"scalar-only lowering cannot lower matrix target output {shape}; "
            "use component_programs(program, reserved_names=observation) and lower "
            "each row-major scalar component, retaining the original target")
    components = component_programs(program, reserved_names=observation)
    if len(components) != 1:
        raise TargetError("scalar-only lowering requires exactly one scalar component")
    scalar_program = components[0]
    if scalar_program is not program:
        validate_program(scalar_program, observation)
    program = scalar_program
    _check_arithmetic_budget(program)
    discrete = frozenset(discrete_coordinates)
    if not discrete.issubset(observation):
        raise TargetError("discrete coordinates must belong to the observation")
    rvs = {name: RV(name, continuous=name not in discrete) for name in observation}
    symbols = {name: rv.symbol() for name, rv in rvs.items()}
    definitions = dict(program.definitions)
    fixed_laws = {law.name: law for law in program.laws}
    roots: dict[str, LoweredRoot] = {}

    def visit(node: Node, scope: dict[str, sp.Expr],
              parameters: dict[str, sp.Symbol]) -> sp.Expr:
        if node.op == "const":
            return sp.Rational(node.value.numerator, node.value.denominator)
        if node.op == "coord":
            return scope[node.name]
        if node.op == "parameter":
            if node.name not in parameters:
                raise TargetError(f"root parameter {node.name!r} has no lexical binder")
            return parameters[node.name]
        if node.op == "ref":
            return visit(definitions[node.name], scope, parameters)
        if node.op == "root":
            if node.name not in roots:
                parameter = sp.Symbol(node.name, real=True)
                # Validation requires a scalar equation and forbids nested
                # roots. Its internal P and fixed-law redraws still use the same visitor;
                # parameter scope is separate from observation-coordinate scope.
                equation = visit(node.args[0], scope, {node.name: parameter})
                roots[node.name] = LoweredRoot(
                    node.name, parameter, equation, (node.bracket[0], node.bracket[1]))
            return roots[node.name].parameter
        if node.op == "expectation":
            if node.law == "P":
                # A current-law marginal redraw rebinds only its own variables;
                # it must not inherit an outer fixed atom with the same name.
                inner_scope = {**scope, **{name: symbols[name] for name in node.over}}
                return lower(E(visit(node.args[0], inner_scope, parameters),
                               over=tuple(rvs[n] for n in node.over)))
            law = fixed_laws[node.law]
            positions = {name: index for index, name in enumerate(law.coords)}
            terms = []
            for row, weight in zip(law.support, law.probs):
                if not weight:
                    continue
                inner_scope = dict(scope)
                for name in node.over:
                    value = row[positions[name]]
                    inner_scope[name] = sp.Rational(value.numerator, value.denominator)
                terms.append(sp.Rational(weight.numerator, weight.denominator)
                             * visit(node.args[0], inner_scope, parameters))
            return sp.Add(*terms)
        if node.op == "conditional_expectation":
            fixed = tuple(name for name in node.given if scope[name] != symbols[name])
            if any(name not in discrete for name in fixed):
                raise TargetError(
                    "fixed-atom conditional evaluation requires an explicit discrete "
                    "coordinate declaration; finite numerical laws do not supply it"
                )
            if len(fixed) > 1:
                raise TargetError(
                    "conditioning on more than one fixed coordinate is not supported"
                )
            conditions = tuple(sp.Eq(symbols[name], scope[name]) if name in fixed
                               else symbols[name] for name in node.given)
            # The conditional body redraws the entire observation from P. Its
            # conditioning values alone come from the enclosing lexical scope.
            return lower(E(visit(node.args[0], symbols, parameters), given=conditions))
        args = tuple(visit(arg, scope, parameters) for arg in node.args)
        if node.op == "add":
            return sp.Add(*args)
        if node.op == "sub":
            return args[0] - args[1]
        if node.op == "mul":
            return sp.Mul(*args)
        if node.op == "div":
            return args[0] / args[1]
        if node.op == "pow":
            return args[0] ** node.power
        raise TargetError(f"no symbolic lowering for target operator {node.op!r}")

    expression = visit(program.body, symbols, {})
    return LoweredTarget(expression, tuple(roots.values()))
