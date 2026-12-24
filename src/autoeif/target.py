"""Bounded arithmetic and conditional target syntax for the general frontend.

This module parses data, never executable mathematical text. Expectations use
the marginal law of their explicit ``over`` coordinates, holding other bindings
fixed. Conditional expectations instead rebind their complete observation body
under P conditional on the explicit ``given`` coordinates at their current
values. Definitions are reusable syntax at the current law, not cached values.
Explicit fixed finite laws may instead supply a marginal averaging measure;
they remain held fixed while conditional bodies still use current P. Scalar
roots bind a lexical parameter in a polynomial scalar equation; their bracket
selects a unique simple interior root, checked separately at each law by the
evaluator. Event conditioning, external distributions and roots nested inside
equations are unsupported. Syntax acceptance is not a proof and
supplies no positivity assumption or claim of root regularity.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

__all__ = [
    "Node", "FixedLaw", "TargetProgram", "TargetError", "DependencyAnalysis",
    "parse_program", "validate_program", "node_dependencies",
    "target_shape", "component_programs", "SolveScope", "SolveRequirement", "solve_requirements",
]

MAX_NODES = 256
MAX_DEPTH = 32
MAX_EXPANDED_NODES = 4096
MAX_RATIONAL_DIGITS = 128
MAX_POWER = 8
MAX_JSON_LENGTH = 131072
MAX_FIXED_ROWS = 256
MAX_ROOT_DEGREE = 8
MAX_MATRIX_AXIS = 4
MAX_MATRIX_COMPONENTS = 16
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}\Z")
_RATIONAL = re.compile(r"[+-]?[0-9]+(?:/[+-]?[0-9]+)?\Z")
_OPS = frozenset({"const", "coord", "ref", "add", "sub", "mul", "div",
                  "pow", "expectation", "conditional_expectation", "root", "parameter",
                  "stack", "transpose", "outer", "matmul", "trace", "linear_solve"})
_MATRIX_OPS = frozenset({"stack", "transpose", "outer", "matmul", "trace", "linear_solve"})


class TargetError(ValueError):
    """A malformed, oversized or unsupported target program."""


def _name(value: Any, where: str) -> str:
    if not isinstance(value, str) or not _NAME.fullmatch(value):
        raise TargetError(f"{where}: expected a name matching [A-Za-z][A-Za-z0-9_]* "
                          "with at most 64 characters")
    return value


def _rational(value: Any) -> Fraction:
    if type(value) is int:
        # Compare integers before decimal conversion, which itself has a runtime cap.
        if abs(value) >= 10 ** MAX_RATIONAL_DIGITS:
            raise TargetError("constant exceeds the 128-digit rational limit")
        return Fraction(value)
    if isinstance(value, str) and len(value) > 2 * MAX_RATIONAL_DIGITS + 3:
        raise TargetError("constant exceeds the 128-digit rational limit")
    if not isinstance(value, str) or not _RATIONAL.fullmatch(value):
        raise TargetError("constant value must be an integer or exact rational string")
    parts = value.split("/")
    if any(len(part.lstrip("+-")) > MAX_RATIONAL_DIGITS for part in parts):
        raise TargetError("constant exceeds the 128-digit rational limit")
    try:
        return Fraction(int(parts[0]), int(parts[1]) if len(parts) == 2 else 1)
    except (ValueError, ZeroDivisionError) as exc:
        raise TargetError("invalid rational constant (denominator must be nonzero)") from exc


def _fixed_rational(value: Any) -> Fraction:
    """Normalize constructor inputs while retaining exact, bounded storage."""
    result = value if isinstance(value, Fraction) else _rational(value)
    if (abs(result.numerator) >= 10 ** MAX_RATIONAL_DIGITS
            or result.denominator >= 10 ** MAX_RATIONAL_DIGITS):
        raise TargetError("fixed law entry exceeds the 128-digit rational limit")
    return result


@dataclass(frozen=True)
class FixedLaw:
    """A declared finite probability measure held fixed across changes to P."""

    name: str
    coords: tuple[str, ...]
    support: tuple[tuple[Fraction, ...], ...]
    probs: tuple[Fraction, ...]

    def __post_init__(self) -> None:
        _name(self.name, "fixed law")
        if self.name == "P":
            raise TargetError("fixed law cannot redeclare current law P")
        if (not isinstance(self.coords, tuple) or not isinstance(self.support, tuple)
                or not isinstance(self.probs, tuple)):
            raise TargetError("fixed law coordinates, support rows and weights must be immutable tuples")
        if (len(self.coords) > MAX_NODES or len(self.support) > MAX_FIXED_ROWS
                or len(self.probs) > MAX_FIXED_ROWS):
            raise TargetError("fixed law exceeds the 256-coordinate or 256-row resource limit")
        if not all(isinstance(row, tuple) for row in self.support):
            raise TargetError("fixed law support rows must be immutable tuples")
        for coord in self.coords:
            _name(coord, "fixed law coordinate")
        if len(set(self.coords)) != len(self.coords):
            raise TargetError("fixed law contains duplicate coordinate names")
        if any(len(row) != len(self.coords) for row in self.support):
            raise TargetError("fixed law support row has the wrong dimension")
        if len(self.probs) != len(self.support):
            raise TargetError("fixed law support and weights must have the same length")
        support = tuple(tuple(_fixed_rational(value) for value in row) for row in self.support)
        probs = tuple(_fixed_rational(value) for value in self.probs)
        if len(set(support)) != len(support):
            raise TargetError("fixed law contains duplicate support rows")
        if any(prob < 0 for prob in probs):
            raise TargetError("fixed law weights must be nonnegative")
        if sum(probs, Fraction(0)) != 1:
            raise TargetError("fixed law weights must sum to exactly 1")
        object.__setattr__(self, "support", support)
        object.__setattr__(self, "probs", probs)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "fixed_finite", "coordinates": list(self.coords),
                "support": [[str(value) for value in row] for row in self.support],
                "weights": [str(prob) for prob in self.probs]}


@dataclass(frozen=True)
class Node:
    """Immutable syntax; powers and expectations store their child in ``args``."""

    op: str
    args: tuple[Node, ...] = ()
    name: str = ""
    value: Fraction = Fraction(0)
    power: int = 1
    over: tuple[str, ...] = ()
    given: tuple[str, ...] = ()
    law: str = "P"
    bracket: tuple[Fraction, ...] = ()
    shape: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if (not isinstance(self.args, tuple) or not isinstance(self.over, tuple)
                or not isinstance(self.given, tuple) or not isinstance(self.bracket, tuple)
                or not isinstance(self.shape, tuple)):
            raise TargetError("node args, over, given, bracket and shape must be immutable tuples")
        if type(self.value) is int:
            object.__setattr__(self, "value", _rational(self.value))
        if self.op == "root":
            if len(self.bracket) != 2:
                raise TargetError("root bracket must contain exactly two endpoints")
            object.__setattr__(self, "bracket", tuple(
                value if isinstance(value, Fraction) else _rational(value)
                for value in self.bracket
            ))
        _check_node(self)
        if self.op == "conditional_expectation":
            object.__setattr__(self, "given", tuple(sorted(self.given)))

    def to_dict(self) -> dict[str, Any]:
        """Serialize exact rationals as strings, never binary floats."""
        if self.op == "const":
            return {"op": self.op, "value": str(self.value)}
        if self.op in {"coord", "ref", "parameter"}:
            return {"op": self.op, "name": self.name}
        if self.op == "root":
            return {"op": self.op, "parameter": self.name, "equation": self.args[0].to_dict(),
                    "bracket": [str(value) for value in self.bracket], "law": "P"}
        if self.op == "pow":
            return {"op": self.op, "base": self.args[0].to_dict(), "power": self.power}
        if self.op == "expectation":
            return {"op": self.op, "body": self.args[0].to_dict(),
                    "over": list(self.over), "law": self.law}
        if self.op == "conditional_expectation":
            return {"op": self.op, "body": self.args[0].to_dict(),
                    "given": list(self.given), "law": "P"}
        if self.op == "stack":
            return {"op": self.op, "shape": list(self.shape),
                    "args": [arg.to_dict() for arg in self.args]}
        return {"op": self.op, "args": [arg.to_dict() for arg in self.args]}


def _check_node(node: Node) -> None:
    if not isinstance(node.op, str) or node.op not in _OPS:
        raise TargetError(f"unsupported target operator {node.op!r}; supported: "
                          "exact constants, coordinates, references, parameters, "
                          "arithmetic, explicit and conditional expectations, bounded "
                          "scalar polynomial roots and (version 2) stack, transpose, "
                          "outer, matmul, trace and linear_solve")
    if node.op == "expectation":
        _name(node.law, "expectation law")
    elif node.op == "conditional_expectation":
        if node.law != "P":
            raise TargetError("conditional expectation law must be P")
    elif node.op == "root":
        if node.law != "P":
            raise TargetError("root law must be P")
    elif node.law != "P":
        raise TargetError(f"{node.op} cannot carry an averaging law")
    if not all(isinstance(arg, Node) for arg in node.args):
        raise TargetError("every node argument must be a Node")
    if node.op == "stack":
        if (len(node.shape) != 2 or any(type(axis) is not int or not 1 <= axis <= MAX_MATRIX_AXIS
                                       for axis in node.shape)):
            raise TargetError("stack shape must contain two integer axes between 1 and 4")
        if len(node.args) != node.shape[0] * node.shape[1]:
            raise TargetError("stack args must match its explicit row-major shape")
    elif node.shape:
        raise TargetError(f"{node.op} cannot carry a declared shape; only stack declares shape")
    if not isinstance(node.value, Fraction):
        raise TargetError("node value must be an exact Fraction")
    if (abs(node.value.numerator) >= 10 ** MAX_RATIONAL_DIGITS
            or node.value.denominator >= 10 ** MAX_RATIONAL_DIGITS):
        raise TargetError("constant exceeds the 128-digit rational limit")
    if type(node.power) is not int or not -MAX_POWER <= node.power <= MAX_POWER:
        raise TargetError("power must be an integer between -8 and 8")
    if node.op in {"coord", "ref", "parameter", "root"}:
        _name(node.name, node.op)
    elif node.name != "":
        raise TargetError(f"{node.op} cannot carry a name")
    if node.op != "const" and node.value != 0:
        raise TargetError(f"{node.op} cannot carry a constant value")
    if node.op != "pow" and node.power != 1:
        raise TargetError(f"{node.op} cannot carry a power")
    if node.op == "expectation":
        if not node.over:
            raise TargetError("expectation over must contain at least one coordinate")
        if len(node.over) > MAX_NODES:
            raise TargetError("expectation over exceeds the 256-coordinate resource limit")
        for name in node.over:
            _name(name, "expectation over")
        if len(set(node.over)) != len(node.over):
            raise TargetError("expectation over contains duplicate coordinates")
    elif node.over:
        raise TargetError(f"{node.op} cannot carry integration coordinates")
    if node.op == "conditional_expectation":
        if not node.given:
            raise TargetError("conditional expectation given must contain at least one coordinate")
        if len(node.given) > MAX_NODES:
            raise TargetError("conditional given exceeds the 256-coordinate resource limit")
        for name in node.given:
            _name(name, "conditional expectation given")
        if len(set(node.given)) != len(node.given):
            raise TargetError("conditional expectation given contains duplicate coordinates")
    elif node.given:
        raise TargetError(f"{node.op} cannot carry conditioning coordinates")
    if node.op == "root":
        if len(node.bracket) != 2 or not all(isinstance(value, Fraction) for value in node.bracket):
            raise TargetError("root bracket must contain two exact rational endpoints")
        if any(abs(value.numerator) >= 10 ** MAX_RATIONAL_DIGITS
               or value.denominator >= 10 ** MAX_RATIONAL_DIGITS for value in node.bracket):
            raise TargetError("root bracket exceeds the 128-digit rational limit")
        if not node.bracket[0] < node.bracket[1]:
            raise TargetError("root bracket must satisfy lo < hi")
    elif node.bracket:
        raise TargetError(f"{node.op} cannot carry a root bracket")
    arity = len(node.args)
    if ((node.op in {"const", "coord", "ref", "parameter"} and arity != 0)
            or (node.op in {"pow", "expectation", "conditional_expectation", "root",
                            "transpose", "trace"} and arity != 1)
            or (node.op in {"sub", "div", "outer", "matmul", "linear_solve"} and arity != 2)
            or (node.op in {"add", "mul"} and arity < 2)):
        raise TargetError(f"invalid arity for {node.op}")


@dataclass(frozen=True)
class DependencyAnalysis:
    """Syntactic dependencies, without algebraic simplification or evaluation."""

    free_coordinates: frozenset[str]
    law_dependent: bool
    free_parameters: frozenset[str] = frozenset()


@dataclass(frozen=True)
class SolveScope:
    """Lexical averaging scope of an original-source solve, not a proof."""

    source_path: tuple[str | int, ...]
    op: str
    law: str
    coordinates: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"source_path": list(self.source_path), "op": self.op, "law": self.law,
                "over" if self.op == "expectation" else "given": list(self.coordinates)}


@dataclass(frozen=True)
class SolveRequirement:
    """Source-derived nonsingularity requirement; matrix refs stay typed refs.

    The complete original TargetProgram binds definitions. This record alone
    does not prove operand definedness, nonsingularity or integrability.
    """

    source_path: tuple[str | int, ...]
    scopes: tuple[SolveScope, ...]
    matrix: Node

    def to_dict(self) -> dict[str, Any]:
        return {"source_path": list(self.source_path),
                "scopes": [scope.to_dict() for scope in self.scopes],
                "matrix": self.matrix.to_dict(), "condition": "det(A) != 0"}


@dataclass(frozen=True)
class TargetProgram:
    version: int
    definitions: tuple[tuple[str, Node], ...]
    body: Node
    laws: tuple[FixedLaw, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.definitions, tuple):
            raise TargetError("definitions must be an immutable tuple")
        if not isinstance(self.laws, tuple):
            raise TargetError("laws must be an immutable tuple")
        _check_program(self)

    def to_dict(self) -> dict[str, Any]:
        result = {"version": self.version,
                  "definitions": {name: node.to_dict() for name, node in self.definitions},
                  "body": self.body.to_dict()}
        if self.laws:
            result["laws"] = {law.name: law.to_dict() for law in self.laws}
        return result

    def dependencies(self) -> DependencyAnalysis:
        return node_dependencies(self.body, self.definitions, self.laws)

    def free_coordinates(self) -> frozenset[str]:
        return self.dependencies().free_coordinates

    def describe(self) -> str:
        """A readable formula, with marginal and conditioning coordinates visible."""
        def render(node: Node) -> str:
            if node.op == "const":
                return str(node.value)
            if node.op in {"coord", "ref", "parameter"}:
                return node.name
            if node.op == "root":
                lo, hi = node.bracket
                return (f"root {node.name} in ({lo}, {hi}) of {render(node.args[0])} = 0 "
                        "under current P (requires a unique interior root with nonzero Jacobian)")
            if node.op == "pow":
                return f"({render(node.args[0])})^{node.power}"
            if node.op == "expectation":
                return f"E_{node.law}[{render(node.args[0])}; over {', '.join(node.over)}]"
            if node.op == "conditional_expectation":
                return f"E_P[{render(node.args[0])} | {', '.join(node.given)}]"
            if node.op == "stack":
                return f"stack{node.shape}(" + ", ".join(render(arg) for arg in node.args) + ")"
            if node.op in _MATRIX_OPS:
                return node.op + "(" + ", ".join(render(arg) for arg in node.args) + ")"
            sign = {"add": " + ", "sub": " - ", "mul": " * ", "div": " / "}[node.op]
            return "(" + sign.join(render(arg) for arg in node.args) + ")"
        definitions = "; ".join(f"{name} := {render(node)}" for name, node in self.definitions)
        law_echo = ""
        if self.laws:
            law_echo = "current law P; " + "; ".join(
                f"held fixed law {law.name} on ({', '.join(law.coords)}), "
                f"support {law.to_dict()['support']}, weights {law.to_dict()['weights']}"
                for law in self.laws
            ) + "; "
        return law_echo + (definitions + "; " if definitions else "") + render(self.body)


def _keys(data: Any, keys: set[str], where: str) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise TargetError(f"{where} must be an object")
    if set(data) != keys:
        raise TargetError(f"{where} requires exactly these fields: {', '.join(sorted(keys))}")
    return data


def _parse_node(data: Any, depth: int, count: list[int]) -> Node:
    count[0] += 1
    if count[0] > MAX_NODES or depth > MAX_DEPTH:
        raise TargetError("target exceeds the 256-node or 32-depth resource limit")
    if not isinstance(data, Mapping) or not isinstance(data.get("op"), str):
        raise TargetError("target node must be an object with an op string")
    op = data["op"]
    if op not in _OPS:
        raise TargetError(f"unsupported target operator {op!r}; event conditioning, "
                          "external distributions and general root operators are unsupported")
    if op == "const":
        _keys(data, {"op", "value"}, "constant")
        return Node(op, value=_rational(data["value"]))
    if op in {"coord", "ref", "parameter"}:
        _keys(data, {"op", "name"}, op)
        return Node(op, name=_name(data["name"], op))
    if op == "root":
        _keys(data, {"op", "parameter", "equation", "bracket", "law"}, "root")
        if data["law"] != "P":
            raise TargetError("root law must be P")
        if not isinstance(data["bracket"], list) or len(data["bracket"]) != 2:
            raise TargetError("root bracket must be a list of exactly two exact rational endpoints")
        return Node(op, args=(_parse_node(data["equation"], depth + 1, count),),
                    name=_name(data["parameter"], "root parameter"),
                    bracket=tuple(_rational(value) for value in data["bracket"]))
    if op == "pow":
        _keys(data, {"op", "base", "power"}, "power")
        return Node(op, args=(_parse_node(data["base"], depth + 1, count),),
                    power=data["power"])
    if op == "expectation":
        _keys(data, {"op", "body", "over", "law"}, "expectation")
        _name(data["law"], "expectation law")
        if not isinstance(data["over"], list):
            raise TargetError("expectation over must be an explicit list of coordinates")
        return Node(op, args=(_parse_node(data["body"], depth + 1, count),),
                    over=tuple(data["over"]), law=data["law"])
    if op == "conditional_expectation":
        _keys(data, {"op", "body", "given", "law"}, "conditional expectation")
        if data["law"] != "P":
            raise TargetError("conditional expectation law must be P; alternative laws are unsupported")
        if not isinstance(data["given"], list):
            raise TargetError("conditional expectation given must be an explicit list of coordinates")
        return Node(op, args=(_parse_node(data["body"], depth + 1, count),),
                    given=tuple(data["given"]))
    _keys(data, {"op", "args", "shape"} if op == "stack" else {"op", "args"}, op)
    if not isinstance(data["args"], list):
        raise TargetError(f"{op} args must be a list")
    if len(data["args"]) > MAX_NODES:
        raise TargetError("target exceeds the 256-node resource limit")
    shape: tuple[int, ...] = ()
    if op == "stack":
        if not isinstance(data["shape"], list) or len(data["shape"]) != 2:
            raise TargetError("stack shape must be an explicit list of two integer axes")
        if any(type(axis) is not int or not 1 <= axis <= MAX_MATRIX_AXIS for axis in data["shape"]):
            raise TargetError("stack shape must contain two integer axes between 1 and 4")
        shape = tuple(data["shape"])
    return Node(op, args=tuple(_parse_node(arg, depth + 1, count) for arg in data["args"]),
                shape=shape)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise TargetError(f"duplicate object field or definition {key!r}")
        result[key] = value
    return result


def _parse_fixed_law(name: Any, data: Any) -> FixedLaw:
    name = _name(name, "fixed law")
    data = _keys(data, {"kind", "coordinates", "support", "weights"}, "fixed law")
    if data["kind"] != "fixed_finite":
        raise TargetError("fixed law kind must be fixed_finite; external distributions are unsupported")
    if (not isinstance(data["coordinates"], list) or not isinstance(data["support"], list)
            or not isinstance(data["weights"], list)):
        raise TargetError("fixed law coordinates, support rows and weights must be explicit lists")
    if (len(data["coordinates"]) > MAX_NODES or len(data["support"]) > MAX_FIXED_ROWS
            or len(data["weights"]) > MAX_FIXED_ROWS):
        raise TargetError("fixed law exceeds the 256-coordinate or 256-row resource limit")
    if not all(isinstance(row, list) for row in data["support"]):
        raise TargetError("fixed law support rows must be explicit lists")
    if any(len(row) != len(data["coordinates"]) for row in data["support"]):
        raise TargetError("fixed law support row has the wrong dimension")
    return FixedLaw(name, tuple(data["coordinates"]),
                    tuple(tuple(_rational(value) for value in row) for row in data["support"]),
                    tuple(_rational(value) for value in data["weights"]))


def parse_program(data: Any) -> TargetProgram:
    """Parse a mapping or JSON string; declaration/scalar checks are separate."""
    if isinstance(data, str):
        if len(data) > MAX_JSON_LENGTH:
            raise TargetError("target JSON exceeds the input resource limit")
        try:
            data = json.loads(data, object_pairs_hook=_unique_object)
        except (ValueError, RecursionError) as exc:
            if isinstance(exc, TargetError):
                raise
            raise TargetError("invalid target JSON") from exc
    allowed = {"version", "definitions", "body"}
    if isinstance(data, Mapping) and "laws" in data:
        allowed.add("laws")
    data = _keys(data, allowed, "target program")
    if type(data["version"]) is not int or data["version"] not in {1, 2}:
        raise TargetError("target program version must be the integer 1 or 2")
    definitions = data["definitions"]
    if not isinstance(definitions, Mapping):
        raise TargetError("target definitions must be an object")
    if len(definitions) > MAX_NODES:
        raise TargetError("target exceeds the 256-node resource limit")
    raw_laws = data.get("laws", {})
    if not isinstance(raw_laws, Mapping):
        raise TargetError("target laws must be an object")
    if len(raw_laws) > MAX_NODES:
        raise TargetError("target laws exceed the 256-law resource limit")
    raw_rows = sum(len(law["support"]) for law in raw_laws.values()
                   if isinstance(law, Mapping) and isinstance(law.get("support"), list))
    if raw_rows > MAX_FIXED_ROWS:
        raise TargetError("target laws exceed the 256-row combined resource limit")
    laws = tuple(_parse_fixed_law(name, law) for name, law in raw_laws.items())
    count = [0]
    parsed = tuple((_name(name, "definition"), _parse_node(node, 1, count))
                   for name, node in definitions.items())
    return TargetProgram(data["version"], parsed, _parse_node(data["body"], 1, count), laws)


def _check_program(program: TargetProgram) -> dict[str, Node]:
    if type(program.version) is not int or program.version not in {1, 2}:
        raise TargetError("target program version must be the integer 1 or 2")
    if len(program.definitions) > MAX_NODES:
        raise TargetError("target exceeds the 256-node resource limit")
    definitions: dict[str, Node] = {}
    for entry in program.definitions:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise TargetError("each definition must be an immutable (name, node) pair")
        name, node = entry
        _name(name, "definition")
        if name in definitions:
            raise TargetError(f"duplicate definition {name!r}")
        definitions[name] = node
    law_map: dict[str, FixedLaw] = {}
    if len(program.laws) > MAX_NODES:
        raise TargetError("target laws exceed the 256-law resource limit")
    for law in program.laws:
        if not isinstance(law, FixedLaw):
            raise TargetError("target laws must be FixedLaw instances")
        if law.name in law_map:
            raise TargetError(f"duplicate fixed law {law.name!r}")
        if law.name in definitions:
            raise TargetError("law names conflict with the definition namespace")
        law_map[law.name] = law
    if sum(len(law.support) for law in program.laws) > MAX_FIXED_ROWS:
        raise TargetError("target laws exceed the 256-row combined resource limit")
    for law in program.laws:
        if set(law.coords).intersection(law_map):
            raise TargetError("law names conflict with the observation coordinate namespace")
    count = [0]
    matrix_syntax = False

    def inspect(node: Node, depth: int) -> None:
        nonlocal matrix_syntax
        count[0] += 1
        if count[0] > MAX_NODES or depth > MAX_DEPTH:
            raise TargetError("target exceeds the 256-node or 32-depth resource limit")
        if not isinstance(node, Node):
            raise TargetError("program body and definitions must be Nodes")
        _check_node(node)
        matrix_syntax = matrix_syntax or node.op in _MATRIX_OPS
        if node.op in _MATRIX_OPS and program.version != 2:
            raise TargetError("matrix target operators require target program version 2")
        if node.op == "ref" and node.name not in definitions:
            raise TargetError(f"undefined target reference {node.name!r}")
        if node.op == "coord" and node.name in definitions:
            raise TargetError(f"definition {node.name!r} conflicts with a coordinate name")
        if node.op == "coord" and node.name in law_map:
            raise TargetError("law names conflict with the observation coordinate namespace")
        if node.op == "expectation" and node.law != "P":
            if node.law not in law_map:
                raise TargetError(f"undeclared target law {node.law!r}")
            if not set(node.over).issubset(law_map[node.law].coords):
                raise TargetError("expectation over must be a subset of its fixed law coordinates")
        for child in node.args:
            inspect(child, depth + 1)

    roots = (*definitions.values(), program.body)
    for node in roots:
        inspect(node, 1)

    # Check every definition, including unused ones. Memoized sizes bound the
    # expansion work without actually expanding a reference DAG into a tree.
    memo: dict[str, tuple[int, int]] = {}
    visiting: set[str] = set()

    def expanded(node: Node) -> tuple[int, int]:
        if node.op == "ref":
            name = node.name
            if name in visiting:
                raise TargetError(f"cyclic target definition involving {name!r}")
            if name not in memo:
                visiting.add(name)
                memo[name] = expanded(definitions[name])
                visiting.remove(name)
            size, depth = memo[name]
            size, depth = size + 1, depth + 1
        else:
            children = [expanded(child) for child in node.args]
            size = 1 + sum(child[0] for child in children)
            depth = 1 + max((child[1] for child in children), default=0)
        if size > MAX_EXPANDED_NODES or depth > MAX_DEPTH:
            raise TargetError("target exceeds the 4096-node expansion or 32-depth resource limit")
        return size, depth

    for node in roots:
        expanded(node)
    if program.version == 2:
        _ShapePlan(definitions, matrix_syntax).check_budget(roots)
    return definitions


def _contains_matrix_syntax(roots: Sequence[Node]) -> bool:
    pending = list(roots)
    count = 0
    while pending and count <= MAX_NODES:
        node = pending.pop()
        count += 1
        if isinstance(node, Node):
            if node.op in _MATRIX_OPS:
                return True
            pending.extend(node.args)
    return False


class _ShapePlan:
    """Memoized shapes and scalar-tree costs, computed before scalar expansion."""

    def __init__(self, definitions: Mapping[str, Node], matrix_syntax: bool) -> None:
        self.definitions = definitions
        self.matrix_syntax = matrix_syntax
        self.shapes: dict[int, tuple[int, ...]] = {}
        self.costs: dict[tuple[int, int], tuple[int, int]] = {}
        self.root_costs: dict[int, int] = {}
        self.solve_entries: dict[tuple[Node, int], tuple[int, int]] = {}
        self.solve_minors: dict[tuple[Node, tuple[int, ...], tuple[int, ...]], tuple[int, int]] = {}

    def shape(self, node: Node) -> tuple[int, ...]:
        key = id(node)
        if key in self.shapes:
            return self.shapes[key]
        if node.op == "ref":
            result = self.shape(self.definitions[node.name])
        else:
            children = [self.shape(child) for child in node.args]
            if node.op == "stack":
                if any(children):
                    raise TargetError("stack entries must be scalar; nested matrices cannot be flattened")
                result = node.shape
            elif node.op in {"add", "sub"}:
                if any(shape != children[0] for shape in children[1:]):
                    raise TargetError(f"{node.op} requires identical shapes; implicit broadcast is unsupported")
                result = children[0]
            elif node.op in {"expectation", "conditional_expectation"}:
                result = children[0]
            elif node.op == "transpose":
                if not children[0]:
                    raise TargetError("transpose requires an explicitly shaped matrix, not a scalar")
                result = (children[0][1], children[0][0])
            elif node.op == "outer":
                if any(not shape or shape[1] != 1 for shape in children):
                    raise TargetError("outer requires two explicit column matrices")
                result = (children[0][0], children[1][0])
            elif node.op == "matmul":
                if any(not shape for shape in children) or children[0][1] != children[1][0]:
                    raise TargetError("matmul requires compatible explicit matrix shapes; no scalar broadcast")
                result = (children[0][0], children[1][1])
            elif node.op == "linear_solve":
                a, b = children
                if not a or not b or a[0] != a[1] or b[0] != a[0]:
                    raise TargetError("linear_solve requires A(n,n) and b(n,k) explicit matrices; "
                                      "no scalar broadcast or squeeze")
                result = b
            elif node.op == "trace":
                if not children[0] or children[0][0] != children[0][1]:
                    raise TargetError("trace requires an explicitly shaped square matrix")
                result = ()
            else:
                if any(children):
                    raise TargetError(f"{node.op} is scalar-only; implicit squeeze is unsupported")
                result = ()
        self.shapes[key] = result
        return result

    def count(self, node: Node) -> int:
        shape = self.shape(node)
        count = shape[0] * shape[1] if shape else 1
        if count > MAX_MATRIX_COMPONENTS:
            raise TargetError("matrix output shape exceeds the 16-component resource limit")
        return count

    @staticmethod
    def _combine(children: Sequence[tuple[int, int]]) -> tuple[int, int]:
        return 1 + sum(child[0] for child in children), 1 + max(
            (child[1] for child in children), default=0)

    def _solve_entry(self, node: Node, index: int) -> tuple[int, int]:
        key = (node, index)
        if key not in self.solve_entries:
            self.solve_entries[key] = self.cost(node, index)
        size, depth = self.solve_entries[key]
        # Conservative: scalarization shares composite entries, but leaves
        # already scalar leaves alone. Counting a ref for every entry bounds both.
        return size + 1, depth + 1

    def _signed_cost(self, terms: Sequence[tuple[int, int]], negative: bool = False) -> tuple[int, int]:
        result = self._combine([(1, 1), terms[0]]) if negative else terms[0]
        for term in terms[1:]:
            result = self._combine([result, term])
        return result

    def _det_cost(self, matrix: Node, rows: tuple[int, ...],
                  cols: tuple[int, ...]) -> tuple[int, int]:
        if not rows:
            return 1, 1
        if len(rows) == 1:
            return self._solve_entry(matrix, rows[0] * self.shape(matrix)[1] + cols[0])
        key = (matrix, rows, cols)
        if key not in self.solve_minors:
            terms = [self._combine([
                self._solve_entry(matrix, rows[0] * self.shape(matrix)[1] + col),
                self._det_cost(matrix, rows[1:], cols[:j] + cols[j + 1:])])
                for j, col in enumerate(cols)]
            self.solve_minors[key] = self._signed_cost(terms)
        size, depth = self.solve_minors[key]
        return size + 1, depth + 1  # One hygienic reference to the shared minor.

    def cost(self, node: Node, index: int) -> tuple[int, int]:
        key = (id(node), index)
        if key in self.costs:
            return self.costs[key]
        op = node.op
        if op == "ref":
            size, depth = self.cost(self.definitions[node.name], index)
            result = (size + 1, depth + 1)
        elif op == "stack":
            result = self.cost(node.args[index], 0)
        elif op == "transpose":
            rows, cols = self.shape(node.args[0])
            i, j = divmod(index, rows)
            result = self.cost(node.args[0], j * cols + i)
        elif op == "outer":
            cols = self.shape(node)[1]
            i, j = divmod(index, cols)
            result = self._combine([self.cost(node.args[0], i), self.cost(node.args[1], j)])
        elif op == "matmul":
            inner = self.shape(node.args[0])[1]
            cols = self.shape(node.args[1])[1]
            i, j = divmod(index, cols)
            terms = [self._combine([self.cost(node.args[0], i * inner + k),
                                    self.cost(node.args[1], k * cols + j)]) for k in range(inner)]
            result = terms[0] if len(terms) == 1 else self._combine(terms)
        elif op == "linear_solve":
            a, b = node.args
            n, cols = self.shape(a)[0], self.shape(b)[1]
            i, j = divmod(index, cols)
            axes = tuple(range(n))
            denominator = self._det_cost(a, axes, axes)
            terms = [self._combine([
                self._det_cost(a, axes[:r] + axes[r + 1:], axes[:i] + axes[i + 1:]),
                self._solve_entry(b, r * cols + j)]) for r in axes]
            result = self._combine([self._signed_cost(terms, bool(i % 2)), denominator])
        elif op == "trace":
            axis = self.shape(node.args[0])[0]
            terms = [self.cost(node.args[0], k * axis + k) for k in range(axis)]
            result = terms[0] if len(terms) == 1 else self._combine(terms)
        else:
            result = self._combine([self.cost(child, index if self.shape(child) else 0)
                                    for child in node.args])
            if op == "root" and self.matrix_syntax:
                self.root_costs[id(node)] = result[0]
                # A scalar root is hoisted once to preserve its unique lexical
                # declaration when matrix arithmetic reuses the same entry.
                result = (result[0] + 1, result[1] + 1)
        if result[0] > MAX_EXPANDED_NODES or result[1] > MAX_DEPTH:
            raise TargetError("scalar-component expansion exceeds the 4096-node or 32-depth resource limit")
        self.costs[key] = result
        return result

    def check_budget(self, roots: Sequence[Node]) -> None:
        total = 0
        for node in roots:
            for index in range(self.count(node)):
                total += self.cost(node, index)[0]
                if total > MAX_EXPANDED_NODES:
                    raise TargetError("global scalar-component expansion exceeds the 4096-node resource limit")
        if (total + sum(self.root_costs.values())
                + sum(cost[0] for cost in self.solve_entries.values())
                + sum(cost[0] for cost in self.solve_minors.values()) > MAX_EXPANDED_NODES):
            raise TargetError("global scalar-component expansion exceeds the 4096-node resource limit")


def target_shape(program: TargetProgram) -> tuple[int, ...]:
    """Return scalar ``()`` or explicit matrix ``(rows, columns)``; never squeeze."""
    if not isinstance(program, TargetProgram):
        raise TargetError("expected a TargetProgram")
    definitions = _check_program(program)
    return _ShapePlan(definitions, program.version == 2).shape(program.body)


def solve_requirements(program: TargetProgram) -> tuple[SolveRequirement, ...]:
    """List reachable solves with call-site paths and lexical averaging scopes.

    Ref paths append ``('ref', name)`` at their actual use; unused definitions
    add no domain obligation. No registry, numerical result or display text is
    consulted. Requirements apply inside the recorded scopes, not merely at
    the outer law. Syntax acceptance does not establish any requirement.
    """
    if not isinstance(program, TargetProgram):
        raise TargetError("expected a TargetProgram")
    definitions = _check_program(program)
    result: list[SolveRequirement] = []

    def visit(node: Node, path: tuple[str | int, ...], scopes: tuple[SolveScope, ...]) -> None:
        if node.op == "ref":
            visit(definitions[node.name], (*path, "ref", node.name), scopes)
            return
        if node.op == "linear_solve":
            result.append(SolveRequirement(path, scopes, node.args[0]))
        if node.op in {"expectation", "conditional_expectation"}:
            coordinates = node.over if node.op == "expectation" else node.given
            scopes = (*scopes, SolveScope(path, node.op, node.law, coordinates))
        for index, child in enumerate(node.args):
            visit(child, (*path, "args", index), scopes)

    visit(program.body, ("body",), ())
    return tuple(result)


def component_programs(
    program: TargetProgram, *, reserved_names: Sequence[str] = (),
) -> tuple[TargetProgram, ...]:
    """Return row-major, law-dependent scalar ASTs for the unchanged compiler.

    Scalar-only programs retain object identity. Matrix syntax, including a
    scalar trace, is normalized without evaluating or simplifying an entry.
    The caller retains the ORIGINAL program for source binding. An optional
    external namespace (notably unused observation coordinates) protects fresh
    component/root definitions; the one-argument form knows source names only.
    The 256-stored-node limit also applies to generated components.
    This projection is not a source-domain certificate: callers must check
    original matrix definedness, including entries omitted by a scalar trace
    and det(A) != 0 for each reachable linear_solve in its lexical scope.
    """
    if not isinstance(program, TargetProgram):
        raise TargetError("expected a TargetProgram")
    definitions = _check_program(program)
    roots = (*definitions.values(), program.body)
    if isinstance(reserved_names, (str, bytes)) or not isinstance(reserved_names, Sequence):
        raise TargetError("reserved_names must be a sequence of declared names")
    occupied = {_name(name, "reserved component name") for name in reserved_names}
    if not _contains_matrix_syntax(roots):
        return (program,)
    # Definitions are a JSON object, not an ordered computation. Report JSON
    # sorts its keys; allocate generated names in that same stable name order.
    ordered_definitions = tuple(sorted(program.definitions, key=lambda entry: entry[0]))
    roots = (*(node for _, node in ordered_definitions), program.body)
    plan = _ShapePlan(definitions, True)
    plan.check_budget(roots)
    occupied.update(definitions)
    occupied.add("P")
    observations: set[str] = set()
    for law in program.laws:
        occupied.add(law.name)
        occupied.update(law.coords)
        observations.update(law.coords)
    pending = list(roots)
    while pending:
        node = pending.pop()
        if node.name:
            occupied.add(node.name)
        observations.update(node.over)
        observations.update(node.given)
        if node.op == "coord":
            observations.add(node.name)
        pending.extend(node.args)
    occupied.update(observations)
    # Check the original lexical declarations BEFORE any root hoist or matrix
    # expansion. Mixed matrix/root equations remain explicitly unsupported.
    _validate_root_syntax(program, definitions, observations)
    fresh_index = 0

    def fresh_name() -> str:
        nonlocal fresh_index
        while True:
            name = f"M1C{fresh_index}"
            fresh_index += 1
            if name not in occupied:
                occupied.add(name)
                return name

    names = {name: ((name,) if not plan.shape(node)
                    else tuple(fresh_name() for _ in range(plan.count(node))))
             for name, node in ordered_definitions}
    # Frozen Node equality includes argument order, names, laws and binders.
    # Structural sharing must survive JSON, which does not retain Python ids.
    memo: dict[tuple[Node, int], Node] = {}
    root_definitions: list[tuple[str, Node]] = []
    solve_definitions: list[tuple[str, Node]] = []
    shared_entries: dict[Node, Node] = {}
    shared_minors: dict[tuple[Node, tuple[int, ...], tuple[int, ...]], Node] = {}

    def add_terms(terms: tuple[Node, ...]) -> Node:
        return terms[0] if len(terms) == 1 else Node("add", args=terms)

    def shared(node: Node) -> Node:
        if not node.args or node.op == "ref":
            return node
        key = node
        if key not in shared_entries:
            name = fresh_name()
            solve_definitions.append((name, node))
            shared_entries[key] = Node("ref", name=name)
        return shared_entries[key]

    def signed_sum(terms: tuple[Node, ...], negative: bool = False) -> Node:
        result = Node("mul", args=(Node("const", value=Fraction(-1)), terms[0])) if negative else terms[0]
        for index, term in enumerate(terms[1:], 1):
            result = Node("sub" if (index + int(negative)) % 2 else "add", args=(result, term))
        return result

    def determinant(matrix: Node, rows: tuple[int, ...], cols: tuple[int, ...]) -> Node:
        if not rows:
            return Node("const", value=Fraction(1))
        if len(rows) == 1:
            return shared(scalar(matrix, rows[0] * plan.shape(matrix)[1] + cols[0]))
        key = (matrix, rows, cols)
        if key not in shared_minors:
            terms = tuple(Node("mul", args=(
                shared(scalar(matrix, rows[0] * plan.shape(matrix)[1] + col)),
                determinant(matrix, rows[1:], cols[:j] + cols[j + 1:])))
                for j, col in enumerate(cols))
            name = fresh_name()
            solve_definitions.append((name, signed_sum(terms)))
            shared_minors[key] = Node("ref", name=name)
        return shared_minors[key]

    def scalar(node: Node, index: int) -> Node:
        key = (node, index)
        if key in memo:
            return memo[key]
        op = node.op
        if op == "ref":
            result = Node("ref", name=names[node.name][index])
        elif op == "stack":
            result = scalar(node.args[index], 0)
        elif op == "transpose":
            rows, cols = plan.shape(node.args[0])
            i, j = divmod(index, rows)
            result = scalar(node.args[0], j * cols + i)
        elif op == "outer":
            i, j = divmod(index, plan.shape(node)[1])
            result = Node("mul", args=(scalar(node.args[0], i), scalar(node.args[1], j)))
        elif op == "matmul":
            inner, cols = plan.shape(node.args[0])[1], plan.shape(node.args[1])[1]
            i, j = divmod(index, cols)
            result = add_terms(tuple(Node("mul", args=(scalar(node.args[0], i * inner + k),
                                                       scalar(node.args[1], k * cols + j)))
                                     for k in range(inner)))
        elif op == "linear_solve":
            a, b = node.args
            n, cols = plan.shape(a)[0], plan.shape(b)[1]
            i, j = divmod(index, cols)
            axes = tuple(range(n))
            denominator = determinant(a, axes, axes)
            terms = tuple(Node("mul", args=(
                determinant(a, axes[:r] + axes[r + 1:], axes[:i] + axes[i + 1:]),
                shared(scalar(b, r * cols + j)))) for r in axes)
            result = Node("div", args=(signed_sum(terms, bool(i % 2)), denominator))
        elif op == "trace":
            axis = plan.shape(node.args[0])[0]
            result = add_terms(tuple(scalar(node.args[0], k * axis + k) for k in range(axis)))
        elif op == "root":
            name = fresh_name()
            root = Node("root", args=(scalar(node.args[0], 0),), name=node.name,
                        bracket=node.bracket, law=node.law)
            root_definitions.append((name, root))
            result = Node("ref", name=name)
        elif not node.args:
            result = node
        else:
            result = Node(op, args=tuple(scalar(child, index if plan.shape(child) else 0)
                                         for child in node.args), name=node.name, value=node.value,
                          power=node.power, over=node.over, given=node.given,
                          law=node.law, bracket=node.bracket)
        memo[key] = result
        return result

    scalar_definitions = [(names[name][index], scalar(node, index))
                          for name, node in ordered_definitions for index in range(plan.count(node))]
    bodies = tuple(scalar(program.body, index) for index in range(plan.count(program.body)))
    entries = tuple(scalar_definitions + root_definitions + solve_definitions)
    try:
        return tuple(TargetProgram(1, entries, body, program.laws) for body in bodies)
    except TargetError as exc:
        if "resource limit" in str(exc):
            raise TargetError("scalar-component construction exceeds the "
                              "256-stored-node/32-depth or 4096-expanded-node resource limit: "
                              + str(exc)) from exc
        raise


def node_dependencies(
    node: Node, definitions: Mapping[str, Node] | Sequence[tuple[str, Node]] = (),
    laws: Sequence[FixedLaw] = (),
) -> DependencyAnalysis:
    """Resolve refs under the current law and remove explicit integration binders.

    The law flag is conservative syntax provenance: even E_P[1] retains its
    law dependency. A conditional body rebinds all observation coordinates,
    so its external free coordinates are exactly its declared ``given`` set,
    conservatively even for a constant body. No algebraic cancellation or
    freezing of moments occurs. Fixed-law marginal averaging inherits its
    body's current-P dependence, but introduces no dependence of its own.
    A parameter leaf reports its lexical dependency; a root removes its own
    parameter binder and conservatively retains current-P law provenance.
    """
    entries = tuple(definitions.items()) if isinstance(definitions, Mapping) else tuple(definitions)
    roots = [node, *(entry[1] for entry in entries if isinstance(entry, tuple) and len(entry) == 2)]
    program = TargetProgram(2 if _contains_matrix_syntax(roots) else 1, entries, node, tuple(laws))
    return _node_dependencies(node, dict(program.definitions))


def _node_dependencies(node: Node, definition_map: Mapping[str, Node]) -> DependencyAnalysis:
    """Analyze a subnode in a program whose reference DAG is already checked."""
    memo: dict[str, DependencyAnalysis] = {}

    def visit(current: Node) -> DependencyAnalysis:
        if current.op == "coord":
            return DependencyAnalysis(frozenset({current.name}), False)
        if current.op == "parameter":
            return DependencyAnalysis(frozenset(), False, frozenset({current.name}))
        if current.op == "ref":
            if current.name not in memo:
                memo[current.name] = visit(definition_map[current.name])
            return memo[current.name]
        children = [visit(child) for child in current.args]
        free: frozenset[str] = frozenset().union(
            *(child.free_coordinates for child in children)
        )
        law = any(child.law_dependent for child in children)
        parameters: frozenset[str] = frozenset().union(
            *(child.free_parameters for child in children)
        )
        if current.op == "expectation":
            free = free.difference(current.over)
            law = law or current.law == "P"
        elif current.op == "conditional_expectation":
            free = frozenset(current.given)
            law = True
        elif current.op == "root":
            parameters = parameters.difference({current.name})
            law = True
        return DependencyAnalysis(free, law, parameters)

    return visit(node)


def _validate_root_syntax(
    program: TargetProgram, definitions: Mapping[str, Node], observation: set[str],
) -> None:
    """Check lexical root scopes and a bounded polynomial equation grammar.

    Templates may carry free parameters only for a declared root binder. Each
    actual reference expansion must use the matching active lexical binder.
    This does not solve an equation or prove its regularity at any law.
    """
    declarations: dict[str, Node] = {}
    namespace = observation | set(definitions) | {law.name for law in program.laws} | {"P"}

    def collect(node: Node) -> None:
        # References are not expanded here. A root declared once
        # in a definition remains one declaration when that definition is reused.
        if node.op == "root":
            if node.name in declarations:
                raise TargetError(f"duplicate root binder {node.name!r}; separate roots need distinct names")
            if node.name in namespace:
                raise TargetError(f"root binder {node.name!r} conflicts with the coordinate/definition/law namespace")
            declarations[node.name] = node
        for child in node.args:
            collect(child)

    for node in (*definitions.values(), program.body):
        collect(node)

    degree_memo: dict[tuple[int, str], tuple[int, bool]] = {}

    def polynomial_degree(node: Node, parameter: str) -> tuple[int, bool]:
        key = (id(node), parameter)
        if key in degree_memo:
            return degree_memo[key]
        if node.op == "root":
            raise TargetError("nested roots inside root equations are unsupported")
        if node.op in _MATRIX_OPS:
            raise TargetError("matrix operators inside scalar root equations are unsupported")
        if node.op == "parameter":
            result = (1, True) if node.name == parameter else (0, False)
        elif node.op in {"const", "coord"}:
            result = (0, False)
        elif node.op == "ref":
            result = polynomial_degree(definitions[node.name], parameter)
        else:
            children = [polynomial_degree(child, parameter) for child in node.args]
            depends = any(child[1] for child in children)
            if node.op in {"add", "sub"}:
                result = (max(child[0] for child in children), depends)
            elif node.op == "mul":
                result = (sum(child[0] for child in children), depends)
            elif node.op == "div":
                if children[1][1]:
                    raise TargetError("parameter-dependent denominator is unsupported in a polynomial root equation")
                result = (children[0][0], depends)
            elif node.op == "pow":
                if node.power < 0 and depends:
                    raise TargetError("parameter-dependent negative power is unsupported in a polynomial root equation")
                result = (children[0][0] * max(node.power, 0), depends)
            elif node.op in {"expectation", "conditional_expectation"}:
                result = children[0]
            else:
                raise TargetError(f"operator {node.op!r} has no bounded polynomial root grammar")
        if result[0] > MAX_ROOT_DEGREE:
            raise TargetError("root equation exceeds the parameter polynomial degree limit of 8")
        degree_memo[key] = result
        return result

    checked: set[tuple[int, str | None, bool]] = set()

    def scope(node: Node, active: str | None, template: bool) -> None:
        key = (id(node), active, template)
        if key in checked:
            return
        if node.op == "parameter":
            allowed = set(declarations) if template and active is None else ({active} if active else set())
            if node.name not in allowed:
                raise TargetError(f"parameter {node.name!r} requires its matching active lexical root binder")
        elif node.op == "root":
            if active is not None:
                raise TargetError("nested roots inside root equations are unsupported")
            equation = node.args[0]
            scope(equation, node.name, False)
            dependencies = _node_dependencies(equation, definitions)
            if dependencies.free_coordinates:
                raise TargetError("root equation must be scalar; free coordinates: "
                                  + ", ".join(sorted(dependencies.free_coordinates)))
            degree, depends = polynomial_degree(equation, node.name)
            if not depends or degree == 0:
                raise TargetError(f"root equation must depend polynomially on parameter {node.name!r}")
        elif node.op == "ref":
            scope(definitions[node.name], active, template)
        else:
            for child in node.args:
                scope(child, active, template)
        checked.add(key)

    for node in definitions.values():
        scope(node, None, True)
    scope(program.body, None, False)


def validate_program(program: TargetProgram, observation: Sequence[str]) -> None:
    """Validate coordinates and closed scalar components, without evaluation."""
    if not isinstance(program, TargetProgram):
        raise TargetError("expected a TargetProgram")
    if isinstance(observation, (str, bytes)) or not isinstance(observation, Sequence):
        raise TargetError("observation must be a sequence of coordinate names")
    for name in observation:
        _name(name, "observation coordinate")
    declared = set(observation)
    if len(declared) != len(observation):
        raise TargetError("observation contains duplicate coordinates")
    definitions = _check_program(program)
    if declared.intersection(definitions):
        raise TargetError("definition names cannot share the observation coordinate namespace")
    for law in program.laws:
        if law.name in declared:
            raise TargetError("law names conflict with the observation coordinate namespace")
        missing = set(law.coords).difference(declared)
        if missing:
            raise TargetError(f"fixed law {law.name!r} contains undeclared observation coordinates: "
                              + ", ".join(sorted(missing)))

    def inspect(node: Node) -> None:
        if node.op == "coord" and node.name not in declared:
            raise TargetError(f"undeclared observation coordinate {node.name!r}")
        if node.op == "expectation" and not set(node.over).issubset(declared):
            raise TargetError("expectation over contains undeclared observation coordinates")
        if node.op == "conditional_expectation" and not set(node.given).issubset(declared):
            raise TargetError("conditional expectation given contains undeclared observation coordinates")
        for child in node.args:
            inspect(child)

    for node in (*definitions.values(), program.body):
        inspect(node)
    _validate_root_syntax(program, definitions, declared)
    free = node_dependencies(program.body, program.definitions, program.laws).free_coordinates
    if free:
        prefix = ("final target must be scalar; free coordinates: " if program.version == 1
                  else "final target must have closed scalar components; free coordinates: ")
        raise TargetError(prefix + ", ".join(sorted(free)))
