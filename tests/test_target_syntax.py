"""Primitive contracts of bounded target arithmetic."""
from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from fractions import Fraction

import pytest

from autoeif.target import (
    Node,
    TargetError,
    TargetProgram,
    node_dependencies,
    parse_program,
    validate_program,
)


def coord(name="Y"):
    return {"op": "coord", "name": name}


def const(value=1):
    return {"op": "const", "value": value}


def expect(body, over=None):
    return {"op": "expectation", "body": body,
            "over": ["Y"] if over is None else over, "law": "P"}


def program(body=None, definitions=None):
    return {"version": 1, "definitions": {} if definitions is None else definitions,
            "body": expect(coord()) if body is None else body}


def test_mean_roundtrip_and_readable_scope():
    target = parse_program(program())
    validate_program(target, ["Y"])
    assert target.to_dict() == program()
    assert parse_program(json.dumps(target.to_dict())) == target
    assert target.describe() == "E_P[Y; over Y]"
    assert target.free_coordinates() == frozenset()
    assert target.dependencies().law_dependent


def test_arithmetic_over_reusable_moments_remains_law_dependent():
    definitions = {
        "mu": expect(coord()),
        "second": expect({"op": "pow", "base": coord(), "power": 2}),
    }
    body = {"op": "sub", "args": [
        {"op": "ref", "name": "second"},
        {"op": "pow", "base": {"op": "ref", "name": "mu"}, "power": 2},
    ]}
    target = parse_program(program(body, definitions))
    validate_program(target, ["Y"])
    assert target.dependencies().law_dependent
    assert target.dependencies().free_coordinates == frozenset()
    assert dict(target.definitions)["mu"].op == "expectation"
    assert "mu := E_P[Y; over Y]" in target.describe()


def test_expectation_holds_other_coordinates_and_removes_only_explicit_binders():
    product = {"op": "mul", "args": [coord("X"), coord("Y")]}
    inner = parse_program(program(expect(product, ["Y"])))
    assert inner.free_coordinates() == frozenset({"X"})
    with pytest.raises(TargetError, match="scalar.*X"):
        validate_program(inner, ["X", "Y"])
    outer = parse_program(program(expect(expect(product, ["Y"]), ["X"])))
    validate_program(outer, ["X", "Y"])
    assert not outer.free_coordinates()


def test_reference_under_binder_retains_dependency():
    target = parse_program(program(expect({"op": "ref", "name": "product"}), {
        "product": {"op": "mul", "args": [coord("X"), coord("Y")]},
    }))
    assert target.free_coordinates() == frozenset({"X"})
    dependencies = node_dependencies(dict(target.definitions)["product"], target.definitions)
    assert dependencies.free_coordinates == frozenset({"X", "Y"})
    assert not dependencies.law_dependent


def test_constant_is_fixed_but_constant_expectation_retains_law_provenance():
    fixed = parse_program(program(const("2/3")))
    validate_program(fixed, ["Y"])
    assert not fixed.dependencies().law_dependent
    integrated = parse_program(program(expect(const("2/3"))))
    validate_program(integrated, ["Y"])
    assert integrated.dependencies().law_dependent


@pytest.mark.parametrize("value,expected", [(0, "0"), (-2, "-2"),
                                          ("6/8", "3/4"), ("-10/3", "-10/3"),
                                          ("+2", "2"), ("2/-3", "-2/3"),
                                          ("-2/-3", "2/3"), ("9" * 128, "9" * 128)])
def test_exact_rationals_are_normalized_as_strings(value, expected):
    target = parse_program(program(const(value)))
    assert target.body.value == Fraction(expected)
    assert target.to_dict()["body"]["value"] == expected
    assert parse_program(target.to_dict()) == target


def test_parser_copies_mutable_input_into_owned_immutable_syntax():
    data = program(expect({"op": "add", "args": [coord(), const(2)]}))
    target = parse_program(data)
    data["body"]["over"].append("X")
    data["body"]["body"]["args"].append(const(7))
    assert target.body.over == ("Y",)
    assert len(target.body.args[0].args) == 2
    assert isinstance(target.definitions, tuple)
    with pytest.raises(FrozenInstanceError):
        target.body.op = "ref"
    with pytest.raises(TargetError, match="immutable"):
        Node("expectation", args=(Node("coord", name="Y"),), over=["Y"])


@pytest.mark.parametrize("value", [True, False, 1.25, float("nan"), float("inf"),
                                   "NaN", "1.5", "1e3", "1/0", "-1/0", "1 / 2",
                                   "9" * 129, 10 ** 128, "1/" + "9" * 129,
                                   {"numerator": 1, "denominator": 2}, None])
def test_invalid_constants_are_refused(value):
    with pytest.raises(TargetError):
        parse_program(program(const(value)))


@pytest.mark.parametrize("name", ["", "_Y", "Y-Z", "Y.x", "Y()", "Y star", "1Y",
                                  "Y" * 65, "é", None, True])
def test_invalid_coordinate_and_definition_names_are_refused(name):
    with pytest.raises(TargetError):
        parse_program(program(expect(coord(name))))
    with pytest.raises(TargetError):
        parse_program(program(const(), {name: const()}))


@pytest.mark.parametrize("data", [
    {}, {"version": 1, "body": const()},
    {"version": 1, "definitions": {}, "body": const(), "unknown": 1},
    {"version": True, "definitions": {}, "body": const()},
    {"version": 3, "definitions": {}, "body": const()},
    {"version": 1, "definitions": [], "body": const()},
    program({"op": "const", "value": 1, "args": []}),
    program({"op": "coord", "name": "Y", "value": 1}),
    program({"op": "add", "args": [const(), const()], "extra": "ignored?"}),
    program({"op": "pow", "base": const(), "power": 2, "args": []}),
    program({"op": "expectation", "body": coord(), "over": ["Y"]}),
    program({"op": "expectation", "body": coord(), "law": "P"}),
    program({"op": "expectation", "body": coord(), "over": ["Y"],
             "law": "P", "given": ["X"]}),
    program({"op": "expectation", "body": coord(), "over": ["Y"], "law": "Q"}),
    program(expect(coord(), [])), program(expect(coord(), ["Y", "Y"])),
    program(expect(coord(), "Y")), program(None, {"unused": []}),
])
def test_strict_fields_and_explicit_expectation_scope(data):
    with pytest.raises(TargetError):
        parse_program(data)


@pytest.mark.parametrize("op,arity", [("add", 0), ("add", 1), ("mul", 1),
                                     ("sub", 0), ("sub", 1), ("sub", 3),
                                     ("div", 1), ("div", 3)])
def test_arithmetic_arities_are_exact(op, arity):
    with pytest.raises(TargetError, match="arity"):
        parse_program(program({"op": op, "args": [const()] * arity}))


@pytest.mark.parametrize("power", [True, 1.0, "2", -9, 9, None])
def test_exponents_are_bounded_integers(power):
    with pytest.raises(TargetError, match="power"):
        parse_program(program({"op": "pow", "base": const(), "power": power}))


@pytest.mark.parametrize("power", [-8, 0, 8])
def test_supported_exponent_edges(power):
    target = parse_program(program({"op": "pow", "base": const(2), "power": power}))
    validate_program(target, ["Y"])
    assert target.body.power == power


@pytest.mark.parametrize("op", ["root", "condexp", "call",
                                "python", "integral", "sin"])
def test_unsupported_language_extensions_are_refused_precisely(op):
    diagnostic = "exactly these fields" if op == "root" else "unsupported target operator"
    with pytest.raises(TargetError, match=diagnostic):
        parse_program(program({"op": op}))


def test_untrusted_text_is_not_an_expression_language():
    with pytest.raises(TargetError):
        parse_program(program(const("__import__('os').system('echo bad')")))
    with pytest.raises(TargetError, match="JSON"):
        parse_program("E_P[Y]")


@pytest.mark.parametrize("text", [
    '{"version":1,"version":1,"definitions":{},"body":{"op":"const","value":1}}',
    '{"version":1,"definitions":{"a":{"op":"const","value":1},'
    '"a":{"op":"const","value":2}},"body":{"op":"const","value":1}}',
    '{"version":1,"definitions":{},"body":{"op":"const","value":1,"value":2}}',
])
def test_json_duplicate_fields_and_definitions_are_refused(text):
    with pytest.raises(TargetError, match="duplicate"):
        parse_program(text)


def test_undefined_and_cyclic_references_are_rejected_even_if_unused():
    with pytest.raises(TargetError, match="undefined"):
        parse_program(program(const(), {"unused": {"op": "ref", "name": "missing"}}))
    with pytest.raises(TargetError, match="cyclic"):
        parse_program(program(const(), {
            "a": {"op": "ref", "name": "b"}, "b": {"op": "ref", "name": "a"},
        }))
    with pytest.raises(TargetError, match="cyclic"):
        parse_program(program(const(), {"a": {"op": "ref", "name": "a"}}))


def test_forward_references_are_valid_acyclic_reusable_syntax():
    target = parse_program(program({"op": "ref", "name": "first"}, {
        "first": {"op": "ref", "name": "second"}, "second": expect(coord()),
    }))
    validate_program(target, ["Y"])
    assert target.dependencies().law_dependent


def test_observation_and_all_unused_definitions_are_validated():
    target = parse_program(program(const(), {"unused": coord("X")}))
    with pytest.raises(TargetError, match="undeclared.*X"):
        validate_program(target, ["Y"])
    with pytest.raises(TargetError, match="undeclared"):
        validate_program(parse_program(program(expect(const(), ["X"]))), ["Y"])
    with pytest.raises(TargetError, match="duplicate"):
        validate_program(parse_program(program()), ["Y", "Y"])
    with pytest.raises(TargetError, match="sequence"):
        validate_program(parse_program(program()), "Y")


def test_definition_and_coordinate_names_cannot_be_ambiguous():
    with pytest.raises(TargetError, match="conflicts"):
        parse_program(program(expect(coord()), {"Y": const()}))
    target = parse_program(program(const(), {"Y": const()}))
    with pytest.raises(TargetError, match="namespace"):
        validate_program(target, ["Y"])
    with pytest.raises(TargetError, match="duplicate"):
        TargetProgram(1, (("mu", Node("const")), ("mu", Node("const"))), Node("const"))


def test_resource_limits_count_nodes_and_depth_before_processing():
    with pytest.raises(TargetError, match="256-node"):
        parse_program(program({"op": "add", "args": [const()] * 256}))
    body = const()
    for _ in range(32):
        body = {"op": "pow", "base": body, "power": 1}
    with pytest.raises(TargetError, match="32-depth"):
        parse_program(program(body))
    with pytest.raises(TargetError, match="input resource"):
        parse_program(" " * 131073)


def test_reference_expansion_is_bounded_without_materializing_it():
    definitions = {"a0": const()}
    for i in range(1, 13):
        previous = {"op": "ref", "name": f"a{i - 1}"}
        definitions[f"a{i}"] = {"op": "add", "args": [previous, previous]}
    with pytest.raises(TargetError, match="expansion"):
        parse_program(program({"op": "ref", "name": "a12"}, definitions))


def test_reference_expanded_depth_is_bounded_even_when_each_definition_is_shallow():
    definitions = {"a0": const()}
    for i in range(1, 33):
        definitions[f"a{i}"] = {"op": "ref", "name": f"a{i - 1}"}
    with pytest.raises(TargetError, match="32-depth"):
        parse_program(program(const(), definitions))
