"""Syntax contracts for conditioning on declared observation coordinates."""
from __future__ import annotations

import json
from dataclasses import FrozenInstanceError

import pytest

from autoeif.target import (
    Node,
    TargetError,
    node_dependencies,
    parse_program,
    validate_program,
)


def _coord(name):
    return {"op": "coord", "name": name}


def _conditional(body=None, given=None):
    return {"op": "conditional_expectation", "body": _coord("Y") if body is None else body,
            "given": ["X"] if given is None else given, "law": "P"}


def _expectation(body, over=None):
    return {"op": "expectation", "body": body,
            "over": ["X"] if over is None else over, "law": "P"}


def _program(body, definitions=None):
    return {"version": 1, "definitions": {} if definitions is None else definitions,
            "body": body}


def test_conditional_syntax_roundtrip_under_outer_marginal_expectation():
    data = _program(_expectation({"op": "pow", "base": _conditional(), "power": 2}))
    target = parse_program(data)
    validate_program(target, ["X", "Y"])
    assert target.to_dict() == data
    assert parse_program(json.dumps(target.to_dict())) == target
    conditional = target.body.args[0].args[0]
    assert conditional.op == "conditional_expectation"
    assert conditional.given == ("X",)
    assert conditional.over == ()
    assert conditional.args[0].name == "Y"
    assert target.free_coordinates() == frozenset()
    assert target.dependencies().law_dependent
    assert target.describe() == "E_P[(E_P[Y | X])^2; over X]"


def test_given_order_is_canonical_but_old_marginal_over_order_is_preserved():
    first = parse_program(_program(_conditional(given=["Z", "X"])))
    second = parse_program(_program(_conditional(given=["X", "Z"])))
    assert first == second
    assert first.body.given == ("X", "Z")
    assert first.to_dict()["body"]["given"] == ["X", "Z"]
    old = parse_program(_program(_expectation(_coord("Y"), ["Z", "Y", "X"])))
    assert old.body.over == ("Z", "Y", "X")
    assert old.to_dict()["body"]["over"] == ["Z", "Y", "X"]
    assert "given" not in old.to_dict()["body"]


def test_direct_conditional_nodes_own_immutable_canonical_given():
    node = Node("conditional_expectation", args=(Node("coord", name="Y"),),
                given=("Z", "X"))
    assert node.given == ("X", "Z")
    with pytest.raises(FrozenInstanceError):
        node.given = ("Y",)
    with pytest.raises(TargetError, match="immutable"):
        Node("conditional_expectation", args=(Node("coord", name="Y"),), given=["X"])


def test_conditional_parser_copies_input_given_list():
    data = _program(_conditional(given=["Z", "X"]))
    target = parse_program(data)
    data["body"]["given"].append("Y")
    assert target.body.given == ("X", "Z")


@pytest.mark.parametrize("body", [
    {"op": "const", "value": 1},
    _coord("Y"),
    {"op": "mul", "args": [_coord("Y"), _coord("Z")]},
    _expectation(_coord("Y"), ["Y"]),
    _conditional(given=["Z"]),
])
def test_conditional_body_rebinds_all_observations_with_exact_conservative_free_given(body):
    target = parse_program(_program(_conditional(body)))
    dependencies = target.dependencies()
    assert dependencies.free_coordinates == frozenset({"X"})
    assert dependencies.law_dependent
    with pytest.raises(TargetError, match="scalar.*X"):
        validate_program(target, ["X", "Y", "Z"])
    scalar = parse_program(_program(_expectation(_conditional(body))))
    validate_program(scalar, ["X", "Y", "Z"])


def test_conditional_definition_is_current_scope_syntax_inside_expectation():
    definitions = {
        "regression": _conditional({"op": "ref", "name": "integrand"}),
        "integrand": {"op": "mul", "args": [_coord("Y"), _coord("Z")]},
    }
    target = parse_program(_program(_expectation({
        "op": "pow", "base": {"op": "ref", "name": "regression"}, "power": 2,
    }), definitions))
    validate_program(target, ["X", "Y", "Z"])
    regression = dict(target.definitions)["regression"]
    dependencies = node_dependencies(regression, target.definitions)
    assert dependencies.free_coordinates == frozenset({"X"})
    assert dependencies.law_dependent
    assert target.free_coordinates() == frozenset()


@pytest.mark.parametrize("given", [[], ["X", "X"], "X", None, [True], [1],
                                  [""], ["X=0"], [{"name": "X", "equals": 0}],
                                  ["X()"], ["_X"]])
def test_given_requires_explicit_nonempty_unique_coordinate_names(given):
    data = _conditional()
    data["given"] = given
    with pytest.raises(TargetError):
        parse_program(_program(data))


@pytest.mark.parametrize("field,value", [
    ("over", ["Y"]), ("event", {"X": 0}), ("events", [{"X": 0}]),
    ("args", [_coord("Y")]), ("name", "regression"), ("extra", True),
])
def test_conditional_fields_reject_marginal_binders_events_and_extras(field, value):
    data = _conditional()
    data[field] = value
    with pytest.raises(TargetError, match="exactly"):
        parse_program(_program(data))


@pytest.mark.parametrize("field", ["body", "given", "law"])
def test_conditional_fields_are_required(field):
    data = _conditional()
    del data[field]
    with pytest.raises(TargetError, match="exactly"):
        parse_program(_program(data))


@pytest.mark.parametrize("law", ["Q", "P0", None, True, {"name": "P"}])
def test_conditional_law_is_explicit_current_P_only(law):
    data = _conditional()
    data["law"] = law
    with pytest.raises(TargetError, match="law must be P"):
        parse_program(_program(data))


def test_undeclared_given_and_body_coordinates_are_rejected_even_in_unused_definitions():
    scalar = _expectation(_conditional())
    with pytest.raises(TargetError, match="given.*undeclared"):
        validate_program(parse_program(_program(_conditional())), ["Y"])
    with pytest.raises(TargetError, match="undeclared.*Y"):
        validate_program(parse_program(_program(scalar)), ["X"])
    unused = parse_program(_program({"op": "const", "value": 1}, {
        "unused": _conditional(given=["Z"]),
    }))
    with pytest.raises(TargetError, match="given.*undeclared"):
        validate_program(unused, ["X", "Y"])


def test_scalar_final_constraint_integrates_every_given_coordinate():
    partial = parse_program(_program(_expectation(_conditional(given=["X", "Z"]))))
    with pytest.raises(TargetError, match="scalar.*Z"):
        validate_program(partial, ["X", "Y", "Z"])
    full = parse_program(_program(_expectation(_conditional(given=["Z", "X"]), ["X", "Z"])))
    validate_program(full, ["X", "Y", "Z"])


@pytest.mark.parametrize("op", ["const", "coord", "ref", "add", "pow", "expectation"])
def test_given_cannot_be_attached_to_existing_node_kinds(op):
    args = ()
    kwargs = {}
    if op in {"coord", "ref"}:
        kwargs["name"] = "Y"
    if op in {"add", "pow", "expectation"}:
        args = (Node("const"),) * (2 if op == "add" else 1)
    if op == "expectation":
        kwargs["over"] = ("Y",)
    with pytest.raises(TargetError, match="cannot carry conditioning"):
        Node(op, args=args, given=("X",), **kwargs)


def test_conditional_node_arity_and_coordinate_resources_are_bounded():
    with pytest.raises(TargetError, match="arity"):
        Node("conditional_expectation", given=("X",))
    with pytest.raises(TargetError, match="arity"):
        Node("conditional_expectation", args=(Node("const"), Node("const")), given=("X",))
    with pytest.raises(TargetError, match="resource limit"):
        parse_program(_program(_conditional(given=[f"X{i}" for i in range(257)])))
