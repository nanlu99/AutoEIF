"""Versioned fixed-shape syntax; shape acceptance supplies no matrix theorem."""
from __future__ import annotations

import json
from copy import deepcopy

import pytest

from autoeif.target import (
    Node,
    TargetError,
    TargetProgram,
    component_programs,
    node_dependencies,
    parse_program,
    target_shape,
    validate_program,
)


def _const(value=1):
    return {"op": "const", "value": value}


def _stack(shape=(2, 2), entries=None):
    return {"op": "stack", "shape": list(shape),
            "args": [_const(k + 1) for k in range(shape[0] * shape[1])]
            if entries is None else entries}


def _program(body, definitions=None, version=2):
    return {"version": version, "definitions": {} if definitions is None else definitions,
            "body": body}


def test_v1_scalar_bytes_description_and_component_identity_are_unchanged():
    data = {"version": 1, "definitions": {}, "body": {
        "op": "expectation", "body": {"op": "coord", "name": "Y"},
        "over": ["Y"], "law": "P"}}
    source = parse_program(data)
    assert source.to_dict() == data
    assert json.dumps(source.to_dict(), sort_keys=True, separators=(",", ":")) == (
        '{"body":{"body":{"name":"Y","op":"coord"},"law":"P",'
        '"op":"expectation","over":["Y"]},"definitions":{},"version":1}')
    assert source.describe() == "E_P[Y; over Y]"
    assert source.body.shape == ()
    assert target_shape(source) == ()
    assert component_programs(source)[0] is source
    scalar_v2 = parse_program(_program(_const()))
    assert component_programs(scalar_v2)[0] is scalar_v2


@pytest.mark.parametrize("shape", [(1, 1), (1, 4), (2, 3), (4, 1), (4, 4)])
def test_v2_explicit_stack_roundtrip_and_no_squeeze(shape):
    source = parse_program(_program(_stack(shape)))
    assert source.version == 2
    assert source.body.shape == shape
    assert target_shape(source) == shape
    assert parse_program(json.dumps(source.to_dict())) == source
    validate_program(source, ["Y"])
    assert len(component_programs(source)) == shape[0] * shape[1]
    assert "stack" in source.describe()


@pytest.mark.parametrize("shape", [[], [1], [1, 2, 3], [0, 2], [2, 0], [-1, 2],
                                  [5, 1], [1, 5], [True, 1], [1, False], [1.0, 1],
                                  ["2", 1], [10 ** 1000, 1], "2,2", None])
def test_malformed_or_oversized_shapes_are_rejected(shape):
    data = _program(_stack())
    data["body"]["shape"] = shape
    with pytest.raises(TargetError, match="shape"):
        parse_program(data)


def test_stack_fields_arity_and_immutable_shape_are_strict():
    for entries in ([], [_const()], [_const()] * 5):
        with pytest.raises(TargetError, match="row-major shape"):
            parse_program(_program(_stack(entries=entries)))
    with pytest.raises(TargetError, match="exactly these fields"):
        parse_program(_program({"op": "transpose", "shape": [2, 2], "args": [_stack()]}))
    with pytest.raises(TargetError, match="immutable"):
        Node("stack", args=(Node("const"),), shape=[1, 1])
    with pytest.raises(TargetError, match="only stack"):
        Node("const", shape=(1, 1))
    with pytest.raises(TargetError, match="flattened"):
        parse_program(_program(_stack((1, 1), [_stack((1, 1))])))


def test_v1_cannot_smuggle_matrix_nodes_and_v2_rejects_unknown_fields():
    with pytest.raises(TargetError, match="version 2"):
        parse_program(_program(_stack(), version=1))
    for extra in ("broadcast", "squeeze", "layout"):
        data = _program(_stack())
        data["body"][extra] = True
        with pytest.raises(TargetError, match="exactly these fields"):
            parse_program(data)


@pytest.mark.parametrize("op,arguments", [
    ("add", [_stack(), _const()]), ("sub", [_stack(), _stack((2, 1))]),
    ("mul", [_stack(), _const(2)]), ("div", [_stack(), _const(2)]),
    ("pow", None), ("transpose", [_const()]), ("outer", [_stack((1, 2)), _stack((2, 1))]),
    ("outer", [_const(), _stack((2, 1))]), ("matmul", [_stack((2, 3)), _stack((2, 1))]),
    ("matmul", [_const(), _stack((1, 1))]), ("trace", [_stack((2, 3))]),
])
def test_shape_mismatches_and_scalar_only_arithmetic_are_not_broadcast(op, arguments):
    body = {"op": op, "args": arguments} if op != "pow" else {
        "op": "pow", "base": _stack((1, 1)), "power": 2}
    with pytest.raises(TargetError):
        parse_program(_program(body))


@pytest.mark.parametrize("op,arity", [("transpose", 0), ("transpose", 2), ("trace", 2),
                                     ("outer", 1), ("outer", 3), ("matmul", 1)])
def test_matrix_arities_are_explicit(op, arity):
    with pytest.raises(TargetError, match="arity"):
        parse_program(_program({"op": op, "args": [_stack()] * arity}))


def test_linear_solve_m1b_shape_is_accepted_but_arity_remains_strict():
    source = parse_program(_program({"op": "linear_solve", "args": [_stack(), _stack((2, 1))]}))
    assert target_shape(source) == (2, 1)
    with pytest.raises(TargetError, match="arity"):
        Node("linear_solve")


def test_matrix_refs_forward_cycles_and_unused_bad_nodes_use_existing_guards():
    source = parse_program(_program({"op": "ref", "name": "A"}, {
        "A": {"op": "transpose", "args": [{"op": "ref", "name": "B"}]},
        "B": _stack((2, 3)),
    }))
    assert target_shape(source) == (3, 2)
    for definitions, diagnostic in (
        ({"unused": {"op": "ref", "name": "missing"}}, "undefined"),
        ({"A": {"op": "ref", "name": "B"}, "B": {"op": "transpose", "args": [
            {"op": "ref", "name": "A"}]}}, "cyclic"),
        ({"unused": {"op": "add", "args": [_stack(), _const()]}}, "identical shapes"),
    ):
        with pytest.raises(TargetError, match=diagnostic):
            parse_program(_program(_const(), definitions))


def test_dependency_analysis_does_not_construct_an_accidental_v1_matrix_program():
    vector = Node("stack", args=(Node("coord", name="X"), Node("coord", name="Y")), shape=(2, 1))
    conditional = Node("conditional_expectation", args=(vector,), given=("X",))
    dependency = node_dependencies(conditional)
    assert dependency.free_coordinates == frozenset({"X"})
    assert dependency.law_dependent
    source = TargetProgram(2, (), conditional)
    with pytest.raises(TargetError, match="closed scalar components.*X"):
        validate_program(source, ["X", "Y"])


def test_global_component_budget_is_checked_before_expansion():
    body = {"op": "ref", "name": "A"}
    for _ in range(4):
        body = {"op": "matmul", "args": [body, {"op": "ref", "name": "A"}]}
    with pytest.raises(TargetError, match="scalar-component expansion.*4096"):
        parse_program(_program(body, {"A": _stack((4, 4))}))


def test_generated_scalar_program_retains_existing_stored_resource_cap():
    ref_a, ref_b = {"op": "ref", "name": "A"}, {"op": "ref", "name": "B"}
    source = parse_program(_program({"op": "trace", "args": [{"op": "ref", "name": "C"}]}, {
        "A": _stack((4, 4)), "B": {"op": "matmul", "args": [ref_a, ref_a]},
        "C": {"op": "matmul", "args": [ref_b, ref_a]},
    }))
    original = deepcopy(source.to_dict())
    with pytest.raises(TargetError, match="scalar-component construction.*256-stored"):
        component_programs(source)
    assert source.to_dict() == original
