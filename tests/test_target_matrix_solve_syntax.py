"""linear_solve shape syntax and source-domain records; acceptance supplies no theorem."""
from __future__ import annotations

import json
from dataclasses import FrozenInstanceError

import pytest
from test_target_matrix_syntax import _const, _program, _stack

from autoeif.target import (
    Node,
    TargetError,
    component_programs,
    node_dependencies,
    parse_program,
    solve_requirements,
    target_shape,
    validate_program,
)


def _solve(a=None, b=None):
    return {"op": "linear_solve", "args": [
        _stack((2, 2)) if a is None else a, _stack((2, 1)) if b is None else b]}


@pytest.mark.parametrize("n,k", [(1, 1), (1, 4), (2, 1), (2, 4), (3, 1), (3, 2)])
def test_linear_solve_shape_multirhs_roundtrip_and_dependency(n, k):
    source = parse_program(_program(_solve(_stack((n, n)), _stack((n, k)))))
    assert target_shape(source) == (n, k)
    assert parse_program(json.dumps(source.to_dict())) == source
    validate_program(source, ("Y",))
    assert source.body.to_dict()["op"] == "linear_solve"
    assert node_dependencies(source.body) == source.dependencies()
    assert len(component_programs(source)) == n * k


@pytest.mark.parametrize("a,b", [
    (_const(), _stack((1, 1))), (_stack((1, 1)), _const()),
    (_stack((2, 3)), _stack((2, 1))), (_stack((2, 2)), _stack((1, 2))),
    (_stack((3, 3)), _stack((2, 2))),
])
def test_linear_solve_requires_square_a_and_matching_explicit_rhs(a, b):
    with pytest.raises(TargetError, match=r"linear_solve requires A\(n,n\) and b\(n,k\)"):
        parse_program(_program(_solve(a, b)))


def test_linear_solve_version_arity_and_fields_remain_closed():
    with pytest.raises(TargetError, match="version 2"):
        parse_program(_program(_solve(), version=1))
    for args in ([], [_stack()], [_stack(), _stack(), _stack()]):
        with pytest.raises(TargetError, match="arity"):
            parse_program(_program({"op": "linear_solve", "args": args}))
    for key, value in (("shape", [2, 1]), ("pivot", "first"), ("broadcast", True)):
        data = _solve()
        data[key] = value
        with pytest.raises(TargetError, match="exactly these fields"):
            parse_program(_program(data))
    with pytest.raises(TargetError, match="only stack"):
        Node("linear_solve", args=(Node("const"), Node("const")), shape=(1, 1))


def test_linear_solve_three_dimensional_transpose_trace_is_scalarized():
    solve = _solve(_stack((3, 3)), _stack((3, 3)))
    source = parse_program(_program({"op": "trace", "args": [
        {"op": "transpose", "args": [solve]}]}))
    assert target_shape(source) == ()
    assert len(component_programs(source)) == 1
    assert component_programs(source)[0].version == 1


def test_large_solve_is_refused_by_expansion_budget_before_scalar_construction():
    # Axis syntax is bounded at four, but dense 16-output solve expansion is
    # larger than the 4096-node global scalar-tree budget.
    with pytest.raises(TargetError, match="4096.*resource limit"):
        parse_program(_program(_solve(_stack((4, 4)), _stack((4, 4)))))


def test_source_requirements_are_reachable_immutable_and_callsite_scoped():
    solve = _solve()
    ref = {"op": "ref", "name": "solution"}
    moving = {"op": "expectation", "over": ["X"], "law": "P", "body": ref}
    fixed = {"op": "expectation", "over": ["X"], "law": "Q", "body": ref}
    data = _program({"op": "add", "args": [moving, fixed]},
                    {"solution": solve, "unused": _solve()})
    data["laws"] = {"Q": {"kind": "fixed_finite", "coordinates": ["X"],
                            "support": [[0], [1]], "weights": ["1/4", "3/4"]}}
    source = parse_program(data)
    requirements = solve_requirements(source)
    assert len(requirements) == 2
    assert tuple(item.scopes[0].law for item in requirements) == ("P", "Q")
    assert requirements[0].source_path != requirements[1].source_path
    assert all(item.source_path[-2:] == ("ref", "solution") for item in requirements)
    assert all(item.matrix == dict(source.definitions)["solution"].args[0]
               for item in requirements)
    record = requirements[1].to_dict()
    assert record["condition"] == "det(A) != 0"
    assert record["scopes"][0]["over"] == ["X"]
    assert record["scopes"][0]["law"] == "Q"
    assert json.loads(json.dumps(record)) == record
    with pytest.raises(FrozenInstanceError):
        requirements[0].source_path = ()
    with pytest.raises(FrozenInstanceError):
        requirements[0].scopes[0].law = "R"


def test_requirement_retains_nested_conditional_scope_and_typed_matrix_ref():
    data = _program({"op": "expectation", "over": ["X"], "law": "P", "body": {
        "op": "conditional_expectation", "given": ["X"], "law": "P", "body":
        _solve({"op": "ref", "name": "A"})}}, {"A": _stack((2, 2))})
    source = parse_program(data)
    requirement, = solve_requirements(source)
    assert tuple(scope.op for scope in requirement.scopes) == (
        "expectation", "conditional_expectation")
    assert requirement.to_dict()["scopes"][1]["given"] == ["X"]
    assert requirement.to_dict()["matrix"] == {"op": "ref", "name": "A"}
    # Unused syntax stays in the original source hash, not its domain ledger.
    unused = parse_program(_program(_const(), {"unused": _solve()}))
    assert solve_requirements(unused) == ()
