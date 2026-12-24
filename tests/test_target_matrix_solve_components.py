"""Generic solve components use the existing scalar AST/interpreter.

Known solutions and direct finite sums are independent controls, not a second
solver/compiler or a case-specific statistical formula. Domain checking of the
original source remains a separate interpreter/public-pipeline responsibility.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from fractions import Fraction as F

import pytest
from test_target_matrix_components import (
    ToyLaw,
    _all_nodes,
    _two_point_law,
    _values,
)
from test_target_matrix_components import (
    _const as c,
)
from test_target_matrix_components import (
    _coord as x,
)
from test_target_matrix_components import (
    _expect as e,
)
from test_target_matrix_components import (
    _program as program,
)
from test_target_matrix_components import (
    _ref as ref,
)
from test_target_matrix_components import (
    _stack as stack,
)

from autoeif.target import (
    FixedLaw,
    Node,
    TargetError,
    component_programs,
    parse_program,
    solve_requirements,
    target_shape,
    validate_program,
)
from autoeif.target_eval import TargetUndefined


def solve(a, b):
    return Node("linear_solve", args=(a, b))


def matrix(rows):
    return stack(tuple(c(value) for row in rows for value in row), (len(rows), len(rows[0])))


def test_generic_zero_leading_pivot_two_dimensional_multiple_rhs():
    a = matrix(((0, 2), (3, 4)))
    b = matrix(((6, 10), (15, 14)))
    source = program(solve(a, b))
    assert target_shape(source) == (2, 2)
    assert _values(source, _two_point_law()) == (1, -2, 3, 5)
    for component in component_programs(source):
        assert component.version == 1 and target_shape(component) == ()
        assert parse_program(component.to_dict()) == component
        # Only the determinant denominator: never a leading pivot/minor.
        assert sum(node.op == "div" for node in _all_nodes(component)) == 1
        assert all(node.op != "linear_solve" and not node.shape for node in _all_nodes(component))


def test_generic_nonsymmetric_three_dimensional_system_and_shared_refs():
    a_rows = ((0, 2, 1), (1, 0, 3), (4, 1, 2))
    answers = ((2, -1), (-1, 3), (3, 2))
    # Construct RHS directly from a chosen independent exact solution.
    rhs = tuple(tuple(sum(a_rows[i][r] * answers[r][j] for r in range(3))
                      for j in range(2)) for i in range(3))
    source = program(solve(matrix(a_rows), matrix(rhs)))
    assert _values(source, _two_point_law()) == tuple(v for row in answers for v in row)
    components = component_programs(source)
    assert len(components) == 6
    assert components[0].definitions == components[-1].definitions
    assert any(node.op == "ref" for node in _all_nodes(components[0]))
    assert len(solve_requirements(source)) == 1


def test_p_dependent_coefficients_and_rhs_recompute_at_each_law():
    mu, second = e(x("Y"), ("Y",)), e(Node("pow", args=(x("Y"),), power=2), ("Y",))
    a = stack((c(1), ref("mu"), c(0), c(2)), (2, 2))
    b = stack((second, ref("mu")), (2, 1))
    source = program(solve(a, b), (("mu", mu),))
    first = ToyLaw(("Y",), ((F(1),), (F(3),)), (F(1, 3), F(2, 3)))
    second_law = ToyLaw(first.coords, first.support, (F(2, 3), F(1, 3)))
    assert _values(source, first) == (F(65, 18), F(7, 6))
    assert _values(source, second_law) == (F(41, 18), F(5, 6))
    assert all(component.dependencies().law_dependent for component in component_programs(source))


def test_conditional_rhs_keeps_current_p_inside_fixed_law_with_hygienic_refs():
    q = FixedLaw("Q", ("X",), ((F(0),), (F(1),)), (F(1, 4), F(3, 4)))
    m = Node("conditional_expectation", args=(x("Y"),), given=("X",))
    definitions = (("conditional_mean", m), ("A", matrix(((0, 1), (1, 0)))),
                   ("b", stack((ref("conditional_mean"), x("X")), (2, 1))))
    source = program(e(solve(ref("A"), ref("b")), ("X",), "Q"), definitions, (q,))
    law = ToyLaw(("X", "Y"), ((F(0), F(0)), (F(0), F(3)), (F(1), F(0)), (F(1), F(3))),
                 (F(1, 5), F(3, 10), F(2, 5), F(1, 10)))
    changed = ToyLaw(law.coords, law.support, (F(1, 10), F(2, 5), F(3, 10), F(1, 5)))
    assert _values(source, law) == (F(3, 4), F(9, 10))
    assert _values(source, changed) == (F(3, 4), F(3, 2))
    components = component_programs(source, reserved_names=("X", "Y", "M1C0"))
    for component in components:
        assert "M1C0" not in dict(component.definitions)
        assert component.laws == (q,)
        validate_program(component, ("X", "Y", "M1C0"))
    assert components == component_programs(source, reserved_names=("X", "Y", "M1C0"))
    requirement, = solve_requirements(source)
    assert requirement.scopes[0].law == "Q"


def test_alpha_renaming_and_scalar_compositions_do_not_change_solve_order():
    source = program(solve(matrix(((0, 2), (3, 4))), stack((e(x("Y"), ("Y",)), c(1)), (2, 1))))
    renamed = program(solve(matrix(((0, 2), (3, 4))), stack((e(x("V"), ("V",)), c(1)), (2, 1))))
    first = ToyLaw(("Y",), ((F(1),), (F(3),)), (F(1, 3), F(2, 3)))
    second = ToyLaw(("V",), first.support, first.probs)
    assert _values(source, first) == _values(renamed, second)
    assert source.to_dict() != renamed.to_dict()
    inverse = solve(matrix(((0, 2), (3, 4))), matrix(((1, 0), (0, 1))))
    trace = program(Node("trace", args=(inverse,)))
    assert _values(trace, first) == (F(-2, 3),)


def test_singular_zero_rhs_keeps_denominator_and_source_requirement():
    source = program(solve(matrix(((1, 2), (2, 4))), matrix(((0,), (0,)))))
    assert len(solve_requirements(source)) == 1  # No syntax-level invertibility assertion.
    for component in component_programs(source):
        assert component.body.op == "div"
    with pytest.raises(TargetUndefined, match="denominator"):
        _values(source, _two_point_law())


def test_solve_generated_components_keep_existing_256_stored_node_cap():
    def scalar(offset):
        return e(Node("add", args=tuple(c(offset + k) for k in range(14))), ("Y",))

    a = stack(tuple(scalar(k) for k in range(9)), (3, 3))
    b = stack(tuple(scalar(k + 20) for k in range(3)), (3, 1))
    source = program(solve(a, b))  # Stored source fits; generated scalar definitions need not.
    before = source.to_dict()
    with pytest.raises(TargetError, match="256-stored"):
        component_programs(source)
    assert source.to_dict() == before


def _canonical_components(source):
    return json.dumps([component.to_dict() for component in component_programs(
        source, reserved_names=("X", "Y", "M1C0"))], sort_keys=True,
        separators=(",", ":"), ensure_ascii=False)


def _replay_mapping_source():
    # The real public regression declares z,A,b; sorted report JSON reparses
    # A,b,z. Generated component names must not encode that mapping order.
    z = stack((c(1), x("X")), (2, 1))
    a = e(Node("outer", args=(ref("z"), ref("z"))))
    y = stack((x("Y"),), (1, 1))
    b = e(Node("outer", args=(ref("z"), y)))
    return program(solve(ref("A"), ref("b")), (("z", z), ("A", a), ("b", b)))


def test_component_mapping_survives_actual_sorted_json_replay_boundary():
    original = _replay_mapping_source()
    restored = parse_program(json.dumps(original.to_dict(), sort_keys=True))
    assert tuple(name for name, _ in original.definitions) == ("z", "A", "b")
    assert tuple(name for name, _ in restored.definitions) == ("A", "b", "z")
    assert _canonical_components(original) == _canonical_components(restored), (
        "canonical source replay changed ordered scalar child source definitions")


def test_explicit_definition_reordering_does_not_rename_generated_components():
    original = _replay_mapping_source()
    reordered = program(original.body, tuple(reversed(original.definitions)))
    assert json.dumps(original.to_dict(), sort_keys=True) == json.dumps(reordered.to_dict(), sort_keys=True)
    assert _canonical_components(original) == _canonical_components(reordered)


def test_structurally_equal_fresh_nodes_and_shared_nodes_have_same_components():
    moment = e(Node("pow", args=(x("Y"),), power=2), ("Y",))
    # Same mathematical AST, but one construction shares Python objects and
    # JSON necessarily recreates distinct equal nodes at the repeated sites.
    a = stack((moment, c(1), c(0), moment), (2, 2))
    rhs = stack((moment, c(1)), (2, 1))
    shared = program(solve(a, rhs))
    distinct = parse_program(json.dumps(shared.to_dict()))
    assert shared.body.args[0].args[0] is shared.body.args[0].args[3]
    assert distinct.body.args[0].args[0] is not distinct.body.args[0].args[3]
    assert shared.to_dict() == distinct.to_dict()
    assert _canonical_components(shared) == _canonical_components(distinct)
    assert _values(shared, _two_point_law()) == _values(distinct, _two_point_law())


def test_component_mapping_is_deterministic_in_fresh_processes(tmp_path):
    original = _replay_mapping_source()
    expected = _canonical_components(original)
    script = '''import json, sys
from autoeif.target import component_programs, parse_program
source = parse_program(sys.stdin.read())
components = component_programs(source, reserved_names=("X", "Y", "M1C0"))
print(json.dumps([component.to_dict() for component in components],
                 sort_keys=True, separators=(",", ":"), ensure_ascii=False))
'''
    for seed, sorted_keys in (("0", False), ("871", True)):
        completed = subprocess.run(
            [sys.executable, "-c", script], input=json.dumps(original.to_dict(), sort_keys=sorted_keys),
            cwd=tmp_path, env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True, text=True, timeout=60)
        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.strip() == expected
