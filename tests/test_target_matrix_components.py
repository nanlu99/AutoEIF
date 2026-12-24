"""Scalarization preserves ordered algebra, current laws and lexical scopes.

Scalar values use the existing finite-law interpreter, not a matrix evaluator
or a candidate formula. Public matrix differentiation/replay is a separate gate.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import pytest

from autoeif.target import (
    FixedLaw,
    Node,
    TargetError,
    TargetProgram,
    component_programs,
    parse_program,
    target_shape,
    validate_program,
)
from autoeif.target_eval import evaluate_target


@dataclass(frozen=True)
class ToyLaw:
    coords: tuple[str, ...]
    support: tuple[tuple[Fraction, ...], ...]
    probs: tuple[Fraction, ...]


def _const(value):
    return Node("const", value=Fraction(value))


def _coord(name):
    return Node("coord", name=name)


def _ref(name):
    return Node("ref", name=name)


def _stack(entries, shape):
    return Node("stack", args=tuple(entries), shape=shape)


def _expect(body, over=("X", "Y"), law="P"):
    return Node("expectation", args=(body,), over=over, law=law)


def _program(body, definitions=(), laws=()):
    return TargetProgram(2, tuple(definitions), body, tuple(laws))


def _values(source, law):
    return tuple(evaluate_target(component, law) for component in component_programs(source))


def _all_nodes(source):
    pending = [source.body, *(node for _, node in source.definitions)]
    while pending:
        node = pending.pop()
        yield node
        pending.extend(node.args)


def _two_point_law(coords=("X", "Y")):
    return ToyLaw(coords, ((Fraction(0), Fraction(1)), (Fraction(2), Fraction(3))),
                  (Fraction(1, 3), Fraction(2, 3)))


def test_row_major_scalar_components_roundtrip_without_matrix_nodes():
    source = _program(_stack(tuple(_const(k) for k in (2, -3, 5, 7, 11, 13)), (2, 3)))
    before = source.to_dict()
    components = component_programs(source)
    assert tuple(component.body.value for component in components) == (2, -3, 5, 7, 11, 13)
    for component in components:
        assert component.version == 1
        assert target_shape(component) == ()
        assert not any(node.op in {"stack", "transpose", "outer", "matmul", "trace"}
                       or node.shape for node in _all_nodes(component))
        assert parse_program(component.to_dict()) == component
    assert source.to_dict() == before
    assert target_shape(source) == (2, 3)


def test_transpose_trace_and_singleton_keep_source_shape_and_order():
    matrix = _stack(tuple(_const(k) for k in range(1, 7)), (2, 3))
    transposed = _program(Node("transpose", args=(matrix,)))
    assert target_shape(transposed) == (3, 2)
    assert _values(transposed, _two_point_law()) == (1, 4, 2, 5, 3, 6)
    square = _stack(tuple(_const(k) for k in (1, 2, 3, 5)), (2, 2))
    trace = _program(Node("trace", args=(square,)))
    assert target_shape(trace) == ()
    assert len(component_programs(trace)) == 1
    assert component_programs(trace)[0] is not trace
    assert _values(trace, _two_point_law()) == (6,)
    singleton = _program(_stack((_const(7),), (1, 1)))
    assert target_shape(singleton) == (1, 1)
    assert target_shape(component_programs(singleton)[0]) == ()
    assert singleton.body.op == "stack"


def test_matmul_order_is_not_commuted_or_confused_with_outer():
    a = _stack(tuple(_const(k) for k in (1, 2, 3, 4)), (2, 2))
    b = _stack(tuple(_const(k) for k in (5, 6, 7, 8)), (2, 2))
    ab = _program(Node("matmul", args=(a, b)))
    ba = _program(Node("matmul", args=(b, a)))
    assert _values(ab, _two_point_law()) == (19, 22, 43, 50)
    assert _values(ba, _two_point_law()) == (23, 34, 31, 46)
    assert tuple(c.to_dict() for c in component_programs(ab)) != tuple(
        c.to_dict() for c in component_programs(ba))
    left = _stack((_const(1), _const(2)), (2, 1))
    right = _stack((_const(3), _const(5), _const(7)), (3, 1))
    outer = _program(Node("outer", args=(left, right)))
    assert target_shape(outer) == (2, 3)
    assert _values(outer, _two_point_law()) == (3, 5, 7, 6, 10, 14)


def test_same_shape_add_and_subtract_do_not_flatten_operand_meaning():
    a = _stack((_const(1), _const(2)), (2, 1))
    b = _stack((_const(3), _const(5)), (2, 1))
    assert _values(_program(Node("add", args=(a, b))), _two_point_law()) == (4, 7)
    assert _values(_program(Node("sub", args=(a, b))), _two_point_law()) == (-2, -3)


def test_expectation_of_outer_is_not_outer_of_expectations_and_refs_stay_moving():
    z = _stack((_coord("X"), _coord("Y")), (2, 1))
    moment = _program(_expect(Node("outer", args=(_ref("z"), _ref("z")))), (("z", z),))
    product = _program(Node("outer", args=(_ref("mean"), _ref("mean"))),
                       (("z", z), ("mean", _expect(_ref("z")))))
    before = moment.to_dict()
    assert _values(moment, _two_point_law()) == (Fraction(8, 3), 4, 4, Fraction(19, 3))
    assert _values(product, _two_point_law()) == (Fraction(16, 9), Fraction(28, 9),
                                               Fraction(28, 9), Fraction(49, 9))
    changed = ToyLaw(_two_point_law().coords, _two_point_law().support,
                     (Fraction(2, 3), Fraction(1, 3)))
    assert _values(moment, changed) != _values(moment, _two_point_law())
    for component in component_programs(moment):
        validate_program(component, ("X", "Y"))
        assert component.dependencies().law_dependent
        assert any(node.op == "ref" for node in _all_nodes(component))
    assert moment.to_dict() == before


def test_renaming_coordinates_and_matrix_definition_preserves_semantic_order():
    original = _program(_expect(_ref("z")),
                        (("z", _stack((_coord("X"), _coord("Y")), (2, 1))),))
    renamed = _program(_expect(_ref("features"), ("A", "B")),
                       (("features", _stack((_coord("A"), _coord("B")), (2, 1))),))
    assert target_shape(original) == target_shape(renamed) == (2, 1)
    assert _values(original, _two_point_law()) == _values(renamed, _two_point_law(("A", "B")))
    assert original.to_dict() != renamed.to_dict()


def test_conditional_matrix_reference_rebinds_current_p_inside_fixed_average():
    fixed = FixedLaw("Q", ("X",), ((Fraction(0),), (Fraction(1),)),
                     (Fraction(1, 4), Fraction(3, 4)))
    conditional = Node("conditional_expectation", args=(_coord("Y"),), given=("X",))
    source = _program(_expect(_stack((_ref("m"), _coord("X")), (2, 1)), ("X",), "Q"),
                      (("m", conditional),), (fixed,))
    first = ToyLaw(("X", "Y"), ((Fraction(0), Fraction(0)), (Fraction(0), Fraction(3)),
                                (Fraction(1), Fraction(0)), (Fraction(1), Fraction(3))),
                   (Fraction(1, 5), Fraction(3, 10), Fraction(2, 5), Fraction(1, 10)))
    second = ToyLaw(first.coords, first.support,
                    (Fraction(1, 10), Fraction(2, 5), Fraction(3, 10), Fraction(1, 5)))
    components = component_programs(source)
    assert _values(source, first) == (Fraction(9, 10), Fraction(3, 4))
    assert _values(source, second) == (Fraction(3, 2), Fraction(3, 4))
    assert components[0].dependencies().law_dependent
    assert not components[1].dependencies().law_dependent
    assert components[0].body.law == components[1].body.law == "Q"
    assert dict(components[0].definitions)["m"].op == "conditional_expectation"
    assert all(component.laws == source.laws for component in components)


def test_matrix_conditional_expectation_is_componentwise_with_identical_given_scope():
    column = _stack((_coord("Y"), _coord("X")), (2, 1))
    conditional = Node("conditional_expectation", args=(column,), given=("X",))
    source = _program(_expect(conditional, ("X",)))
    assert _values(source, _two_point_law()) == (Fraction(7, 3), Fraction(4, 3))
    for component in component_programs(source):
        assert component.body.args[0].op == "conditional_expectation"
        assert component.body.args[0].given == ("X",)
        validate_program(component, ("X", "Y"))


def test_distinct_fixed_law_names_and_weights_are_not_collapsed():
    support = ((Fraction(0),), (Fraction(1),))
    q = FixedLaw("Q", ("X",), support, (Fraction(1, 4), Fraction(3, 4)))
    r = FixedLaw("R", ("X",), support, (Fraction(3, 4), Fraction(1, 4)))
    source = _program(_stack((_expect(_coord("X"), ("X",), "Q"),
                              _expect(_coord("X"), ("X",), "R")), (2, 1)), laws=(q, r))
    assert _values(source, _two_point_law()) == (Fraction(3, 4), Fraction(1, 4))
    assert tuple(component.body.law for component in component_programs(source)) == ("Q", "R")
    assert all(component.laws == (q, r) for component in component_programs(source))


def test_unused_external_coordinate_collision_control_requires_reserved_names():
    source = _program(_ref("matrix"), (("matrix", _stack((_const(1), _const(2)), (2, 1))),))
    observation = ("Y", "M1C0")
    with pytest.raises(TargetError, match="definition names"):
        validate_program(component_programs(source)[0], observation)
    protected = component_programs(source, reserved_names=observation)
    assert protected == component_programs(source, reserved_names=observation)
    for component in protected:
        assert not set(dict(component.definitions)).intersection(observation)
        validate_program(component, observation)
    assert source.body.name == "matrix"


def _root(parameter="theta"):
    return Node("root", args=(_ref("equation"),), name=parameter,
                bracket=(Fraction(-2), Fraction(5)))


def test_root_valued_entry_is_hoisted_once_without_losing_parameter_template_scope():
    parameter = "M1C0"
    definitions = (("mu", _expect(_coord("Y"), ("Y",))),
                   ("equation", Node("sub", args=(_ref("mu"), Node("parameter", name=parameter)))))
    left = _stack((_root(parameter), _const(2)), (2, 1))
    right = _stack((_const(3), _const(5)), (2, 1))
    source = _program(Node("outer", args=(left, right)), definitions)
    validate_program(source, ("Y",))
    for component in component_programs(source, reserved_names=("Y",)):
        roots = [node for node in _all_nodes(component) if node.op == "root"]
        assert len(roots) == 1 and roots[0].name == parameter
        assert parameter not in dict(component.definitions)
        assert component.dependencies().free_parameters == frozenset()
        validate_program(component, ("Y",))
    assert source.body.args[0].args[0].op == "root"


def test_invalid_duplicate_root_declarations_are_not_merged_by_scalarization():
    equation = Node("sub", args=(_const(1), Node("parameter", name="theta")))
    root = Node("root", args=(equation,), name="theta", bracket=(Fraction(0), Fraction(2)))
    source = _program(_stack((root, root), (2, 1)))
    with pytest.raises(TargetError, match="duplicate root binder"):
        component_programs(source)


def test_parameter_template_cannot_escape_its_root_in_another_matrix_entry():
    equation = Node("sub", args=(_const(1), Node("parameter", name="theta")))
    source = _program(_stack((_root(), _ref("equation")), (2, 1)), (("equation", equation),))
    with pytest.raises(TargetError, match="matching active lexical root binder"):
        component_programs(source)


def test_matrix_operators_inside_scalar_root_equations_remain_explicitly_unsupported():
    equation = Node("sub", args=(Node("trace", args=(_stack((_const(1),), (1, 1)),)),
                                 Node("parameter", name="theta")))
    source = _program(Node("root", args=(equation,), name="theta",
                           bracket=(Fraction(0), Fraction(2))))
    with pytest.raises(TargetError, match="matrix operators inside scalar root equations are unsupported"):
        validate_program(source, ("Y",))
    with pytest.raises(TargetError, match="scalar root equations are unsupported"):
        component_programs(source)
