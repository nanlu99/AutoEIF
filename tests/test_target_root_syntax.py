"""Contracts for bounded selected scalar roots; syntax supplies no root proof.

The finite-law evaluator must separately check existence, unique interior
selection and a nonzero parameter Jacobian. These tests concern only the
declared equation, lexical parameter bindings and work bounds.
"""
from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from fractions import Fraction

import pytest

from autoeif import target as syntax
from autoeif.target import Node, TargetError, TargetProgram, node_dependencies


def _parameter(name="theta"):
    return {"op": "parameter", "name": name}


def _coord(name="Y"):
    return {"op": "coord", "name": name}


def _const(value=1):
    return {"op": "const", "value": value}


def _expect(body=None, over=None):
    return {"op": "expectation", "body": _coord() if body is None else body,
            "over": ["Y"] if over is None else over, "law": "P"}


def _root(name="theta", equation=None, bracket=None):
    return {"op": "root", "parameter": name,
            "equation": {"op": "sub", "args": [_expect(), _parameter(name)]}
            if equation is None else equation,
            "bracket": [-2, 2] if bracket is None else bracket, "law": "P"}


def _program(body=None, definitions=None):
    return {"version": 1, "definitions": {} if definitions is None else definitions,
            "body": _root() if body is None else body}


def _validated(data, observation=("Y",)):
    target = syntax.parse_program(data)
    syntax.validate_program(target, observation)
    return target


def test_root_roundtrip_normalizes_exact_bracket_and_keeps_equation_syntax():
    target = _validated(_program(_root(bracket=["-4/2", "6/3"])))
    assert target.body.op == "root"
    assert target.body.name == "theta"
    assert target.body.bracket == (Fraction(-2), Fraction(2))
    assert target.body.law == "P"
    assert target.body.args[0].op == "sub"
    expected = _program(_root(bracket=["-2", "2"]))
    assert target.to_dict() == expected
    assert syntax.parse_program(json.dumps(expected)) == target
    description = target.describe()
    assert "theta" in description and "root" in description.lower()
    assert "-2" in description and "2" in description
    assert "P" in description and "E_P[Y; over Y]" in description


def test_bracket_field_is_appended_and_existing_constructor_serialization_is_unchanged():
    node = Node("expectation", (Node("coord", name="Y"),), "", Fraction(0), 1,
                ("Y",), (), "P")
    unbracketed = TargetProgram(1, (), node)
    assert unbracketed.to_dict() == _program(_expect())
    assert node.bracket == ()
    assert node_dependencies(node).free_parameters == frozenset()


def test_direct_root_owns_immutable_bracket_and_parameter_leaf():
    equation = Node("sub", args=(
        Node("expectation", args=(Node("coord", name="Y"),), over=("Y",)),
        Node("parameter", name="theta"),
    ))
    root = Node("root", args=(equation,), name="theta",
                bracket=(Fraction(-2), Fraction(2)))
    syntax.validate_program(TargetProgram(1, (), root), ["Y"])
    with pytest.raises(FrozenInstanceError):
        root.bracket = (Fraction(0), Fraction(2))
    with pytest.raises(TargetError, match="immutable"):
        Node("root", args=(equation,), name="theta", bracket=[Fraction(-2), Fraction(2)])


def test_outer_arithmetic_composes_two_distinct_roots_and_reuses_one_definition():
    second = _root("eta", {"op": "sub", "args": [
        _expect({"op": "pow", "base": _coord(), "power": 2}), _parameter("eta"),
    ]}, [0, 10])
    definitions = {"location": _root(), "second_moment": second}
    reference = {"op": "ref", "name": "location"}
    body = {"op": "add", "args": [reference, reference, {
        "op": "pow", "base": {"op": "ref", "name": "second_moment"}, "power": 2,
    }]}
    target = _validated(_program(body, definitions))
    assert target.dependencies().law_dependent
    assert target.dependencies().free_coordinates == frozenset()
    assert target.dependencies().free_parameters == frozenset()
    assert syntax.parse_program(target.to_dict()) == target


def test_reusable_parameter_template_expands_only_under_its_matching_binder():
    definitions = {"integrand": {"op": "sub", "args": [_coord(), _parameter()]}}
    root = _root(equation=_expect({"op": "ref", "name": "integrand"}))
    target = _validated(_program(root, definitions))
    integrand = dict(target.definitions)["integrand"]
    deps = node_dependencies(integrand, target.definitions, target.laws)
    assert deps.free_coordinates == frozenset({"Y"})
    assert deps.free_parameters == frozenset({"theta"})
    assert not deps.law_dependent
    assert not target.dependencies().free_parameters


def test_current_law_conditional_parameter_template_contributes_to_equation_degree():
    definitions = {"regression": {
        "op": "conditional_expectation",
        "body": {"op": "mul", "args": [
            _coord(), {"op": "pow", "base": _parameter(), "power": 2},
        ]}, "given": ["X"], "law": "P",
    }}
    equation = {"op": "sub", "args": [
        _expect({"op": "ref", "name": "regression"}, ["X"]), _const(),
    ]}
    target = _validated(_program(_root(equation=equation, bracket=["1/2", 3]), definitions),
                        ["X", "Y"])
    deps = node_dependencies(dict(target.definitions)["regression"],
                             target.definitions, target.laws)
    assert deps.free_coordinates == frozenset({"X"})
    assert deps.free_parameters == frozenset({"theta"})
    assert deps.law_dependent
    assert not target.dependencies().free_parameters


def test_root_parameter_dependencies_are_lexical_but_law_provenance_is_conservative():
    root = _root(equation={"op": "sub", "args": [_parameter(), _const(2)]}, bracket=[1, 3])
    target = _validated(_program(root))
    assert target.dependencies().law_dependent
    assert target.dependencies().free_parameters == frozenset()
    assert target.free_coordinates() == frozenset()


@pytest.mark.parametrize("body", [
    _parameter(),
    {"op": "add", "args": [_root(), _parameter()]},
    _expect(_parameter()),
])
def test_parameter_cannot_escape_its_root_equation(body):
    with pytest.raises(TargetError, match="parameter|binder|scope"):
        _validated(_program(body))


def test_parameter_reference_expansion_cannot_escape_or_enter_another_binder():
    definitions = {"template": _parameter(), "declared_root": _root()}
    with pytest.raises(TargetError, match="parameter|binder|scope"):
        _validated(_program({"op": "ref", "name": "template"}, definitions))
    mismatched = _root("eta", {"op": "sub", "args": [
        {"op": "ref", "name": "template"}, _parameter("eta"),
    ]})
    with pytest.raises(TargetError, match="parameter|binder|scope"):
        _validated(_program(mismatched, definitions))


def test_unused_parameter_template_requires_a_declared_matching_root_binder():
    with pytest.raises(TargetError, match="parameter|binder|scope"):
        _validated(_program(definitions={"unused": _parameter("missing")}))
    matching = _validated(_program(definitions={"unused": _parameter()}))
    assert not matching.dependencies().free_parameters


def test_two_separate_root_declarations_cannot_shadow_the_same_parameter_name():
    other = _root(equation={"op": "sub", "args": [_parameter(), _const(2)]}, bracket=[1, 3])
    with pytest.raises(TargetError, match="duplicate|shadow|distinct|binder"):
        _validated(_program({"op": "add", "args": [_root(), other]}))


def test_root_binder_cannot_share_coordinate_definition_or_law_namespace():
    with pytest.raises(TargetError, match="namespace|conflict|collid"):
        _validated(_program(_root("Y")))
    with pytest.raises(TargetError, match="namespace|conflict|collid"):
        _validated(_program(definitions={"theta": _const()}))
    data = _program(_root("Q"))
    data["laws"] = {"Q": {"kind": "fixed_finite", "coordinates": ["Y"],
                          "support": [[0]], "weights": [1]}}
    with pytest.raises(TargetError, match="namespace|conflict|collid"):
        _validated(data)


@pytest.mark.parametrize("equation", [
    {"op": "sub", "args": [_coord(), _parameter()]},
    {"op": "conditional_expectation", "body": _parameter(), "given": ["X"], "law": "P"},
])
def test_root_equation_must_bind_all_observation_coordinates(equation):
    with pytest.raises(TargetError, match="scalar|free coordinate"):
        _validated(_program(_root(equation=equation)), ["X", "Y"])


def test_unused_root_equations_also_require_scalar_observation_scope():
    unused = _root(equation={"op": "sub", "args": [_coord(), _parameter()]})
    with pytest.raises(TargetError, match="scalar|free coordinate"):
        _validated(_program(_const(), {"unused": unused}))


def test_equation_dependencies_reuse_the_validated_program_resource_budget():
    # The declaration plus its equation is counted once, even when local
    # dependency analysis examines that equation as a subnode of the root.
    terms = [_const() for _ in range(130)] + [_parameter()]
    equation = {"op": "add", "args": terms}
    target = _validated(_program(_const(), {"selected": _root(equation=equation)}))
    assert target.free_coordinates() == frozenset()


def test_polynomial_degree_eight_is_accepted_with_current_law_coefficient():
    equation = {"op": "sub", "args": [
        {"op": "pow", "base": _parameter(), "power": 8}, _expect(),
    ]}
    _validated(_program(_root(equation=equation, bracket=[0, 3])))


@pytest.mark.parametrize("equation,definitions", [
    ({"op": "mul", "args": [
        {"op": "pow", "base": _parameter(), "power": 8}, _parameter(),
    ]}, {}),
    ({"op": "mul", "args": [
        {"op": "ref", "name": "quartic"}, {"op": "ref", "name": "quartic"}, _parameter(),
    ]}, {"quartic": {"op": "pow", "base": _parameter(), "power": 4}}),
    (_expect({"op": "mul", "args": [
        {"op": "pow", "base": _parameter(), "power": 8}, _parameter(), _coord(),
    ]}), {}),
    (_expect({"op": "conditional_expectation", "body": {
        "op": "mul", "args": [{"op": "pow", "base": _parameter(), "power": 8}, _parameter()],
    }, "given": ["X"], "law": "P"}, ["X"]), {}),
])
def test_equation_degree_budget_counts_products_references_and_expectation_bodies(equation, definitions):
    with pytest.raises(TargetError, match="degree|polynomial"):
        _validated(_program(_root(equation=equation), definitions), ["X", "Y"])


@pytest.mark.parametrize("coefficient", [
    {"op": "div", "args": [_const(), _expect()]},
    {"op": "pow", "base": _expect(), "power": -2},
])
def test_parameter_independent_division_and_negative_power_are_allowed_coefficients(coefficient):
    equation = {"op": "sub", "args": [
        {"op": "mul", "args": [_parameter(), coefficient]}, _const(),
    ]}
    _validated(_program(_root(equation=equation)))


@pytest.mark.parametrize("equation", [
    {"op": "div", "args": [_const(), _parameter()]},
    {"op": "div", "args": [_parameter(), {"op": "add", "args": [_parameter(), _const()]}]},
    {"op": "pow", "base": _parameter(), "power": -1},
    {"op": "pow", "base": _expect(_parameter()), "power": -2},
])
def test_parameter_dependent_denominators_and_negative_powers_are_unsupported(equation):
    with pytest.raises(TargetError, match="parameter.*(denominator|negative|polynomial)|polynomial"):
        _validated(_program(_root(equation=equation)))


def test_parameter_dependent_denominator_is_detected_through_reference():
    equation = {"op": "div", "args": [_const(), {"op": "ref", "name": "denominator"}]}
    with pytest.raises(TargetError, match="parameter|polynomial"):
        _validated(_program(_root(equation=equation), {"denominator": _expect(_parameter())}))


@pytest.mark.parametrize("equation", [_const(), _expect()])
def test_equation_requires_a_syntactic_parameter_dependency(equation):
    with pytest.raises(TargetError, match="parameter|degree|depend"):
        _validated(_program(_root(equation=equation)))


def test_syntax_does_not_claim_existence_unique_selection_or_nonzero_jacobian():
    # These equations are syntactically permitted; the evaluator must reject
    # laws with no root, multiple roots, a boundary root or a repeated root.
    equations = [
        {"op": "add", "args": [{"op": "pow", "base": _parameter(), "power": 2}, _const()]},
        {"op": "sub", "args": [{"op": "pow", "base": _parameter(), "power": 2}, _const()]},
        {"op": "sub", "args": [_parameter(), _const(2)]},
        {"op": "pow", "base": _parameter(), "power": 2},
    ]
    for equation in equations:
        _validated(_program(_root(equation=equation)))


@pytest.mark.parametrize("equation,definitions", [
    (_root("eta"), {}),
    ({"op": "ref", "name": "inner"}, {"inner": _root("eta")}),
    (_expect(_root("eta")), {}),
])
def test_roots_nested_inside_equations_are_precisely_unsupported(equation, definitions):
    with pytest.raises(TargetError, match="nested root"):
        _validated(_program(_root(equation=equation), definitions))


@pytest.mark.parametrize("bracket", [
    [], [0], [0, 1, 2], "[0, 1]", [1, 1], [2, 1], [True, 2], [0, False],
    [0.0, 2], [0, float("inf")], [float("nan"), 2], ["1/0", 2],
    ["9" * 129, 2], [-1, 10 ** 128],
])
def test_bracket_requires_two_increasing_bounded_exact_finite_rationals(bracket):
    with pytest.raises(TargetError):
        syntax.parse_program(_program(_root(bracket=bracket)))


@pytest.mark.parametrize("field", ["parameter", "equation", "bracket", "law"])
def test_root_fields_are_required(field):
    data = _root()
    del data[field]
    with pytest.raises(TargetError, match="exactly"):
        syntax.parse_program(_program(data))


@pytest.mark.parametrize("field,value", [
    ("body", _parameter()), ("args", [_parameter()]), ("given", ["X"]),
    ("over", ["Y"]), ("name", "theta"), ("assumptions", ["unique root"]),
    ("model", "nonparametric"), ("solver", "LLM"), ("selection", "first"),
])
def test_root_schema_does_not_accept_hidden_assumptions_or_solver_controls(field, value):
    data = _root()
    data[field] = value
    with pytest.raises(TargetError, match="exactly"):
        syntax.parse_program(_program(data))


@pytest.mark.parametrize("law", ["Q", "Missing", None, True])
def test_initial_root_law_is_current_P_only(law):
    data = _root()
    data["law"] = law
    with pytest.raises(TargetError, match="root.*law.*P"):
        syntax.parse_program(_program(data))


@pytest.mark.parametrize("name", ["", "_theta", "theta()", True, "theta" * 20])
def test_root_and_parameter_names_follow_existing_identifier_rules(name):
    with pytest.raises(TargetError):
        syntax.parse_program(_program(_root(name)))
    with pytest.raises(TargetError):
        syntax.parse_program(_program(_root(equation=_parameter(name))))


@pytest.mark.parametrize("data", [
    {"op": "parameter"}, {"op": "parameter", "name": "theta", "value": 1},
    {"op": "parameter", "name": "theta", "args": []},
    {"op": "parameter", "name": "theta", "law": "P"},
])
def test_parameter_leaf_has_exact_name_only_fields(data):
    with pytest.raises(TargetError, match="exactly"):
        syntax.parse_program(_program(_root(equation=data)))


@pytest.mark.parametrize("op", ["const", "coord", "parameter", "expectation"])
def test_nonroot_nodes_cannot_carry_a_bracket(op):
    args = (Node("const"),) if op == "expectation" else ()
    kwargs = {"name": "Y"} if op in {"coord", "parameter"} else {}
    if op == "expectation":
        kwargs["over"] = ("Y",)
    with pytest.raises(TargetError, match="bracket"):
        Node(op, args=args, bracket=(Fraction(0), Fraction(1)), **kwargs)
