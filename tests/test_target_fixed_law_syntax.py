"""Explicit held finite averaging laws in the shared target language."""
from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from fractions import Fraction

import pytest

from autoeif import target as syntax
from autoeif.target import Node, TargetError, TargetProgram, node_dependencies


def _coord(name="Y"):
    return {"op": "coord", "name": name}


def _expect(body=None, law="Q", over=None):
    return {"op": "expectation", "body": _coord() if body is None else body,
            "over": ["Y"] if over is None else over, "law": law}


def _law(coords=None, support=None, weights=None):
    return {"kind": "fixed_finite", "coordinates": ["Y"] if coords is None else coords,
            "support": [[0], [2]] if support is None else support,
            "weights": ["1/3", "2/3"] if weights is None else weights}


def _program(body=None, laws=None, definitions=None):
    return {"version": 1, "definitions": {} if definitions is None else definitions,
            "body": _expect() if body is None else body,
            "laws": {"Q": _law()} if laws is None else laws}


def test_lawless_program_and_constructor_serialization_stay_identical():
    plain = {"version": 1, "definitions": {}, "body": _expect(law="P")}
    parsed = syntax.parse_program(plain)
    direct = TargetProgram(1, (), Node("expectation", args=(Node("coord", name="Y"),),
                                        over=("Y",)))
    assert parsed == direct
    assert parsed.to_dict() == plain
    assert "laws" not in parsed.to_dict()
    assert json.dumps(parsed.to_dict(), sort_keys=True) == json.dumps(plain, sort_keys=True)
    assert parsed.describe() == "E_P[Y; over Y]"
    assert parsed.dependencies().law_dependent


def test_explicit_empty_laws_normalize_to_the_lawless_program():
    data = _program(_expect(law="P"), laws={})
    parsed = syntax.parse_program(data)
    assert parsed.laws == ()
    assert "laws" not in parsed.to_dict()


def test_fixed_law_roundtrip_uses_exact_rationals_and_immutable_storage():
    data = _program()
    parsed = syntax.parse_program(data)
    syntax.validate_program(parsed, ["Y"])
    law = parsed.laws[0]
    assert isinstance(law, syntax.FixedLaw)
    assert law.name == "Q"
    assert law.coords == ("Y",)
    assert law.support == ((Fraction(0),), (Fraction(2),))
    assert law.probs == (Fraction(1, 3), Fraction(2, 3))
    assert parsed.body.law == "Q"
    serialized = parsed.to_dict()
    assert serialized["laws"]["Q"] == _law(support=[["0"], ["2"]])
    assert syntax.parse_program(json.dumps(serialized)) == parsed
    assert not parsed.dependencies().law_dependent
    assert not parsed.free_coordinates()
    data["laws"]["Q"]["support"][0][0] = 99
    data["laws"]["Q"]["weights"][0] = 0
    assert law.support[0][0] == 0
    assert law.probs[0] == Fraction(1, 3)
    with pytest.raises(FrozenInstanceError):
        law.probs = (Fraction(1),)


def test_fixed_law_and_program_constructors_reject_mutable_members():
    with pytest.raises(TargetError, match="immutable"):
        syntax.FixedLaw("Q", ["Y"], ((Fraction(0),),), (Fraction(1),))
    with pytest.raises(TargetError, match="immutable"):
        syntax.FixedLaw("Q", ("Y",), ([Fraction(0)],), (Fraction(1),))
    with pytest.raises(TargetError, match="immutable"):
        syntax.FixedLaw("Q", ("Y",), ((Fraction(0),),), [Fraction(1)])
    with pytest.raises(TargetError, match="immutable"):
        TargetProgram(1, (), Node("const"), laws=[])


def test_descriptions_echo_current_P_and_held_Q_including_declared_weights():
    data = _program({"op": "add", "args": [_expect(), _expect(law="P")]})
    text = syntax.parse_program(data).describe()
    assert "current law P" in text
    assert "held fixed law Q" in text
    assert "1/3" in text and "2/3" in text
    assert "E_Q[Y; over Y]" in text
    assert "E_P[Y; over Y]" in text


def test_fixed_averaging_only_inherits_body_law_dependence():
    fixed = syntax.parse_program(_program())
    assert not node_dependencies(fixed.body, fixed.definitions, fixed.laws).law_dependent
    current = syntax.parse_program(_program(_expect(law="P")))
    assert current.dependencies().law_dependent
    nested = syntax.parse_program(_program(_expect(_expect(law="P"))))
    assert nested.dependencies().law_dependent
    constant = syntax.parse_program(_program(_expect({"op": "const", "value": 1})))
    assert not constant.dependencies().law_dependent


def test_fixed_averaging_does_not_freeze_current_P_conditional_definition():
    conditional = {"op": "conditional_expectation", "body": _coord("Y"),
                   "given": ["X"], "law": "P"}
    data = _program(_expect({"op": "ref", "name": "regression"}, over=["X"]),
                    laws={"Q": _law(["X"], [[0], [1]], ["1/2", "1/2"])},
                    definitions={"regression": conditional})
    parsed = syntax.parse_program(data)
    syntax.validate_program(parsed, ["X", "Y"])
    assert parsed.dependencies().law_dependent
    assert not parsed.free_coordinates()
    child = node_dependencies(dict(parsed.definitions)["regression"],
                              parsed.definitions, parsed.laws)
    assert child.free_coordinates == frozenset({"X"})
    assert child.law_dependent


def test_fixed_averaging_removes_only_its_explicit_over_coordinates():
    body = {"op": "mul", "args": [_coord("X"), _coord("Y")]}
    parsed = syntax.parse_program(_program(_expect(body)))
    assert parsed.free_coordinates() == frozenset({"X"})
    assert not parsed.dependencies().law_dependent
    with pytest.raises(TargetError, match="scalar.*X"):
        syntax.validate_program(parsed, ["X", "Y"])


def test_fixed_law_over_must_be_subset_of_its_own_coordinates():
    with pytest.raises(TargetError, match="over.*law.*coordinates"):
        syntax.parse_program(_program(_expect(_coord("X"), over=["X"])))


def test_all_declared_law_coordinates_are_observation_coordinates_even_when_unused():
    unused = syntax.parse_program(_program({"op": "const", "value": 0},
                                          laws={"Q": _law(["X"], [[1]], [1])}))
    with pytest.raises(TargetError, match="law.*undeclared.*X"):
        syntax.validate_program(unused, ["Y"])


@pytest.mark.parametrize("body,definitions", [
    (_expect(law="Missing"), {}),
    ({"op": "const", "value": 1}, {"unused": _expect(law="Missing")}),
])
def test_undeclared_laws_are_rejected_in_every_definition(body, definitions):
    with pytest.raises(TargetError, match="undeclared.*law"):
        syntax.parse_program(_program(body, definitions=definitions))


def test_conditional_expectation_remains_current_P_only():
    conditional = {"op": "conditional_expectation", "body": _coord(),
                   "given": ["Y"], "law": "Q"}
    with pytest.raises(TargetError, match="law must be P"):
        syntax.parse_program(_program(_expect(conditional)))


@pytest.mark.parametrize("data", [
    _law(["Y", "Y"], [[0, 0]], [1]),
    _law(["Y"], [[0], [0]], ["1/2", "1/2"]),
    _law(["Y"], [[0, 1]], [1]),
    _law(["Y"], [[0]], ["1/2", "1/2"]),
    _law(["Y"], [[0], [1]], [-1, 2]),
    _law(["Y"], [[0], [1]], ["1/3", "1/3"]),
    _law(["Y"], [], []),
    _law(["Y()"], [[0]], [1]),
    _law([True], [[0]], [1]),
])
def test_invalid_finite_law_shapes_and_probability_domains_are_refused(data):
    with pytest.raises(TargetError):
        syntax.parse_program(_program(laws={"Q": data}))


@pytest.mark.parametrize("value", [True, False, 0.5, float("nan"), float("inf"),
                                   "NaN", "1e3", "1/0", "9" * 129, 10 ** 128])
def test_law_entries_require_bounded_exact_rationals(value):
    with pytest.raises(TargetError):
        syntax.parse_program(_program(laws={"Q": _law(support=[[value]], weights=[1])}))
    with pytest.raises(TargetError):
        syntax.parse_program(_program(laws={"Q": _law(support=[[0]], weights=[value])}))


@pytest.mark.parametrize("field,value", [
    ("kind", "empirical"), ("kind", "external"), ("kind", "fixed_normal"),
    ("coordinates", "Y"), ("support", "[[0]]"), ("support", [0]),
    ("weights", "1"), ("parameter", "theta"), ("event", {"Y": 0}),
])
def test_fixed_law_schema_is_strict_and_has_no_external_distribution_or_event(field, value):
    data = _law()
    data[field] = value
    with pytest.raises(TargetError):
        syntax.parse_program(_program(laws={"Q": data}))


@pytest.mark.parametrize("field", ["kind", "coordinates", "support", "weights"])
def test_fixed_law_fields_are_all_required(field):
    data = _law()
    del data[field]
    with pytest.raises(TargetError, match="exactly"):
        syntax.parse_program(_program(laws={"Q": data}))


@pytest.mark.parametrize("name", ["P", "", "Q()", "_Q", True])
def test_law_names_are_valid_and_cannot_redeclare_P(name):
    with pytest.raises(TargetError):
        syntax.parse_program(_program({"op": "const", "value": 0}, laws={name: _law()}))


def test_law_names_cannot_collide_with_definition_or_observation_names():
    with pytest.raises(TargetError, match="namespace|conflict"):
        syntax.parse_program(_program(definitions={"Q": {"op": "const", "value": 1}}))
    parsed = syntax.parse_program(_program({"op": "const", "value": 0}))
    with pytest.raises(TargetError, match="namespace|conflict"):
        syntax.validate_program(parsed, ["Y", "Q"])


def test_zero_probability_rows_are_preserved_without_assuming_positivity():
    parsed = syntax.parse_program(_program(laws={"Q": _law(weights=[0, 1])}))
    syntax.validate_program(parsed, ["Y"])
    assert parsed.laws[0].probs == (Fraction(0), Fraction(1))
    assert len(parsed.laws[0].support) == 2


def test_fixed_law_rows_are_bounded_and_256_rows_are_accepted():
    accepted = syntax.parse_program(_program(laws={"Q": _law(
        support=[[i] for i in range(256)], weights=["1/256"] * 256,
    )}))
    assert len(accepted.laws[0].support) == 256
    with pytest.raises(TargetError, match="resource limit"):
        syntax.parse_program(_program(laws={"Q": _law(
            support=[[i] for i in range(257)], weights=["1/257"] * 257,
        )}))


def test_duplicate_fixed_law_names_in_JSON_are_rejected():
    law = json.dumps(_law())
    raw = ('{"version":1,"definitions":{},"body":{"op":"const","value":0},'
           '"laws":{"Q":' + law + ',"Q":' + law + '}}')
    with pytest.raises(TargetError, match="duplicate"):
        syntax.parse_program(raw)


@pytest.mark.parametrize("op", ["const", "coord", "add", "pow"])
def test_other_node_kinds_cannot_carry_fixed_law_fields(op):
    args = (Node("const"),) * (2 if op == "add" else 1 if op == "pow" else 0)
    kwargs = {"name": "Y"} if op == "coord" else {}
    with pytest.raises(TargetError, match="cannot carry.*law"):
        Node(op, args=args, law="Q", **kwargs)
