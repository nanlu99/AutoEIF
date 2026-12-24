"""Matrix-target normalization reaches the scalar compiler without freezing P.

These are adapter controls, not matrix inference or formal-efficiency claims.
The original target remains the caller's provenance and definedness contract.
"""
from __future__ import annotations

from fractions import Fraction

import pytest
import sympy as sp

from autoeif import density_binding, target_lower
from autoeif.target import (
    FixedLaw,
    Node,
    TargetError,
    TargetProgram,
    component_programs,
)
from autoeif.target_lower import lower_target, lower_target_with_roots


def _const(value):
    return Node("const", value=Fraction(value))


def _coord(name):
    return Node("coord", name=name)


def _ref(name):
    return Node("ref", name=name)


def _stack(entries, shape=(2, 2)):
    return Node("stack", args=tuple(entries), shape=shape)


def _expect(body, over=("X", "Y"), law="P"):
    return Node("expectation", args=(body,), over=over, law=law)


def _scalar(body, definitions=(), laws=()):
    return TargetProgram(1, tuple(definitions), body, tuple(laws))


def _matrix(body, definitions=(), laws=()):
    return TargetProgram(2, tuple(definitions), body, tuple(laws))


def test_two_by_two_expectation_components_reach_existing_compiler_in_row_major_order(monkeypatch):
    entries = (_coord("X"), Node("mul", args=(_coord("X"), _coord("Y"))),
               _coord("Y"), Node("pow", args=(_coord("Y"),), power=2))
    source = _matrix(_expect(_stack(entries)))
    before = source.to_dict()
    calls = []
    real_lower = target_lower.lower

    def capture(expression):
        calls.append(expression)
        return real_lower(expression)

    monkeypatch.setattr(target_lower, "lower", capture)
    components = component_programs(source, reserved_names=("X", "Y"))
    actual = tuple(lower_target(component, ("X", "Y")) for component in components)
    assert len(actual) == len(calls) == 4
    assert all(expression.has(sp.Integral) for expression in actual)
    expected = tuple(lower_target(_scalar(_expect(entry)), ("X", "Y")) for entry in entries)
    assert actual == expected
    assert actual[0] != actual[2]
    assert source.to_dict() == before


def test_scalar_trace_matmul_uses_existing_scalar_algebra_and_nonsymmetric_order():
    mean_x, mean_y = _expect(_coord("X")), _expect(_coord("Y"))
    second_x = _expect(Node("pow", args=(_coord("X"),), power=2))
    a = _stack((mean_x, Node("mul", args=(_const(2), mean_y)), _const(3), second_x))
    b = _stack(tuple(_const(v) for v in (5, 7, 11, 13)))
    source = _matrix(Node("trace", args=(Node("matmul", args=(a, b)),)))
    expected = _scalar(Node("add", args=(
        Node("mul", args=(_const(5), mean_x)),
        Node("mul", args=(_const(22), mean_y)), _const(21),
        Node("mul", args=(_const(13), second_x)))))
    actual = lower_target(source, ("X", "Y"))
    assert sp.expand(actual - lower_target(expected, ("X", "Y"))) == 0
    transposed = _matrix(Node("trace", args=(Node("matmul", args=(
        a, Node("transpose", args=(b,)))),)))
    assert sp.expand(actual - lower_target(transposed, ("X", "Y"))) != 0
    ab = component_programs(_matrix(Node("matmul", args=(a, b))))
    ba = component_programs(_matrix(Node("matmul", args=(b, a))))
    assert lower_target(ab[1], ("X", "Y")) != lower_target(ba[1], ("X", "Y"))


@pytest.mark.parametrize("shape", [(1, 1), (2, 2)])
@pytest.mark.parametrize("lowering", [lower_target, lower_target_with_roots])
def test_matrix_output_is_refused_by_both_scalar_lowering_entrypoints(shape, lowering):
    source = _matrix(_stack((_const(1),) * (shape[0] * shape[1]), shape))
    with pytest.raises(TargetError, match="scalar-only lowering.*component_programs"):
        lowering(source, ("Y",))


@pytest.mark.parametrize("version", [1, 2])
def test_scalar_program_identity_and_existing_lowering_path_are_preserved(version, monkeypatch):
    source = TargetProgram(version, (), _expect(_coord("Y"), ("Y",)))
    assert component_programs(source)[0] is source
    seen = []
    real_components = target_lower.component_programs

    def capture(program, *, reserved_names=()):
        seen.append((program, tuple(reserved_names)))
        return real_components(program, reserved_names=reserved_names)

    monkeypatch.setattr(target_lower, "component_programs", capture)
    actual = lower_target(source, ("Y",))
    assert seen == [(source, ("Y",))]
    assert actual == lower_target(_scalar(source.body), ("Y",))


def test_fixed_law_conditioning_keeps_current_p_redraw_and_density_semantics():
    fixed = FixedLaw("Q", ("X",), ((Fraction(0),), (Fraction(1),)),
                     (Fraction(1, 4), Fraction(3, 4)))
    conditional = Node("conditional_expectation", args=(_coord("Y"),), given=("X",))
    first = _expect(_ref("regression"), ("X",), "Q")
    second = _expect(Node("add", args=(_coord("X"), _expect(_coord("X"), ("X",)))),
                     ("X",), "Q")
    source = _matrix(Node("trace", args=(_stack((first, _const(0), _const(0), second)),)),
                     (("regression", conditional),), (fixed,))
    expected = _scalar(Node("add", args=(first, second)), source.definitions, source.laws)
    with density_binding.raw_binding_scope():
        actual = lower_target(source, ("X", "Y"), discrete_coordinates=("X",))
        context = density_binding.raw_context()
    assert actual == lower_target(expected, ("X", "Y"), discrete_coordinates=("X",))
    assert actual.has(sp.Integral)
    assert "X" not in {str(symbol) for symbol in actual.free_symbols}
    marginals = [binding for _, binding in context.densities
                 if binding.coordinates == ("X",)]
    assert len(marginals) == 1
    assert marginals[0].modality == ("discrete",)
    assert marginals[0].perturbed is True
    with pytest.raises(TargetError, match="explicit discrete"):
        lower_target(source, ("X", "Y"))


def test_reused_root_binder_and_generated_names_reserve_all_observation_coordinates():
    parameter = Node("parameter", name="theta")
    equation = Node("sub", args=(_expect(_coord("Y"), ("Y",)), parameter))
    root = Node("root", args=(equation,), name="theta",
                bracket=(Fraction(-2), Fraction(5)))
    matrix = _stack((_ref("location"), _const(2), _const(3), _ref("location")))
    weight = _stack(tuple(_const(v) for v in (5, 7, 11, 13)))
    source = _matrix(Node("trace", args=(Node("matmul", args=(_ref("matrix"), weight)),)),
                     (("location", root), ("matrix", matrix)))
    before = source.to_dict()
    # M1C0 is deliberately unused in source syntax but belongs to the actual
    # observation namespace, so scalarization must still reserve it.
    result = lower_target_with_roots(source, ("Y", "M1C0"))
    assert len(result.roots) == 1
    binding = result.roots[0]
    assert binding.name == "theta"
    assert binding.bracket == (Fraction(-2), Fraction(5))
    assert result.expression == 18 * binding.parameter + 43
    assert binding.equation.has(sp.Integral)
    assert binding.equation.diff(binding.parameter) == -1
    assert source.to_dict() == before
    with pytest.raises(TargetError, match="root targets require lower_target_with_roots"):
        lower_target(source, ("Y", "M1C0"))


def test_original_coordinates_are_validated_before_trace_can_omit_an_entry():
    source = _matrix(Node("trace", args=(
        _stack((_const(1), _expect(_coord("Missing"), ("Missing",)), _const(0), _const(2))),)))
    with pytest.raises(TargetError, match="undeclared observation coordinate"):
        lower_target(source, ("Y",))


def test_scalarized_trace_still_hits_existing_preallocation_arithmetic_budget():
    large = _const(2)
    for _ in range(7):
        large = Node("pow", args=(large,), power=8)
    source = _matrix(Node("trace", args=(_stack((large,), (1, 1)),)))
    with pytest.raises(TargetError, match="budget"):
        lower_target(source, ("Y",))
