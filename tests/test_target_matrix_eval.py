"""Independent finite-law matrix values, not compiler-component oracles."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F

import pytest

from autoeif import target
from autoeif.target import FixedLaw, Node, TargetProgram
from autoeif.target_eval import (
    TargetBudgetExceeded,
    TargetEvaluationError,
    TargetUndefined,
    evaluate_matrix_target_result,
    evaluate_target,
)


@dataclass(frozen=True)
class Law:
    coords: tuple[str, ...]
    support: tuple[tuple[int, ...], ...]
    probs: tuple[F, ...]


LAW = Law(("X", "Y"), ((-1, 2), (1, 5), (2, -1)), (F(1, 5), F(1, 2), F(3, 10)))
CONDITIONAL = Law(("X", "Y"), ((0, 1), (0, 4), (1, 2), (1, 7)),
                  (F(1, 10), F(1, 5), F(3, 10), F(2, 5)))


def c(value):
    return Node("const", value=F(value))


def x(name):
    return Node("coord", name=name)


def stack(shape, *entries):
    return Node("stack", args=entries, shape=shape)


def e(body, *over, law="P"):
    return Node("expectation", args=(body,), over=over, law=law)


def program(body, definitions=(), laws=()):
    return TargetProgram(2, tuple(definitions), body, tuple(laws))


def raw_moments():
    return stack((2, 2), x("X"), x("Y"), Node("mul", args=(x("X"), x("Y"))),
                 Node("pow", args=(x("X"),), power=2))


def test_matrix_expectation_has_row_major_exact_values_and_intervals():
    result = evaluate_matrix_target_result(program(e(raw_moments(), "X", "Y")), LAW)
    oracle = (F(9, 10), F(13, 5), F(3, 2), F(19, 10))
    assert result.shape == (2, 2)
    assert result.values == oracle
    assert result.intervals == tuple((value, value) for value in oracle)
    assert result.exact_arithmetic


def test_noncommuting_matrix_order_and_transpose():
    a = e(raw_moments(), "X", "Y")
    b = stack((2, 2), c(1), c(2), c(0), c(3))
    ab = evaluate_matrix_target_result(program(Node("matmul", args=(a, b))), LAW)
    ba = evaluate_matrix_target_result(program(Node("matmul", args=(b, a))), LAW)
    # Hand multiplication of the original target values, not symbolic lowering.
    assert ab.values == (F(9, 10), F(48, 5), F(3, 2), F(87, 10))
    assert ba.values == (F(39, 10), F(32, 5), F(9, 2), F(57, 10))
    assert ab.values != ba.values
    transposed = evaluate_matrix_target_result(program(Node("transpose", args=(a,))), LAW)
    assert transposed.values == (F(9, 10), F(3, 2), F(13, 5), F(19, 10))


def test_outer_is_interpreted_before_moving_expectation():
    column = stack((2, 1), x("X"), x("Y"))
    out = evaluate_matrix_target_result(
        program(e(Node("outer", args=(column, column)), "X", "Y")), LAW)
    oracle = tuple(sum((prob * point[i] * point[j] for point, prob in zip(LAW.support, LAW.probs)), F(0))
                   for i in range(2) for j in range(2))
    assert out.values == oracle
    assert out.values[0] != F(9, 10) ** 2


def conditional_program(law="P", fixed=()):
    mean = Node("conditional_expectation", args=(x("Y"),), given=("X",))
    ref = Node("ref", name="conditional_mean")
    body = e(stack((1, 2), ref, Node("pow", args=(ref,), power=2)), "X", law=law)
    return program(body, (("conditional_mean", mean),), fixed)


def direct_conditional_values(law, outer_weights):
    means = []
    for label in (0, 1):
        mass = sum((p for row, p in zip(law.support, law.probs) if row[0] == label), F(0))
        means.append(sum((p * row[1] for row, p in zip(law.support, law.probs)
                          if row[0] == label), F(0)) / mass)
    return tuple(sum((weight * mean ** power for weight, mean in zip(outer_weights, means)), F(0))
                 for power in (1, 2))


def test_fixed_outer_law_stays_fixed_while_matrix_conditionals_move():
    # Q and P_X coincide at baseline, but remain distinct measures under perturbation.
    fixed_weights = (F(3, 10), F(7, 10))
    q = FixedLaw("Q", ("X",), ((F(0),), (F(1),)), fixed_weights)
    fixed_target = conditional_program("Q", (q,))
    moving_target = conditional_program()
    baseline = evaluate_matrix_target_result(fixed_target, CONDITIONAL)
    assert baseline.values == direct_conditional_values(CONDITIONAL, fixed_weights)
    assert baseline.values == evaluate_matrix_target_result(moving_target, CONDITIONAL).values
    perturbed = Law(CONDITIONAL.coords, CONDITIONAL.support, (F(1, 5), F(1, 5), F(1, 5), F(2, 5)))
    fixed_value = evaluate_matrix_target_result(fixed_target, perturbed).values
    moving_value = evaluate_matrix_target_result(moving_target, perturbed).values
    assert fixed_value == direct_conditional_values(perturbed, fixed_weights)
    assert moving_value == direct_conditional_values(perturbed, (F(2, 5), F(3, 5)))
    assert fixed_value != baseline.values  # conditional means were not frozen
    assert fixed_value != moving_value  # fixed Q was not replaced by P_X


def test_trace_eagerly_rejects_undefined_off_diagonal_operand():
    bad = Node("div", args=(c(1), c(0)))
    body = Node("trace", args=(stack((2, 2), c(1), bad, c(0), c(2)),))
    with pytest.raises(TargetUndefined, match="denominator"):
        evaluate_target(program(body), LAW)


def test_reference_evaluation_never_calls_component_expansion(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("compiler component expansion called by independent target evaluation")

    monkeypatch.setattr(target, "component_programs", forbidden)
    original = program(e(raw_moments(), "X", "Y"))
    assert evaluate_matrix_target_result(original, LAW).values[0] == F(9, 10)
    scalar_trace = program(Node("trace", args=(e(raw_moments(), "X", "Y"),)))
    assert evaluate_target(scalar_trace, LAW) == F(14, 5)


def test_matrix_result_requires_explicit_api_and_preserves_work_limit():
    original = program(e(raw_moments(), "X", "Y"))
    with pytest.raises(TargetEvaluationError, match="evaluate_matrix_target_result"):
        evaluate_target(original, LAW)
    with pytest.raises(TargetBudgetExceeded, match="work limit"):
        evaluate_matrix_target_result(original, LAW, max_steps=1)
    scalar = TargetProgram(1, (), e(x("X"), "X"))
    with pytest.raises(TargetEvaluationError, match="scalar output"):
        evaluate_matrix_target_result(scalar, LAW)
