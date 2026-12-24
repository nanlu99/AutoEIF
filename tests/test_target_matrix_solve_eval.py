"""Independent exact original-AST solve semantics; no compiler derivative oracle."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F

import pytest

from autoeif import target
from autoeif.target import FixedLaw, Node, TargetProgram
from autoeif.target_eval import (
    TargetBudgetExceeded,
    TargetPrecisionInsufficient,
    TargetUndefined,
    evaluate_matrix_target_result,
    evaluate_target,
)


@dataclass(frozen=True)
class Law:
    coords: tuple[str, ...]
    support: tuple[tuple[F, ...], ...]
    probs: tuple[F, ...]


LAW = Law(("X", "Y"), ((F(-1), F(2)), (F(1), F(3)), (F(2), F(-1))),
          (F(1, 5), F(1, 2), F(3, 10)))


def c(value):
    return Node("const", value=F(value))


def x(name):
    return Node("coord", name=name)


def op(name, *args):
    return Node(name, args=tuple(args))


def stack(rows):
    return Node("stack", shape=(len(rows), len(rows[0])), args=tuple(
        value if isinstance(value, Node) else c(value) for row in rows for value in row))


def e(body, *over, law="P"):
    return Node("expectation", args=(body,), over=tuple(over), law=law)


def program(body, definitions=(), laws=()):
    return TargetProgram(2, tuple(definitions), body, tuple(laws))


def matmul(left, right):
    return tuple(tuple(sum((F(a) * F(b) for a, b in zip(row, column)), F(0))
                       for column in zip(*right)) for row in left)


def reshape(result):
    rows, cols = result.shape
    return tuple(tuple(result.values[i * cols + j] for j in range(cols)) for i in range(rows))


def solve_two(a, b):
    """Handwritten two-by-two quotient oracle, unlike production row elimination."""
    determinant = a[0][0] * a[1][1] - a[0][1] * a[1][0]
    return tuple(tuple(value / determinant for value in row) for row in (
        tuple(a[1][1] * b[0][j] - a[0][1] * b[1][j] for j in range(len(b[0]))),
        tuple(a[0][0] * b[1][j] - a[1][0] * b[0][j] for j in range(len(b[0])))))


@pytest.mark.parametrize("a,q", [
    (((2, 1), (3, 4)), ((1, 2), (-1, 3))),
    (((2, 1, 0), (1, 3, 1), (0, 1, 2)), ((1, -2), (3, 1), (-1, 4))),
    (((0, 2), (3, 4)), ((1, -1), (2, 3))),
    (((1, 1, 0), (1, 1, 1), (0, 1, 1)), ((1, -2), (3, 1), (-1, 4))),
])
def test_nondiagonal_multiple_rhs_and_initial_or_later_zero_pivots(a, q):
    b = matmul(a, q)
    result = evaluate_matrix_target_result(program(op("linear_solve", stack(a), stack(b))), LAW)
    assert reshape(result) == q
    assert matmul(a, reshape(result)) == b
    assert result.exact_arithmetic
    assert result.intervals == tuple((value, value) for value in result.values)


def test_exact_small_nonzero_determinant_is_not_singular_by_tolerance():
    tiny = F(1, 10**40)
    a, q = ((F(1), F(1)), (F(1), 1 + tiny)), ((F(2),), (F(-3),))
    result = evaluate_matrix_target_result(program(op("linear_solve", stack(a), stack(matmul(a, q)))), LAW)
    assert reshape(result) == q


@pytest.mark.parametrize("b", [((0, 0), (0, 0)), ((1,), (2,)), ((1,), (0,))])
def test_singular_matrix_has_no_unique_solve_even_for_zero_or_consistent_rhs(b):
    source = program(op("linear_solve", stack(((1, 2), (2, 4))), stack(b)))
    with pytest.raises(TargetUndefined, match="linear_solve.*singular"):
        evaluate_matrix_target_result(source, LAW)


@pytest.mark.parametrize("wrapper", ["trace", "zero", "cancel"])
def test_singular_solve_remains_undefined_under_trace_zero_and_cancellation(wrapper):
    solve = op("linear_solve", stack(((1, 2), (2, 4))), stack(((0, 0), (0, 0))))
    if wrapper == "trace":
        body = op("trace", solve)
    elif wrapper == "zero":
        body = op("mul", c(0), op("trace", solve))
    else:
        body = op("trace", op("sub", solve, solve))
    with pytest.raises(TargetUndefined, match="singular"):
        evaluate_target(program(body), LAW)


@pytest.mark.parametrize("which", ["A", "b"])
def test_all_original_operands_are_evaluated_before_solve_or_trace(which):
    bad = op("div", c(1), c(0))
    a = stack(((1, bad), (0, 1))) if which == "A" else stack(((1, 0), (0, 1)))
    b = stack(((1, bad), (0, 1))) if which == "b" else stack(((0, 0), (0, 0)))
    with pytest.raises(TargetUndefined, match="denominator"):
        evaluate_target(program(op("trace", op("linear_solve", a, b))), LAW)


def integrands(xname="X", yname="Y"):
    u, v = x(xname), x(yname)
    a = stack(((op("add", c(2), Node("pow", args=(u,), power=2)), u),
               (u, op("add", c(1), Node("pow", args=(v,), power=2)))))
    b = stack(((v, op("add", u, v)), (op("mul", u, v), Node("pow", args=(v,), power=2))))
    return a, b


def direct_integrands(point):
    u, v = point
    return ((2 + u * u, u), (u, 1 + v * v)), ((v, u + v), (u * v, v * v))


def direct_averages(law, weights=None):
    weights = law.probs if weights is None else weights
    return tuple(tuple(tuple(sum((p * direct_integrands(point)[which][i][j]
                                  for point, p in zip(law.support, weights)), F(0))
                             for j in range(2)) for i in range(2)) for which in (0, 1))


def moving_program(law_a="P", law_b="P", *, names=("X", "Y"), laws=()):
    a, b = integrands(*names)
    return program(op("linear_solve", Node("ref", name="A"), Node("ref", name="b")),
                   (("A", e(a, *names, law=law_a)), ("b", e(b, *names, law=law_b))), laws)


@pytest.mark.parametrize("law_a,law_b", [("P", "P"), ("Q", "P"), ("P", "Q"), ("Q", "Q")])
def test_current_and_fixed_A_and_b_are_reevaluated_under_their_own_laws(law_a, law_b):
    fixed = FixedLaw("Q", LAW.coords, LAW.support, (F(1, 2), F(1, 4), F(1, 4)))
    source = moving_program(law_a, law_b, laws=(fixed,))
    before = source.to_dict()
    changed = Law(LAW.coords, LAW.support, (F(2, 5), F(1, 5), F(2, 5)))
    q_a, q_b = direct_averages(LAW, fixed.probs)
    outputs = []
    for law in (LAW, changed, LAW):
        p_a, p_b = direct_averages(law)
        expected = solve_two(q_a if law_a == "Q" else p_a, q_b if law_b == "Q" else p_b)
        result = evaluate_matrix_target_result(source, law)
        assert reshape(result) == expected
        outputs.append(result.values)
    assert outputs[0] == outputs[2]
    assert (outputs[0] == outputs[1]) is (law_a == law_b == "Q")
    assert source.to_dict() == before


def test_solve_under_fixed_redraw_keeps_current_conditionals_and_inner_P_scope():
    law = Law(("X", "Y"), ((F(0), F(1)), (F(0), F(3)), (F(1), F(2)), (F(1), F(7))),
              (F(1, 10), F(1, 5), F(3, 10), F(2, 5)))
    changed = Law(law.coords, law.support, (F(1, 5), F(1, 5), F(1, 5), F(2, 5)))
    fixed = FixedLaw("Q", ("X",), ((F(0),), (F(1),)), (F(1, 4), F(3, 4)))
    a = stack(((op("add", c(2), x("X")), c(1)), (c(1), c(3))))
    b = stack(((Node("ref", name="m"),), (e(x("X"), "X"),)))
    source = program(e(op("linear_solve", a, b), "X", law="Q"),
                     (("m", Node("conditional_expectation", args=(x("Y"),), given=("X",))),), (fixed,))
    for current in (law, changed, law):
        mu_x = sum((p * point[0] for point, p in zip(current.support, current.probs)), F(0))
        expected = [F(0), F(0)]
        for label, weight in ((F(0), F(1, 4)), (F(1), F(3, 4))):
            mass = sum((p for point, p in zip(current.support, current.probs) if point[0] == label), F(0))
            mu = sum((p * point[1] for point, p in zip(current.support, current.probs)
                      if point[0] == label), F(0)) / mass
            solved = solve_two(((2 + label, F(1)), (F(1), F(3))), ((mu,), (mu_x,)))
            for i in range(2):
                expected[i] += weight * solved[i][0]
        assert evaluate_matrix_target_result(source, current).values == tuple(expected)


def test_singular_A_is_checked_in_every_positive_fixed_redraw_scope():
    a = stack(((x("X"), 0), (0, 1)))
    solve = op("linear_solve", a, stack(((0,), (0,))))
    for weights, undefined in (((F(1, 4), F(3, 4)), True), ((F(0), F(1)), False)):
        fixed = FixedLaw("Q", ("X",), ((F(0),), (F(1),)), weights)
        source = program(e(solve, "X", law="Q"), laws=(fixed,))
        if undefined:
            with pytest.raises(TargetUndefined, match="singular"):
                evaluate_matrix_target_result(source, LAW)
        else:
            assert evaluate_matrix_target_result(source, LAW).values == (0, 0)


def test_coordinate_renaming_and_nonorthogonal_basis_change_preserve_reconstructed_target():
    source = moving_program()
    expected = evaluate_matrix_target_result(source, LAW).values
    renamed = Law(("V", "U"), tuple((point[1], point[0]) for point in LAW.support), LAW.probs)
    assert evaluate_matrix_target_result(moving_program(names=("U", "V")), renamed).values == expected
    a, b = integrands()
    a, b = e(a, "X", "Y"), e(b, "X", "Y")
    change = stack(((1, 2), (0, 1)))
    transpose = op("transpose", change)
    transformed = op("linear_solve", op("matmul", op("matmul", change, a), transpose),
                     op("matmul", change, b))
    reconstructed = program(op("matmul", transpose, transformed))
    assert evaluate_matrix_target_result(reconstructed, LAW).values == expected


def test_independent_quotient_derivative_satisfies_A_Dq_equals_Db_minus_DA_q():
    source = moving_program()
    a, b = direct_averages(LAW)
    slope = (F(-1), F(1), F(0))
    da, db = direct_averages(LAW, slope)
    q = reshape(evaluate_matrix_target_result(source, LAW))
    det = a[0][0] * a[1][1] - a[0][1] * a[1][0]
    ddet = (da[0][0] * a[1][1] + a[0][0] * da[1][1]
            - da[0][1] * a[1][0] - a[0][1] * da[1][0])
    dn = (tuple(da[1][1] * b[0][j] + a[1][1] * db[0][j]
                - da[0][1] * b[1][j] - a[0][1] * db[1][j] for j in range(2)),
          tuple(da[0][0] * b[1][j] + a[0][0] * db[1][j]
                - da[1][0] * b[0][j] - a[1][0] * db[0][j] for j in range(2)))
    dq = tuple(tuple((dn[i][j] - q[i][j] * ddet) / det for j in range(2)) for i in range(2))
    aq, daq = matmul(a, dq), matmul(da, q)
    assert aq == tuple(tuple(db[i][j] - daq[i][j] for j in range(2)) for i in range(2))
    errors = []
    for h in (F(1, 100), F(1, 200), F(1, 400)):
        plus = Law(LAW.coords, LAW.support, tuple(p + h * d for p, d in zip(LAW.probs, slope)))
        minus = Law(LAW.coords, LAW.support, tuple(p - h * d for p, d in zip(LAW.probs, slope)))
        upper, lower = (reshape(evaluate_matrix_target_result(source, law)) for law in (plus, minus))
        errors.append(max(abs((upper[i][j] - lower[i][j]) / (2 * h) - dq[i][j])
                          for i in range(2) for j in range(2)))
    assert errors[-1] < errors[0] / 8


@pytest.mark.parametrize("which", ["A", "b"])
def test_inexact_operands_receive_precision_refusal(which):
    parameter = Node("parameter", name="theta")
    root = Node("root", name="theta", args=(op("sub", Node("pow", args=(parameter,), power=2), c(2)),),
                bracket=(F(1), F(2)))
    a = stack(((root, 0), (0, 1))) if which == "A" else stack(((1, 0), (0, 1)))
    b = stack(((root,), (1,))) if which == "b" else stack(((1,), (0,)))
    with pytest.raises(TargetPrecisionInsufficient, match="linear_solve requires exact"):
        evaluate_matrix_target_result(program(op("linear_solve", a, b)), LAW)


def test_solve_does_not_call_component_expansion_and_resource_refusal_is_not_singularity(monkeypatch):
    source = program(op("linear_solve", stack(((2, 1), (1, 2))), stack(((3,), (3,)))))

    def forbidden(*args, **kwargs):
        raise AssertionError("independent evaluator called symbolic component expansion")

    monkeypatch.setattr(target, "component_programs", forbidden)
    assert evaluate_matrix_target_result(source, LAW).values == (1, 1)
    with pytest.raises(TargetBudgetExceeded, match="work limit"):
        evaluate_matrix_target_result(source, LAW, max_steps=60)
